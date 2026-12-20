"""Bridge to already initialized upstream nuPlan planners, one object per scenario."""

import numpy as np
from flow_drive.planner.planner import TrajectoryScorer
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.geometry.convert import relative_to_absolute_poses
from nuplan.planning.simulation.planner.ml_planner.transform_utils import (
    transform_predictions_to_states,
)
from nuplan.planning.simulation.trajectory.interpolated_trajectory import (
    InterpolatedTrajectory,
)
from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_enums import (
    StateIndex,
)

from .refine import Refinement


class DiffusionScorer(TrajectoryScorer):
    """Score the first 40 DP poses without truncating the issued 80-pose plan."""

    def score_plans(self, batch):
        ego, _ = self._current_input.history.current_state
        plans = np.zeros((len(batch), 41, StateIndex.size()), dtype=np.float64)
        for i, pred in enumerate(batch):
            local = [
                StateSE2.deserialize(q) for q in pred[0].detach().cpu().numpy().astype(np.float64)
            ]
            poses = [ego.rear_axle] + relative_to_absolute_poses(ego.rear_axle, local)
            plans[i, :, StateIndex.STATE_SE2] = [pose.serialize() for pose in poses]
        sim = self._simulator.simulate_proposals(plans, ego)
        scores = self._scorer.score_proposals(
            sim,
            ego,
            self._observation,
            self._centerline,
            self._route_lane_dict,
            self._drivable_area_map,
            self._map_api,
        )
        self._iteration += 1
        return scores, []


def attach(planner, scenario, family, method, strength, index=None):
    """Return a compute_planner_trajectory callable after planner.initialize()."""
    if method == "vanilla":
        if family == "fd":
            return planner.compute_planner_trajectory
        # The DP vanilla arm uses the same five updates and final denoise as PGNO.
        import torch

        from .diffusion import prepare

        @torch.inference_mode(False)
        @torch.no_grad()
        def baseline(current_input):
            rng = torch.Generator(device="cpu").manual_seed(520 + current_input.iteration.index)
            inputs = planner.observation_normalizer(
                planner.planner_input_to_model_inputs(current_input)
            )
            model = planner._planner
            z, current, enc = prepare(model, inputs, rng)
            from .diffusion import rollout

            return trajectory(rollout(model, z, current, enc), current_input)

        return baseline
    if family == "dp":
        scorer = DiffusionScorer(emergency_brake_enabled=False)
        scorer.initialize(planner._map_api, planner._route_roadblock_ids)
        planner._trajectory_scorer = scorer
    end = scenario.get_time_point(scenario.get_number_of_iterations() - 2).time_us
    refine = Refinement(family, planner, end)

    def compute(current_input):
        result, _, _ = refine(current_input, method, strength, index)
        return trajectory(result, current_input)

    return compute


def trajectory(result, current_input):
    poses = result[0].detach().cpu().numpy().astype(np.float64)
    states = transform_predictions_to_states(
        poses, current_input.history.ego_states, len(poses) / 10.0, 0.1
    )
    return InterpolatedTrajectory(trajectory=states)
