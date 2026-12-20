"""Speed-limit proxy on simulated PDM centers. No edits to PDM's native metrics."""

import numpy as np
import shapely

MAX_OVERSPEED = 2.23


def lane_limit(lane):
    from nuplan.common.maps.abstract_map_objects import Lane

    edges = (
        [lane] if isinstance(lane, Lane) else list(lane.incoming_edges) + list(lane.outgoing_edges)
    )
    values = [e.speed_limit_mps for e in edges]
    if not values or any(v is None or not np.isfinite(v) or v <= 0 for v in values):
        return None
    return max(values)


def utility(speed, limit):
    # Unknown map samples cannot give one proposal an advantage. Exclude
    # a tick from every candidate if any candidate lacks a mapped limit.
    known = np.isfinite(limit) & (limit > 0)
    common = known.all(axis=0)
    excess = np.maximum(0.0, speed[:, common] - limit[:, common])
    scores = np.maximum(0.0, 1.0 - excess.sum(axis=1) / (MAX_OVERSPEED * max(1, speed.shape[1])))
    return scores, {
        "known": known.sum(axis=1).tolist(),
        "common": int(common.sum()),
        "samples": speed.shape[1],
        "overspeed_sum": excess.sum(axis=1).tolist(),
        "scores": scores.tolist(),
        "normalizer": MAX_OVERSPEED,
    }


class Limits:
    def __init__(self, lanes):
        self.lanes = list(lanes.values())
        self.tree = shapely.STRtree([lane.polygon for lane in self.lanes])
        self.cache = {}

    def evaluate(self, scorer, center_index, remaining):
        step = scorer._proposal_sampling.interval_length
        n = min(scorer._states.shape[1] - 1, max(0, int(remaining / step + 1.0e-6)))
        xy = scorer._ego_coords[:, 1 : n + 1, center_index, :]
        vel = scorer._states[:, 1 : n + 1, 3:5]
        speed = np.hypot(vel[..., 0], vel[..., 1])
        limits = np.zeros(speed.size)
        if speed.size:
            idx, lanes = self.tree.query(shapely.points(xy.reshape(-1, 2)), predicate="intersects")
            for j in np.unique(lanes):
                if j not in self.cache:
                    self.cache[j] = lane_limit(self.lanes[j])
                limit = self.cache[j]
                if limit is not None:
                    # At boundaries prefer the highest known intersecting limit.
                    hits = idx[lanes == j]
                    limits[hits] = np.maximum(limits[hits], limit)
        return utility(speed, limits.reshape(speed.shape))


def rank(multi, binary, comfort, progress, costs, penalties, guard, speed=None):
    gates = np.asarray(multi).prod(axis=0)
    safe = np.asarray(binary) * (1.0 - np.square(costs))
    wc = 2.0
    utility = gates * (5.0 * np.asarray(progress) + 5.0 * safe + wc * np.asarray(comfort)) / (
        10.0 + wc
    ) - 0.05 * np.asarray(penalties)
    if speed is not None:
        speed = np.asarray(speed, dtype=float)
        assert speed.shape == utility.shape and np.all((speed >= 0) & (speed <= 1))
        # Same 5:5:2:4 ratios as the benchmark. The shifted score retains
        # the existing scale of the braking penalty and exact neutral ties.
        utility += gates * 4.0 * (speed - 1.0) / (10.0 + wc)

    # Prioritize hard gates, then binary TTC. Original wins exact ties.
    def best(choices):
        return max(choices, key=lambda k: (gates[k], binary[k], utility[k], -k))

    base = best([0, 1]) if any(gates[:2]) else 0
    winner = base
    guard.update(preferred=base, chosen=winner, unresolved=False)
    return utility, winner


def select(batch, scorer, ego, actors, remaining, limits):
    """Use the same four-second PDM horizon for either planner."""
    from tuplan_garage.planning.simulation.planner.pdm_planner.scoring import (
        pdm_scorer as pdm,
    )

    from .objective import reserve, ttc_cost

    scorer.score_plans(batch[:, :, :40])
    sc = scorer._scorer
    speed, _ = limits.evaluate(sc, pdm.BBCoordsIndex.CENTER, remaining)
    metric = pdm.WeightedMetricIndex
    binary, comfort, progress = [
        sc._weighted_metrics[int(m)] for m in (metric.TTC, metric.COMFORTABLE, metric.PROGRESS)
    ]
    costs, penalties = [], []
    horizon = min(2.0, max(0.0, remaining))
    vehicle = ego.car_footprint.vehicle_parameters
    for i, q in enumerate(batch[:, 0]):
        costs.append(float(ttc_cost(q, actors, vehicle, horizon)[0]))
        penalties.append(float(reserve(q, actors, vehicle, horizon, sc._states[i], ego)[0]))
    utilities, winner = rank(
        sc._multi_metrics, binary, comfort, progress, costs, penalties, {}, speed
    )
    return batch[winner], winner, utilities
