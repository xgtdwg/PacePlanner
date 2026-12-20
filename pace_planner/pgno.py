"""One replan of PGNO, a matched random edit, or matched intermediate guidance."""

import shapely
import torch

from .objective import reuse_pair, tracks, value
from .selection import Limits, select


def edit_noise(noise, grad, step_size, random_frame=None):
    """Keep the same eligibility test for gradient and Gaussian edits."""
    rms = grad.square().mean().sqrt()
    if not torch.isfinite(rms):
        raise ValueError("Nonfinite gradient")
    if rms <= 1.0e-10:
        return noise
    if random_frame is not None:
        rng = torch.Generator(device=noise.device).manual_seed(1000520 + int(random_frame))
        grad = torch.randn(noise.shape, dtype=noise.dtype, device=noise.device, generator=rng)
        rms = grad.square().mean().sqrt()
    return noise + step_size * (grad / rms)


@torch.no_grad()
def candidates(decode, model, z, current, enc, objective, step_size, random_frame=None):
    """Differentiate the nominal rollout once. Only decode a distinct edit."""
    with torch.enable_grad():
        noise = z.detach().requires_grad_()
        pred = decode(model, noise, current, enc)
        reward = objective(pred[0])
        if not torch.isfinite(reward):
            raise ValueError("Nonfinite objective")
        (grad,) = torch.autograd.grad(reward, noise)
    edited = edit_noise(z, grad, step_size, random_frame)
    pair, _ = reuse_pair(decode, model, pred, z, edited, current, enc)
    return pair


def guidance(objective, strength, diffusion):
    """A single RMS-scaled edit. Exclude DP neighbors and the current anchor."""

    def guide(physical, noisy, index):
        angle = torch.atan2(physical[..., 3], physical[..., 2])
        q = torch.cat((physical[..., :2], angle[..., None]), -1)[0]
        reward = objective(q)
        (grad,) = torch.autograd.grad(reward, noisy)
        part = grad[:, 0, 4:] if diffusion else grad
        rms = part.square().mean().sqrt()
        if not torch.isfinite(reward) or not torch.isfinite(rms):
            raise ValueError("Nonfinite guidance")
        guide.active = bool(rms > 1.0e-10)
        update = torch.zeros_like(grad)
        if guide.active:
            target = update[:, 0, 4:] if diffusion else update
            target[:] = strength * (part / rms)
        return update

    guide.active = False
    return guide


class Refinement:
    """Instantiate once per initialized planner and scenario. Input times are microseconds."""

    def __init__(self, family, planner, end_us):
        if family not in ("fd", "dp"):
            raise ValueError(family)
        self.family = family
        self.planner = planner
        self.end_us = end_us
        self.limits = self.area = None
        planner._planner.decoder.requires_grad_(False)
        if family == "dp":
            from .diffusion import ExactAttention

            for block in planner._planner.decoder.decoder.dit.blocks:
                if not isinstance(block.attn, ExactAttention):
                    block.attn = ExactAttention(block.attn)
        self.scorer = planner._trajectory_scorer

    @torch.inference_mode(False)
    @torch.no_grad()
    def __call__(self, current_input, method, strength, index=None):
        """Return the selected local trajectory, winning index and utilities."""
        if method not in ("pgno", "random", "guidance"):
            raise ValueError("Use the original planner for vanilla")
        planner, scorer = self.planner, self.scorer
        model = planner._planner
        frame = current_input.iteration.index
        is_dp = self.family == "dp"
        if is_dp:
            from .diffusion import branched, prepare
            from .diffusion_cuda import accelerated as decode

            rng = torch.Generator(device="cpu").manual_seed(520 + frame)
            inputs = planner.observation_normalizer(
                planner.planner_input_to_model_inputs(current_input)
            )
            z, current, enc = prepare(model, inputs, rng)
        else:
            from flow_drive.planner.planner import set_seed

            from .flowdrive import branched
            from .flowdrive import rollout as decode

            set_seed(planner._master_seed + planner._iteration)
            inputs = model.observation_normalizer(
                planner.planner_input_to_model_inputs(current_input)
            )
            enc = model.encoder(inputs)
            current = inputs["ego_current_state"][:, :4]
            z = torch.randn((1, 40, 4), device=enc["encoding"].device)

        ego, observation = current_input.history.current_state
        scorer.prepare_scoring(current_input)
        line = scorer._centerline.linestring
        actors, _ = tracks(ego, observation)
        remaining = (self.end_us - current_input.iteration.time_point.time_us) * 1.0e-6
        if self.area is None:
            self.area = shapely.union_all(
                [b.polygon for b in scorer._route_roadblock_dict.values()]
            )
            self.limits = Limits(scorer._route_lane_dict)

        def objective(q):
            return value(q, ego, line, self.area, actors, min(2.0, max(0.0, remaining)))

        if method == "guidance":
            if index not in ((0, 2) if is_dp else (3, 4)):
                raise ValueError("Unsupported intervention index")
            guide = guidance(objective, strength, is_dp)
            batch = torch.stack(branched(model, z, current, enc, guide=guide, index=index))
        else:
            batch = candidates(
                decode,
                model,
                z,
                current,
                enc,
                objective,
                strength,
                frame if method == "random" else None,
            )
        if not torch.isfinite(batch).all():
            raise ValueError("Nonfinite candidates")
        if not is_dp:
            planner._iteration += 1
        return select(batch, scorer, ego, actors, remaining, self.limits)
