"""Exact five-update branch of the release, with differentiable state anchors."""

import torch
from diffusion_planner.model.diffusion_utils import dpm_solver_pytorch as dpm

from ._timing import measured_device, timing


class NativeAttention(torch.autograd.Function):
    # Inference uses fused MHA. PyTorch's differentiable path rounds differently.
    # Keep the native forward and evaluate just the self-attention VJP on backward.
    @staticmethod
    def forward(ctx, x, mask, module):
        ctx.save_for_backward(x, mask)
        ctx.module = module
        return module(x, x, x, key_padding_mask=mask)[0]

    @staticmethod
    def backward(ctx, dy):
        x, mask = ctx.saved_tensors
        with torch.enable_grad():
            x = x.detach().requires_grad_()
            y = ctx.module(x, x, x, key_padding_mask=mask)[0]
            return torch.autograd.grad(y, x, dy)[0], None, None


class ExactAttention(torch.nn.Module):
    def __init__(self, module):
        super().__init__()
        self.native = module
        self.reference_gradient = False

    def forward(self, q, k, v, key_padding_mask):
        assert q is k and k is v and not self.native.training
        if torch.is_grad_enabled() and not self.reference_gradient:
            return NativeAttention.apply(q, key_padding_mask, self.native), None
        return self.native(q, k, v, key_padding_mask=key_padding_mask)


def prepare(model, inputs, generator):
    features = measured_device("encoder", model.encoder, inputs)
    ego = inputs["ego_current_state"][:, None, :4]
    others = inputs["neighbor_agents_past"][:, :10, -1, :4]
    current = torch.cat([ego, others], 1)
    assert current.shape == (1, 11, 4)
    cond = {
        "cross_c": features["encoding"],
        "route_lanes": inputs["route_lanes"],
        "neighbor_current_mask": torch.sum(torch.ne(others, 0), dim=-1) == 0,
    }
    z = torch.randn(1, 11, 80, 4, generator=generator).to(current.device)
    return z[:, :1], current, (cond, z[:, 1:])


def rollout(model, z, current, enc, trace=None):
    dec = model.decoder.decoder
    cond, neighbors = enc
    joint = torch.cat([z, neighbors], 1)
    anchor = current[:, :, None]
    x = torch.cat([anchor, joint * 0.5], 2).reshape(1, 11, -1)

    def correct(y):
        y = torch.cat([anchor, y.reshape(1, 11, 81, 4)[:, :, 1:]], 2).reshape_as(y)
        if trace is not None:
            trace.append(y.detach().clone())
        return y

    def denoiser(*a, **kw):
        return measured_device("decoder", dec.dit, *a, **kw)

    ns = dpm.NoiseScheduleVP(schedule="linear")
    wrapped = dpm.model_wrapper(
        denoiser,
        ns,
        model_type=dec.dit.model_type,
        model_kwargs=cond,
        guidance_type="uncond",
        guidance_scale=0.5,
    )
    solver = dpm.DPM_Solver(wrapped, ns, algorithm_type="dpmsolver++")
    end = 1.0 / ns.total_N
    grid = solver.get_time_steps(skip_type="logSNR", t_T=ns.T, t_0=end, N=5, device=x.device)
    ts, ys = [grid[0]], []
    with timing.span("initial_prediction", step=0):
        ys.append(solver.model_fn(x, ts[0]))
        x = correct(x)
    for i in range(1, 6):
        with timing.span("dpm_update", step=i):
            t = grid[i]
            x = correct(
                solver.multistep_dpm_solver_update(
                    x, ys, ts, t, 1 if i in (1, 5) else 2, solver_type="dpmsolver"
                )
            )
            if i < 5:
                ts = [ts[-1], t]
                ys = [ys[-1], solver.model_fn(x, t)]
    with timing.span("final_denoise", step=6):
        x = correct(solver.denoise_to_zero_fn(x, torch.ones(1).to(x.device) * end))
    physical = dec._state_normalizer.inverse(x.reshape(1, 11, 81, 4))[:, :, 1:]
    q = physical[:, 0].to(device="cpu", dtype=torch.float64)
    import numpy as np

    heading = torch.atan2(q[..., 3], q[..., 2])
    angle = torch.from_numpy(np.arctan2(q[..., 3].detach().numpy(), q[..., 2].detach().numpy()))
    return torch.cat([q[..., :2], (angle + (heading - heading.detach()))[..., None]], dim=-1)


def branched(model, z, current, enc, trace=None, guide=None, base_trace=None, *, index):
    dec = model.decoder.decoder
    cond, neighbors = enc
    joint = torch.cat([z, neighbors], 1)
    anchor = current[:, :, None]
    x = torch.cat([anchor, joint * 0.5], 2).reshape(1, 11, -1)

    def correct(y):
        y = torch.cat([anchor, y.reshape(1, 11, 81, 4)[:, :, 1:]], 2).reshape_as(y)
        if trace is not None:
            trace.append(y.detach().clone())
        return y

    def denoiser(*a, **kw):
        return measured_device("decoder", dec.dit, *a, **kw)

    ns = dpm.NoiseScheduleVP(schedule="linear")
    wrapped = dpm.model_wrapper(
        denoiser,
        ns,
        model_type=dec.dit.model_type,
        model_kwargs=cond,
        guidance_type="uncond",
        guidance_scale=0.5,
    )
    solver = dpm.DPM_Solver(wrapped, ns, algorithm_type="dpmsolver++")
    end = 1.0 / ns.total_N
    grid = solver.get_time_steps(skip_type="logSNR", t_T=ns.T, t_0=end, N=5, device=x.device)

    def predict(state, t, i, fn):
        if guide is None or i != index:
            return fn(state, t), None
        with torch.enable_grad():
            noisy = state.detach().requires_grad_(True)
            clean = fn(noisy, t)
            with timing.span("guidance", iteration=i):
                physical = dec._state_normalizer.inverse(clean.reshape(1, 11, 81, 4))[:, 0, 1:]
                direction = guide(physical, noisy, i)
                shift = ns.marginal_std(t).square() / ns.marginal_alpha(t)
                guided = clean.detach() + shift * direction
        return guided.detach(), clean.detach() if guide.active else None

    def decode(value):
        physical = dec._state_normalizer.inverse(value.reshape(1, 11, 81, 4))[:, :, 1:]
        q = physical[:, 0].to(device="cpu", dtype=torch.float64)
        import numpy as np

        heading = torch.atan2(q[..., 3], q[..., 2])
        angle = torch.from_numpy(np.arctan2(q[..., 3].detach().numpy(), q[..., 2].detach().numpy()))
        return torch.cat([q[..., :2], (angle + (heading - heading.detach()))[..., None]], dim=-1)

    ts = [grid[0]]
    fork = None
    with timing.span("initial_prediction", step=0):
        value, base = predict(x, ts[0], 0, solver.model_fn)
        ys = [value]
        x = correct(x)
        if base is not None:
            fork = (x, [base], ts)
    for i in range(1, 6):
        with timing.span("dpm_update", step=i):
            t = grid[i]
            x = correct(
                solver.multistep_dpm_solver_update(
                    x, ys, ts, t, 1 if i in (1, 5) else 2, solver_type="dpmsolver"
                )
            )
            if i < 5:
                ts = [ts[-1], t]
                value, base = predict(x, t, i, solver.model_fn)
                if base is not None:
                    fork = (x, [ys[-1], base], ts)
                ys = [ys[-1], value]
    with timing.span("final_denoise", step=6):
        value, terminal = predict(x, torch.ones(1).to(x.device) * end, 5, solver.denoise_to_zero_fn)
        guided = decode(correct(value))
    if fork is None and terminal is None:
        if base_trace is not None:
            base_trace.extend(trace)
        return guided, guided
    if base_trace is not None:
        base_trace.extend(trace[: index + 1])
    trace = base_trace
    with timing.span("original_suffix"):
        if terminal is not None:
            original = decode(correct(terminal))
        else:
            x, ys, ts = fork
            for i in range(index + 1, 6):
                with timing.span("dpm_update", step=i):
                    t = grid[i]
                    x = correct(
                        solver.multistep_dpm_solver_update(
                            x, ys, ts, t, 1 if i in (1, 5) else 2, solver_type="dpmsolver"
                        )
                    )
                    if i < 5:
                        ts = [ts[-1], t]
                        ys = [ys[-1], solver.model_fn(x, t)]
            with timing.span("final_denoise", step=6):
                original = decode(
                    correct(solver.denoise_to_zero_fn(x, torch.ones(1).to(x.device) * end))
                )
    return original, guided
