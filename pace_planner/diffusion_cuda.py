"""DP5 speed adapter. One model per GPU worker. No frozen source edits."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch
from diffusion_planner.model.diffusion_utils import dpm_solver_pytorch as dpm

from ._timing import measured_device, timing


class HoldGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z):
        return z

    @staticmethod
    def backward(ctx, grad):
        # Keep the original derivative alive across the subsequent edited replay.
        return grad.clone()


class Sampler:
    def __init__(self, temp=0.5, grad=True):
        self.temp = temp
        self.grad = grad
        self.model = None

    def capture(self, model, args):
        dec = model.decoder.decoder
        dit = dec.dit
        assert not dit.training and dit.model_type == "x_start"
        ns = dpm.NoiseScheduleVP(schedule="linear")
        end = 1.0 / ns.total_N
        final = torch.ones(1).to(args[0].device) * end
        grid = dpm.DPM_Solver(lambda *a: None, ns).get_time_steps(
            skip_type="logSNR", t_T=ns.T, t_0=end, N=5, device=args[0].device
        )
        with torch.no_grad():
            times = [dit.t_embedder(t.view(1)) for t in [*grid[:5], final]]
        self.states = []
        self.events = {}
        if torch.__version__.startswith("2.8."):
            self.events = {
                k: (
                    torch.cuda.Event(enable_timing=True, external=True),
                    torch.cuda.Event(enable_timing=True, external=True),
                )
                for k in (
                    [("decoder", i) for i in range(6)]
                    + [("dpm_update", i) for i in range(1, 6)]
                    + [("final_denoise", 6)]
                )
            }

        @contextmanager
        def stamp(key):
            if not self.events:
                yield
                return
            a, b = self.events[key]
            a.record()
            yield
            b.record()

        def sample(z, current, neighbors, context, route, mask):
            self.states.clear()
            anchor = current[:, :, None]
            x = torch.cat([anchor, torch.cat([z, neighbors], 1) * self.temp], 2).reshape(1, 11, -1)

            def correct(y):
                q = torch.cat([anchor, y.reshape(1, 11, 81, 4)[:, :, 1:]], 2).reshape_as(y)
                self.states.append(q.detach())
                return q

            tick = iter(enumerate(times))

            def denoise(x, t, **kw):
                j, fixed = next(tick)
                with (
                    stamp(("decoder", j)),
                    patch.object(dit.t_embedder, "forward", lambda t: fixed),
                    patch.object(dit.route_encoder, "forward", lambda x: route),
                ):
                    return dit(x, t, context, route, mask)

            wrapped = dpm.model_wrapper(
                denoise,
                ns,
                model_type="x_start",
                model_kwargs={},
                guidance_type="uncond",
                guidance_scale=0.5,
            )
            solver = dpm.DPM_Solver(wrapped, ns, algorithm_type="dpmsolver++")
            ts, ys = [grid[0]], [solver.model_fn(x, grid[0])]
            x = correct(x)
            for i in range(1, 6):
                t = grid[i]
                with stamp(("dpm_update", i)):
                    x = correct(
                        solver.multistep_dpm_solver_update(
                            x, ys, ts, t, 1 if i in (1, 5) else 2, solver_type="dpmsolver"
                        )
                    )
                if i < 5:
                    ts = [ts[-1], t]
                    ys = [ys[-1], solver.model_fn(x, t)]
            with stamp(("final_denoise", 6)):
                return correct(solver.denoise_to_zero_fn(x, final))

        self.static = tuple(
            x.detach().clone().requires_grad_(i == 0 and self.grad) for i, x in enumerate(args)
        )
        with torch.set_grad_enabled(self.grad):
            self.fn = torch.cuda.make_graphed_callables(sample, self.static, num_warmup_iters=2)
        self.constants = (times, final, grid)
        self.model = model
        assert len(self.states) == 7

    def __call__(self, model, z, current, enc, trace=None):
        dec = model.decoder.decoder
        cond, neighbors = enc
        if "_route" not in cond:
            with timing.span("route_encode_once"), torch.no_grad():
                cond["_route"] = dec.dit.route_encoder(cond["route_lanes"])
        args = (
            HoldGradient.apply(z) if z.requires_grad else z,
            current,
            neighbors,
            cond["cross_c"],
            cond["_route"],
            cond["neighbor_current_mask"],
        )
        if model is not self.model:
            with timing.span("graph_capture"):
                self.capture(model, args)
        assert all(
            (x.shape, x.dtype, x.device) == (y.shape, y.dtype, y.device)
            for x, y in zip(args, self.static)
        )
        x = measured_device("graph_rollout", self.fn, *args)
        if trace is not None:
            trace.extend(x.clone() for x in self.states)
        physical = dec._state_normalizer.inverse(x.reshape(1, 11, 81, 4))[:, :, 1:]
        q = physical[:, 0].to(device="cpu", dtype=torch.float64)
        # q is synchronous. Resolve this invocation before another replay reuses its events.
        if self.events and timing.active is not None:
            log = timing.active.record.setdefault("solver_cuda", [])
            log.append(
                [
                    {"step": i, "phase": phase, "ms": a.elapsed_time(b)}
                    for (phase, i), (a, b) in self.events.items()
                ]
            )
        heading = torch.atan2(q[..., 3], q[..., 2])
        angle = torch.from_numpy(np.arctan2(q[..., 3].detach().numpy(), q[..., 2].detach().numpy()))
        return torch.cat([q[..., :2], (angle + (heading - heading.detach()))[..., None]], dim=-1)


sampler = Sampler()


def accelerated(model, z, current, enc, trace=None):
    from .diffusion import rollout

    if not z.is_cuda:
        cond, other = enc
        return rollout(
            model, z, current, ({k: v for k, v in cond.items() if k != "_route"}, other), trace
        )
    return sampler(model, z, current, enc, trace)
