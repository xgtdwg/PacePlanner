"""FlowDrive decoder, CUDA graph path and matched gradient guidance."""

import torch

from ._timing import measured_device, timing


def eager_rollout(model, z, current, enc, trace=None):
    scheduler = model.noise_scheduler
    scheduler.set_timesteps(8)
    b = z.shape[0]
    cond = {k: v.expand(b, *v.shape[1:]) for k, v in enc.items()}
    anchor = current[:, None, :4].expand(b, 1, 4)
    state = torch.cat([anchor, z], dim=1)
    times = torch.linspace(
        0, scheduler.config.num_train_timesteps - 1, steps=8, device=z.device
    ).long()
    if trace is not None:
        trace.append(z.detach().clone())
    for j, (ti, tf) in enumerate(zip(times, scheduler.timesteps)):
        with timing.span("flow_step", step=j, batch=b):
            v = model.decoder(state, ti, global_cond=cond)
            step = scheduler.step(v, tf, state).prev_sample
            state = torch.cat([anchor, step[:, 1:]], dim=1)
            if trace is not None:
                trace.append(state[:, 1:].detach().clone())
    q = model.action_normalizer.inverse(state[:, 1:])
    return torch.cat([q[:, :, :2], torch.atan2(q[:, :, 3], q[:, :, 2]).unsqueeze(-1)], -1)


# CUDA graph for the single forward path plus its VJP. Initial noise stays outside.
_graph_cache = None


def _capture(model, z, current, enc):
    from unittest.mock import patch

    assert not model.decoder.training and not model.noise_scheduler.config.stochastic_sampling
    assert set(enc) == {"encoding", "mask"} and z.shape == (1, 40, 4)
    scheduler = model.noise_scheduler
    scheduler.set_timesteps(8)
    grid = torch.linspace(
        0, scheduler.config.num_train_timesteps - 1, steps=8, device=z.device
    ).long()
    assert len(scheduler.sigmas) == 9
    # Same float32 scalar differences as FlowMatchEulerDiscreteScheduler.step.
    dt = tuple(float(scheduler.sigmas[i + 1] - scheduler.sigmas[i]) for i in range(8))
    embed = model.decoder.t_embedder
    with torch.no_grad():
        times = [embed(t.view(1)) for t in grid]
    states = []

    def run(noise, ego, encoding, mask):
        cond = {"encoding": encoding, "mask": mask}
        anchor = ego[:, None, :4]
        state = torch.cat([anchor, noise], 1)
        states.clear()
        states.append(noise.detach())
        for i in range(8):
            with patch.object(embed, "forward", lambda t, i=i: times[i]):
                vel = model.decoder(state, grid[i], global_cond=cond)
            step = state.float() + dt[i] * vel
            state = torch.cat([anchor, step[:, 1:]], 1)
            states.append(state[:, 1:].detach())
        return state[:, 1:].contiguous()

    static = (
        z.detach().clone().requires_grad_(),
        current.detach().clone(),
        enc["encoding"].detach().clone(),
        enc["mask"].detach().clone(),
    )
    ctx = timing.active
    timing.active = None
    try:
        with torch.enable_grad():
            graph = torch.cuda.make_graphed_callables(run, static, num_warmup_iters=2)
        grad_states = states[:]
        # The released inference branch uses the no-grad attention kernel.
        edit_inputs = tuple(x.detach().clone() for x in static)
        forward = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(), torch.cuda.stream(stream):
            for _ in range(2):
                run(*edit_inputs)
        torch.cuda.current_stream().wait_stream(stream)
        with torch.no_grad(), torch.cuda.graph(forward, stream=stream):
            edit_output = run(*edit_inputs)

        def edit_graph(*args):
            for dest, src in zip(edit_inputs, args):
                dest.copy_(src)
            forward.replay()
            return edit_output
    finally:
        timing.active = ctx
    assert len(states) == 9
    return model, graph, static, grad_states, times, grid, edit_graph, states


def rollout(model, z, current, enc, trace=None):
    global _graph_cache
    if not z.is_cuda or len(z) != 1:
        return eager_rollout(model, z, current, enc, trace)
    if _graph_cache is None or _graph_cache[0] is not model:
        with timing.span("graph_capture"):
            _graph_cache = _capture(model, z, current, enc)
    _, graph, static, states, _, _, edit_graph, edit_states = _graph_cache
    if not torch.is_grad_enabled():
        graph, states = edit_graph, edit_states
    inputs = z, current, enc["encoding"], enc["mask"]
    assert all(
        (x.shape, x.dtype, x.device) == (y.shape, y.dtype, y.device) for x, y in zip(inputs, static)
    )
    out = measured_device("graph_rollout", graph, *inputs)
    if trace is not None:
        trace.extend(t.clone() for t in states)
    q = model.action_normalizer.inverse(out)
    return torch.cat([q[:, :, :2], torch.atan2(q[:, :, 3], q[:, :, 2]).unsqueeze(-1)], -1)


def branched(model, z, current, enc, trace=None, guide=None, base_trace=None, *, index):
    from copy import copy

    fork = None
    scheduler = model.noise_scheduler
    scheduler.set_timesteps(8)
    b = z.shape[0]
    cond = {k: v.expand(b, *v.shape[1:]) for k, v in enc.items()}
    anchor = current[:, None, :4].expand(b, 1, 4)
    state = torch.cat([anchor, z], dim=1)
    times = torch.linspace(
        0, scheduler.config.num_train_timesteps - 1, steps=8, device=z.device
    ).long()
    if trace is not None:
        trace.append(z.detach().clone())
    for j, (ti, tf) in enumerate(zip(times, scheduler.timesteps)):
        with timing.span("flow_step", step=j, batch=b):
            with torch.enable_grad():
                v = model.decoder(
                    state.detach().requires_grad_(True), ti, global_cond=cond
                ).detach()
            if j == index and guide is not None:
                with timing.span("guidance", iteration=j), torch.enable_grad():
                    # Released scheduler uses descending sigma, hence the minus sign.
                    ds = float(scheduler.sigmas[-1] - scheduler.sigmas[j])
                    assert ds < 0
                    end = (state[:, 1:] + ds * v[:, 1:]).detach().requires_grad_(True)
                    physical = model.action_normalizer.inverse(end.clone())
                    nominal_v = v
                    v = v.clone()
                    v[:, 1:] -= guide(physical, end, j)
                if guide.active:
                    fork = (state, nominal_v, tf, copy(scheduler))
            step = scheduler.step(v, tf, state).prev_sample
            state = torch.cat([anchor, step[:, 1:]], dim=1)
            if trace is not None:
                trace.append(state[:, 1:].detach().clone())
    q = model.action_normalizer.inverse(state[:, 1:])
    guided = torch.cat([q[:, :, :2], torch.atan2(q[:, :, 3], q[:, :, 2]).unsqueeze(-1)], -1)
    if fork is None:
        if base_trace is not None:
            base_trace.extend(trace)
        return guided, guided
    state, v, tf, scheduler = fork
    if base_trace is not None:
        base_trace.extend(trace[: index + 1])
    trace = base_trace
    with timing.span("fork_euler", step=index):
        step = scheduler.step(v, tf, state).prev_sample
        state = torch.cat([anchor, step[:, 1:]], dim=1)
        if trace is not None:
            trace.append(state[:, 1:].detach().clone())
    with timing.span("original_suffix"):
        for j, (ti, tf) in enumerate(
            zip(times[index + 1 :], scheduler.timesteps[index + 1 :]), index + 1
        ):
            with timing.span("flow_step", step=j, batch=b):
                with torch.enable_grad():
                    v = model.decoder(
                        state.detach().requires_grad_(True), ti, global_cond=cond
                    ).detach()
                step = scheduler.step(v, tf, state).prev_sample
                state = torch.cat([anchor, step[:, 1:]], dim=1)
                if trace is not None:
                    trace.append(state[:, 1:].detach().clone())
        q = model.action_normalizer.inverse(state[:, 1:])
        original = torch.cat([q[:, :, :2], torch.atan2(q[:, :, 3], q[:, :, 2]).unsqueeze(-1)], -1)
    return original, guided
