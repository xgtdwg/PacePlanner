"""Differentiable route, TTC and braking terms from the paired runs."""

import math

import numpy as np
import shapely
import torch

SOFT_M = 0.25
TTC_M = 5.0
PENALTY = 0.05
LENGTH = 1.0


def tracks(ego, observation):
    """Current actor boxes in rear-axle coordinates. No future observations."""
    h = ego.rear_axle.heading
    c, s = math.cos(h), math.sin(h)
    rows, ids = [], []
    for actor in observation.tracked_objects:
        if actor.tracked_object_type.name not in ("VEHICLE", "PEDESTRIAN", "BICYCLE"):
            continue
        x, y = actor.center.x - ego.rear_axle.x, actor.center.y - ego.rear_axle.y
        if x * x + y * y > 100**2:
            continue
        vx, vy = actor.velocity.x, actor.velocity.y
        if not math.isfinite(vx + vy):
            vx = vy = 0.0
        rows.append(
            [
                x * c + y * s,
                -x * s + y * c,
                actor.center.heading - h,
                vx * c + vy * s,
                -vx * s + vy * c,
                actor.box.length / 2,
                actor.box.width / 2,
            ]
        )
        ids.append(actor.track_token)
    return torch.tensor(rows, dtype=torch.float64).reshape(-1, 7), ids


def forward(h):
    return torch.stack((h.cos(), h.sin()), -1)


def side(d):
    return torch.stack((-d[..., 1], d[..., 0]), -1)


def ttc_cost(q, actors, vehicle, horizon=2.0):
    """Soft time deficit before 3 s. At a hard intersection it approximates
    (3 - first TTC)/3, maximized over four future ego states. Unitless.
    A new constant-velocity extrapolation starts at each of those states.
    """
    if not len(actors) or horizon <= 0:
        return q.new_zeros((), device="cpu", dtype=torch.float64), []
    poses = q[:22].to(device="cpu", dtype=torch.float64)
    # Only start TTC extrapolations at states that can still be scored.
    anchors = [k for k in (5, 10, 15, 20) if k <= 10 * horizon + 1.0e-6]
    if not anchors:
        anchors = [max(1, int(horizon * 10 + 1.0e-6))]
    times = torch.tensor(anchors, dtype=poses.dtype) * 0.1
    ix = torch.tensor(anchors) - 1
    u = forward(poses[ix, 2])
    center = poses[ix, :2] + vehicle.rear_axle_to_center * u
    pos = torch.cat((poses.new_zeros(1, 2), poses[:, :2]))
    left = (ix - 1).clamp_min(0)
    speed = ((pos[ix + 3] - pos[left]) * u).sum(-1) / (0.1 * (ix + 3 - left))
    # Compare oriented rectangles on all four separating axes. Avoid targets
    # entirely behind ego, where slowing down can make the situation worse.
    b = forward(actors[:, 2])
    delta = actors[None, :, :2] + times[:, None, None] * actors[None, :, 3:5] - center[:, None, :]
    rel = actors[None, :, 3:5] - (speed[:, None] * u)[:, None, :]
    eu, es = u[:, None, :], side(u)[:, None, :]
    au, az = b[None, :, :], side(b)[None, :, :]
    dot = lambda x, y: (x * y).sum(-1)
    c, s = dot(eu, au).abs(), dot(es, au).abs()
    el, ew = (vehicle.front_length + vehicle.rear_length) / 2, vehicle.width / 2
    al, aw = actors[:, 5], actors[:, 6]
    radii = (el + c * al + s * aw, ew + s * al + c * aw, al + c * el + s * ew, aw + s * el + c * ew)
    tau = torch.arange(1, 31, dtype=poses.dtype) * 0.1
    separation = torch.stack(
        [
            (dot(delta, axis)[..., None] + tau * dot(rel, axis)[..., None]).abs()
            - radius[..., None]
            for axis, radius in zip((eu, es, au, az), radii)
        ]
    ).amax(0)
    front = (dot(delta, eu) >= 0.0) & (speed[:, None] > 0.05)
    contact = torch.sigmoid(-separation / SOFT_M) * front[..., None]
    # Running maximum estimates whether a contact has occurred by tau.
    deficit = torch.cummax(contact, dim=-1).values.mean(-1)
    return deficit.amax(), deficit.detach().tolist()


def reuse_pair(rollout, model, original, z, edited, current, enc, trace=None):
    """One differentiated original in this replan. Only decode the new draw."""
    base = original.detach()
    same = torch.equal(edited, z)
    other = base if same else rollout(model, edited, current, enc, trace)
    return torch.stack((base, other)), same


def route_value(q, ego, line, area, horizon=2.0):
    # Piecewise derivative of the route coordinate and squared distance to the assigned roadblocks.
    h = ego.rear_axle.heading
    c, s = np.cos(h), np.sin(h)
    if horizon <= 0:
        return q.sum() * 0.0, {"progress_m": 0.0, "outside_m": []}
    k = min(20.0, horizon * 10.0)
    n = int(k)
    x = q[:n].to(device="cpu", dtype=torch.float64)
    if k > n:
        # Interpolate the last fractional sample even when less than 100 ms remains.
        lower = x[-1] if n else x.new_zeros(3)
        upper = q[n].to(x)
        angle = upper[2] - lower[2]
        offset = torch.cat((upper[:2] - lower[:2], torch.atan2(angle.sin(), angle.cos())[None]))
        x = torch.cat((x, (lower + (k - n) * offset)[None]))
    center = x[:, :2] + ego.car_footprint.vehicle_parameters.rear_axle_to_center * torch.stack(
        (x[:, 2].cos(), x[:, 2].sin()), 1
    )
    world = center @ x.new_tensor([[c, s], [-s, c]]) + x.new_tensor(ego.rear_axle.array)
    pts = shapely.points(world.detach().numpy())
    f = line.project(pts[-1])
    ds = f - line.project(shapely.Point(ego.center.x, ego.center.y))
    delta = np.subtract(
        line.interpolate(min(f + 0.1, line.length)).coords[0],
        line.interpolate(max(f - 0.1, 0.0)).coords[0],
    )
    tangent = delta / max(1e-10, np.linalg.norm(delta)) if 0 < f < line.length else np.zeros(2)
    advance = ds + (world[-1] - world[-1].detach()) @ torch.from_numpy(tangent)
    target = shapely.get_coordinates(shapely.get_point(shapely.shortest_line(pts, area), -1))
    dist2 = (world - torch.from_numpy(target)).square().sum(1)
    return advance - dist2.mean(), {
        "progress_m": float(ds),
        "outside_m": dist2.detach().sqrt().tolist(),
    }


def reserve(q, actors, vehicle, h, sim=None, ego=None):
    # Candidate rear-axle coordinates in the current ego frame.
    zero = q.new_zeros((), device="cpu", dtype=torch.double)
    if h <= 0 or not len(actors):
        return zero, {"checks": [], "margin": None}
    ticks = [j for j in (5, 10, 15, 20) if j * 0.1 <= h + 1.0e-6] or [max(1, int(10 * h + 1.0e-6))]
    j = torch.tensor(ticks)
    if sim is None:
        a = q[:23].to(device="cpu", dtype=torch.float64)
        xy = a[j - 1, :2]
        u = forward(a[j - 1, 2])
        path = torch.cat([a.new_zeros(1, 2), a[:, :2]])
        lo = (j - 2).clamp_min(0)
        speed = ((path[j + 2] - path[lo]) * u).sum(-1) / (0.1 * (j + 2 - lo).double())
    else:
        a = torch.as_tensor(sim, dtype=torch.float64)[j]
        theta = ego.rear_axle.heading
        c, s = math.cos(theta), math.sin(theta)
        xy = (a[:, :2] - a.new_tensor(ego.rear_axle.array)) @ a.new_tensor([[c, -s], [s, c]])
        u = forward(a[:, 2] - theta)
        speed = a[:, 3]
    u = u[:, None, :]
    v = side(u)
    b = forward(actors[:, 2])[None, :, :]
    shift = (
        actors[None, :, :2]
        + 0.1 * j[:, None, None].double() * actors[None, :, 3:5]
        - xy[:, None, :]
    )
    dot = lambda a, b: (a * b).sum(-1)
    c, s = dot(u, b).abs(), dot(v, b).abs()
    ahead = dot(shift, u)
    gap = ahead - vehicle.front_length - c * actors[:, 5] - s * actors[:, 6]
    lateral = dot(shift, v).abs() - vehicle.width / 2 - c * actors[:, 6] - s * actors[:, 5]
    closing = speed[:, None] - dot(actors[None, :, 3:5], u)
    margin = gap - speed[:, None].clamp_min(0) - 0.10 * closing - closing.square() / 6.0
    use = (closing > 0) & (ahead > vehicle.rear_axle_to_center) & (lateral <= 0)
    # Store signed tests for every actor. Columns follow the ids array.
    log = {
        "ticks": ticks,
        "margin": None,
        "checks": {
            "gap": gap.detach().tolist(),
            "lateral": lateral.detach().tolist(),
            "ahead": (ahead - vehicle.rear_axle_to_center).detach().tolist(),
            "closing": closing.detach().tolist(),
            "reserve": margin.detach().tolist(),
            "active": use.tolist(),
        },
    }
    if not use.any():
        return zero, log
    worst = margin[use].amin()
    log["margin"] = float(worst.detach())
    # Linear continuation below -10 m keeps finite, nonzero gradients.
    x = -worst / LENGTH
    return x.clamp_max(10.0).exp() * (1.0 + (x - 10.0).clamp_min(0)), log


def value(q, ego, line, area, actors, horizon):
    vehicle = ego.car_footprint.vehicle_parameters
    reward, _ = route_value(q, ego, line, area, horizon)
    risk, _ = ttc_cost(q, actors, vehicle, horizon)
    brake, _ = reserve(q, actors, vehicle, horizon)
    return reward - TTC_M * risk - PENALTY * brake
