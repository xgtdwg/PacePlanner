"""Exercise one PGNO update on CPU with a synthetic straight-road decoder."""

import argparse
from types import SimpleNamespace

import numpy as np
import shapely
import torch

from pace_planner.objective import route_value, value
from pace_planner.pgno import candidates


def decode(model, noise, current, enc, trace=None):
    """Integrate a toy speed profile at 10 Hz, using the planner decoder interface."""
    speed = 4.0 + torch.tanh(noise[..., 0])
    x = torch.cumsum(0.1 * speed, dim=1)
    zero = torch.zeros_like(x)
    return torch.stack((x, zero, zero), dim=-1)


def run(step):
    vehicle = SimpleNamespace(
        width=2.0, front_length=3.5, rear_length=1.5, rear_axle_to_center=1.0
    )
    ego = SimpleNamespace(
        rear_axle=SimpleNamespace(heading=0.0, array=np.zeros(2)),
        center=SimpleNamespace(x=1.0, y=0.0),
        car_footprint=SimpleNamespace(vehicle_parameters=vehicle),
    )
    route = shapely.LineString([(0.0, 0.0), (80.0, 0.0)])
    area = route.buffer(3.5)
    actors = torch.empty((0, 7), dtype=torch.float64)
    noise = torch.randn((1, 40, 4), generator=torch.Generator().manual_seed(520))

    def objective(poses):
        return value(poses, ego, route, area, actors, 2.0)

    plans = candidates(decode, None, noise, None, None, objective, step)
    return [route_value(plan[0], ego, route, area)[1]["progress_m"] for plan in plans]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=float, default=0.10, help="RMS noise step size")
    args = parser.parse_args()
    if not np.isfinite(args.step) or args.step < 0:
        parser.error("Use a finite, nonnegative step size.")
    original, updated = run(args.step)
    print("Synthetic example | Two-second route progress")
    print(f"Original candidate   {original:.3f} m")
    print(f"Updated candidate    {updated:.3f} m")
