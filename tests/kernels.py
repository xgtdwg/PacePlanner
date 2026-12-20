"""Optional CPU checks. No driving simulator or weights are loaded."""

import unittest
from types import SimpleNamespace as Obj

import numpy as np
import shapely
import torch

from pace_planner.flowdrive import branched
from pace_planner.objective import value
from pace_planner.pgno import candidates, edit_noise, guidance
from pace_planner.selection import rank


class KernelTests(unittest.TestCase):
    def test_noise(self):
        z = torch.zeros(1, 40, 4)
        grad = torch.ones_like(z)
        for frame in (None, 5):
            x = edit_noise(z, grad, 0.1, frame)
            torch.testing.assert_close(x.square().mean().sqrt(), torch.tensor(0.1))
            torch.testing.assert_close(x, edit_noise(z, grad, 0.1, frame))
            self.assertIs(edit_noise(z, z, 0.1, frame), z)
        self.assertFalse(torch.equal(edit_noise(z, grad, 0.1, 5), edit_noise(z, grad, 0.1, 6)))

    def test_reuse_and_objective(self):
        vehicle = Obj(
            width=2.0, length=5.0, rear_axle_to_center=1.0, front_length=3.5, rear_length=1.5
        )
        ego = Obj(
            rear_axle=Obj(heading=0.0, array=np.zeros(2)),
            center=Obj(x=1.0, y=0.0),
            car_footprint=Obj(vehicle_parameters=vehicle),
        )
        line = shapely.LineString([(0.0, 0.0), (100.0, 0.0)])
        area = line.buffer(4.0)
        actors = torch.tensor([[24.0, 0.0, 0.0, 1.0, 0.0, 2.0, 1.0]], dtype=torch.float64)
        original = torch.zeros(1, 40, 4)
        original[0, :, 0] = torch.arange(1, 41) * 0.5
        calls = []

        def decode(model, z, current, enc, trace=None):
            calls.append(1)
            return z[..., :3]

        for h, n in ((0.0, 1), (2.0, 2)):
            calls.clear()

            def objective(q, h=h):
                return value(q, ego, line, area, actors, h)

            batch = candidates(decode, None, original, None, None, objective, 0.1)
            self.assertEqual(len(calls), n)
            self.assertTrue(torch.isfinite(batch).all())
            torch.testing.assert_close(batch[0], original[..., :3])

    def test_guidance_mask(self):
        noisy = torch.ones(1, 11, 324, requires_grad=True)
        physical = noisy.reshape(1, 11, 81, 4)[:, 0, 1:]
        guide = guidance(lambda q: q[:, 0].sum(), 0.0125, True)
        update = guide(physical, noisy, 2)
        self.assertEqual(torch.count_nonzero(update[:, 1:]), 0)
        self.assertEqual(torch.count_nonzero(update[:, 0, :4]), 0)
        self.assertAlmostEqual(update[:, 0, 4:].square().mean().sqrt().item(), 0.0125)

    def test_flow_fork(self):
        class Scheduler:
            config = Obj(num_train_timesteps=10)

            def set_timesteps(self, n):
                self.timesteps = range(n)
                self.sigmas = torch.linspace(1, 0, n + 1)

            def step(self, v, t, state):
                return Obj(prev_sample=state - v / 8)

        model = Obj(
            noise_scheduler=Scheduler(),
            action_normalizer=Obj(inverse=lambda x: x),
            decoder=lambda x, t, global_cond: x * 0.1,
        )
        z = torch.ones(1, 40, 4)
        current = torch.ones(1, 4)
        for index in (3, 4):
            guide = guidance(lambda q: q[:, 0].sum(), 0.4, False)
            with torch.no_grad():
                base, edited = branched(model, z, current, {}, guide=guide, index=index)
                control, _ = branched(model, z, current, {}, index=index)
            torch.testing.assert_close(base, control)
            self.assertTrue((edited[..., 0] > base[..., 0]).all())

    def test_priority(self):
        def winner(gate, ttc, progress):
            return rank([gate], ttc, [1, 1], progress, [0, 0], [0, 0], {}, [1, 1])[1]

        self.assertEqual(winner([0, 0], [0, 1], [0, 1]), 0)
        self.assertEqual(winner([1, 1], [1, 1], [1, 1]), 0)
        self.assertEqual(winner([1, 1], [1, 1], [0, 1]), 1)
        self.assertEqual(winner([1, 0], [0, 1], [0, 1]), 0)


if __name__ == "__main__":
    unittest.main()
