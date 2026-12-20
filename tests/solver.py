"""Optional solver test with upstream Diffusion Planner on PYTHONPATH."""

import unittest
from types import SimpleNamespace as Obj

import torch

from pace_planner.diffusion import branched, rollout
from pace_planner.pgno import guidance


class SolverTests(unittest.TestCase):
    def test_classifier_fork(self):
        def dit(x, t, **kwargs):
            return 0.9 * x

        dit.model_type = "x_start"
        decoder = Obj(dit=dit, _state_normalizer=Obj(inverse=lambda q: q))
        model = Obj(decoder=Obj(decoder=decoder))
        z = torch.ones(1, 1, 80, 4)
        current = torch.ones(1, 11, 4)
        enc = ({}, torch.ones(1, 10, 80, 4))
        with torch.no_grad():
            base = rollout(model, z, current, enc)
            for index in (0, 2):
                guide = guidance(lambda q: q[:, 0].sum(), 0.0125, True)
                control, edited = branched(model, z, current, enc, guide=guide, index=index)
                torch.testing.assert_close(control, base)
                self.assertTrue(guide.active)
                self.assertTrue(torch.isfinite(edited).all())
                self.assertFalse(torch.equal(edited, base))


if __name__ == "__main__":
    unittest.main()
