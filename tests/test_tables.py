"""Run with python -m unittest discover -s tests."""

import unittest

from evaluation.metrics import DATA, Drive, index_rows, load, split
from evaluation.tables import build, preservation, select
from reproduce import check


class Reproduction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load()

    def test_manuscript(self):
        check(build(*self.data))

    def test_tune_without_evaluation_results(self):
        groups, _, tune, test = self.data
        set_tune = set(tune)
        restricted = {
            k: {i: row for i, row in rows.items() if i in set_tune} for k, rows in groups.items()
        }
        picked, _ = select(restricted, tune)
        self.assertEqual(picked, select(groups, tune)[0])
        self.assertTrue(set(tune).isdisjoint(test))
        self.assertEqual(picked["fd", "pgno"].strength, 0.10)
        self.assertEqual(picked["dp", "pgno"].strength, 0.25)
        self.assertEqual(picked["fd", "guidance"][4:], (0.4, 4))
        self.assertEqual(picked["dp", "guidance"][4:], (0.0125, 0))

    def test_detect_split_leakage(self):
        cases = index_rows(DATA / "interplan.csv", "token")
        cases[self.data[2][0]]["set"] = "evaluation"
        with self.assertRaisesRegex(ValueError, "Split mismatch"):
            split(cases)

    def test_preservation_includes_ties(self):
        a = Drive(0, 0, 0, 1, 1, 1, 1)
        base = {1: a, 2: a, 3: a}
        edited = {1: a, 2: a._replace(progress=0.01, comfort=0), 3: a._replace(ttc=0)}
        self.assertEqual(preservation(base, edited, base, None), [3, 2, 1])
        self.assertEqual(preservation(base, edited, base, 0.01), [1, 1, 0])
