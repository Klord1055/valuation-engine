import unittest
import math
from valuation.model import Assumptions, lbo, max_entry_multiple


class EntryPrice(unittest.TestCase):
    def roundtrip(self, a, leverage, exit_multiple, target):
        m = max_entry_multiple(a, leverage, .08, exit_multiple, target)
        self.assertTrue(math.isfinite(m))
        self.assertAlmostEqual(lbo(a, m, leverage, .08, exit_multiple)["irr"], target, places=8)
        self.assertLess(lbo(a, m + .0001, leverage, .08, exit_multiple)["irr"], target)
        return m

    def test_uncapped_high_growth(self):
        a = Assumptions(growth=(.40,)*5, ebitda_margin=(.10,.15,.20,.25,.30))
        self.assertGreater(self.roundtrip(a, 3., 15., .15), 40.)

    def test_small_positive_equity(self):
        a = Assumptions()
        target = lbo(a, 4.005, 4., .08, 10.)["irr"]
        self.assertAlmostEqual(self.roundtrip(a, 4., 10., target), 4.005)

    def test_shorter_horizon(self):
        self.roundtrip(Assumptions(growth=(.1,.1), ebitda_margin=(.2,.2)), 3., 10., .12)

    def test_wipeout(self):
        self.assertTrue(math.isnan(max_entry_multiple(Assumptions(), 20., .20, 1., .10)))
