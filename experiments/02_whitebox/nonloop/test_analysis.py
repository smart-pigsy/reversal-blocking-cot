import unittest
import numpy as np
from probes import targets_for, measure, curve
from summarize import aggregate
from shared import MODES


class Analysis(unittest.TestCase):
    def test_threshold(self):
        self.assertEqual(list(targets_for(np.arange(26))[1]), ["whole"])
        folds, digits, chance, y = targets_for(np.arange(27))
        self.assertEqual(list(digits), ["tens", "ones"])
        self.assertEqual(digits["tens"][5], 0)
        self.assertEqual(sorted(len(t) for _, t in folds), [5, 5, 5, 6, 6])
        self.assertEqual(sorted(np.concatenate([t for _, t in folds])), list(range(27)))
        for tr, te in folds:
            self.assertFalse(set(tr) & set(te))
        self.assertEqual(measure(y, digits, chance)["skill"], 1)
        y[0, 10:] = y[1, 10:]
        y[1, :10] = y[11, :10]
        self.assertEqual(measure(y, digits, chance)["joint_oof_accuracy"], 25 / 27)
        self.assertEqual(list(targets_for(np.arange(101))[1]), ["hundreds", "tens", "ones"])

    def test_curve(self):
        c = curve([dict(skill=v) for v in (0.1, 0.5, 0.2, 0.7, 0.7)], 2)
        self.assertEqual((c["first_ge_05"], c["peak_layer"], c["mid_skill"]), (1, 3, 0.2))

    def test_two_denominators(self):
        items = [
            dict(base_A_ok=True, base_B_ok=b, **{m: dict(follow_donor=b, stay_host=False) for m in MODES})
            for b in (True, False)
        ]
        a = aggregate(items)
        self.assertEqual(a["all"]["swap_last2"]["follow_donor"], 0.5)
        self.assertEqual(a["all"]["swap_last2"]["other_n"], 1)
        self.assertEqual(a["both_correct"]["swap_last2"]["follow_donor"], 1)
