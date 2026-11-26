"""Small deterministic checks for the independent archive audit."""
import math
import unittest

from audit_final import holm, map_rows, paired_p, score


class AuditTests(unittest.TestCase):
    def test_exact_entity_scoring(self):
        rows = [
            {"text": "abcd", "gold": [["A", "ab", 0], ["B", "cd", 2]],
             "pred": [["A", "ab", 0], ["B", "c", 2]]},
            {"text": "ef", "gold": [], "pred": []},
        ]
        metrics = score(rows)
        self.assertEqual((metrics["tp"], metrics["fp"], metrics["fn"]), (1, 1, 1))
        self.assertEqual(metrics["f1"], .5)
        self.assertEqual(metrics["sent_em"], .5)

    def test_scoring_rejects_invalid_offset(self):
        with self.assertRaises(AssertionError):
            score([{"text": "ab", "gold": [["A", "ab", 1]], "pred": []}])

    def test_ordered_segments(self):
        raw = [{"text": "abcd", "labels": [[0, "A", 1, 2, "b"], [1, "B", 2, 4, "cd"]]}]
        rows = [
            {"text": "ab", "gold": [["A", "b", 1]], "pred": []},
            {"text": "cd", "gold": [["B", "cd", 0]], "pred": []},
        ]
        self.assertEqual(map_rows(rows, raw), [(0, 0), (0, 2)])

    def test_segmentation_cannot_cut_gold(self):
        raw = [{"text": "abcd", "labels": [[0, "A", 1, 3, "bc"]]}]
        with self.assertRaises(AssertionError):
            map_rows([{"text": "ab", "gold": [], "pred": []}], raw)

    def test_paired_df_two(self):
        self.assertAlmostEqual(paired_p([1, 2, 3], [0, 0, 0]),
                               1 - math.sqrt(6) / math.sqrt(7))
        self.assertEqual(paired_p([1, 1, 1], [1, 1, 1]), 1)
        self.assertEqual(paired_p([2, 2, 2], [1, 1, 1]), 0)

    def test_holm_monotonic_adjustment(self):
        result = holm({"a": .01, "b": .04, "c": .03})
        self.assertAlmostEqual(result["a"], .03)
        self.assertAlmostEqual(result["b"], .06)
        self.assertAlmostEqual(result["c"], .06)


if __name__ == "__main__":
    unittest.main()
