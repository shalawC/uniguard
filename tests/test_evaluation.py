import csv
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from uniguard.collateral import compare_policies  # noqa: E402
from uniguard.datasets import Record, load_raid_csv  # noqa: E402
from uniguard.evaluate import evaluate_detector, evaluate_scanner  # noqa: E402
from uniguard.metrics import auroc, bootstrap_ci, evasion_rate, tpr_at_fpr  # noqa: E402


class MetricTests(unittest.TestCase):
    def test_auroc(self):
        self.assertEqual(auroc([0.9, 0.8], [0.1, 0.2]), 1.0)
        self.assertEqual(auroc([0.1], [0.9]), 0.0)
        self.assertEqual(auroc([0.5, 0.5], [0.5, 0.5]), 0.5)
        self.assertTrue(math.isnan(auroc([], [1.0])))

    def test_tpr_at_fpr(self):
        neg = [i / 100 for i in range(100)]
        tpr, thr = tpr_at_fpr([0.995, 0.5], neg, 0.01)
        self.assertEqual(thr, 0.98)
        self.assertEqual(tpr, 0.5)

    def test_evasion_rate(self):
        self.assertEqual(evasion_rate([0.9, 0.9, 0.1], [0.2, 0.95, 0.1], 0.5), 0.5)

    def test_bootstrap_ci_brackets_estimate(self):
        lo, hi = bootstrap_ci(auroc, [0.6, 0.7, 0.9, 0.4], [0.3, 0.5, 0.2, 0.65], n_boot=200)
        self.assertLessEqual(lo, auroc([0.6, 0.7, 0.9, 0.4], [0.3, 0.5, 0.2, 0.65]))
        self.assertGreaterEqual(hi, lo)


def _toy_records():
    """Machine texts use the word 'delve'; the attack hides it from a naive detector."""
    recs = []
    for i in range(10):
        recs.append(Record(f"we delve into topic {i}", 1, "none", id=f"m{i}"))
        recs.append(Record(f"my notes on topic {i}", 0, "none", id=f"h{i}"))
        recs.append(Record(f"we del\u200bve into topic {i}", 1, "zero_width_space", source_id=f"m{i}"))
        recs.append(Record(f"my no\u200btes on topic {i}", 0, "zero_width_space", source_id=f"h{i}"))
    return recs


def toy_detector(texts):
    return [1.0 if "delve" in t else 0.0 for t in texts]


class EvaluateTests(unittest.TestCase):
    def test_sanitizing_restores_detection(self):
        rows = evaluate_detector(_toy_records(), toy_detector, policies=(None, "minimal"))
        get = {(r["attack"], r["policy"]): r for r in rows}
        self.assertEqual(get[("none", "raw")]["auroc"], 1.0)
        self.assertEqual(get[("zero_width_space", "raw")]["auroc"], 0.5)
        self.assertEqual(get[("zero_width_space", "minimal")]["auroc"], 1.0)
        self.assertEqual(get[("zero_width_space", "minimal")]["tpr_deploy"], 1.0)
        # paired: every clean machine text is detected; the attack hides all of them
        self.assertEqual(get[("zero_width_space", "raw")]["n_pairs"], 10)
        self.assertEqual(get[("zero_width_space", "raw")]["evasion_deploy"], 1.0)
        self.assertEqual(get[("zero_width_space", "minimal")]["evasion_deploy"], 0.0)
        self.assertNotIn("evasion_deploy", get[("none", "raw")])

    def test_scanner_separates_attacked_text(self):
        rows = evaluate_scanner(_toy_records())
        self.assertEqual(rows[0]["attack"], "zero_width_space")
        self.assertEqual(rows[0]["auroc_vs_clean"], 1.0)
        self.assertEqual(rows[0]["flagged_rate"], 1.0)
        self.assertEqual(rows[0]["clean_flagged_rate"], 0.0)

    def test_collateral_reports(self):
        docs = ["\u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645", "plain text", "ok \u2764\ufe0f"]
        reps = {r.policy: r for r in compare_policies(docs)}
        self.assertEqual(reps["minimal"].documents_changed, 0)
        self.assertEqual(reps["standard"].documents_changed, 0)
        self.assertEqual(reps["aggressive"].documents_changed, 2)
        self.assertIn("strip:invisible", reps["aggressive"].by_rule)

    def test_raid_csv_loader(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "raid.csv")
            with open(path, "w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["id", "adv_source_id", "model", "attack", "domain", "generation"])
                w.writerow(["1", "1", "human", "none", "news", "a human text"])
                w.writerow(["2", "3", "gpt4", "homoglyph", "news", "a m\u0430chine text"])
                w.writerow(["3", "3", "gpt4", "none", "abstracts", "a machine text"])
            recs = list(load_raid_csv(path))
            self.assertEqual([r.label for r in recs], [0, 1, 1])
            self.assertEqual(recs[1].attack, "homoglyph")
            self.assertEqual(len(list(load_raid_csv(path, domains=["news"]))), 2)
            self.assertEqual(len(list(load_raid_csv(path, limit=1))), 1)


if __name__ == "__main__":
    unittest.main()
