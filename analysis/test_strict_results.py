import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import strict_results


class StrictResultsTest(unittest.TestCase):
    def test_saved_comparisons(self):
        ratios = [(fleet, round(l1, 2), round(s3, 2))
                  for fleet, _, _, l1, _, _, _, _, s3 in strict_results.comparisons()]
        self.assertEqual(ratios, [("6/3", 2.00, 1.21), ("4/1", 1.50, 1.95), ("10/1", 1.19, 1.95)])

    def test_first_failure_and_seed_coverage(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(strict_results, "FLEET", Path(tmp)):
            run = Path(tmp) / "test-fleet"
            run.mkdir()
            for seeds in [(0, 1, 2), (0, 1), (0, 0, 2)]:
                with (run / "summary_strict.csv").open("w", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow(["policy", "rate", "seed", "slo_pass"])
                    for rate in (10, 20, 30):
                        for seed in seeds:
                            writer.writerow(["lp", rate, seed, int((rate, seed) != (20, 1))])
                if seeds == (0, 1, 2):
                    self.assertEqual(strict_results.boundary("test", "lp"), (10, 20))
                else:
                    with self.assertRaises(ValueError):
                        strict_results.boundary("test", "lp")


if __name__ == "__main__":
    unittest.main()
