import argparse
import csv
from collections import defaultdict
from pathlib import Path

FLEET = Path(__file__).resolve().parents[1] / "results" / "fleet"
RUNS = [
    ("6/3", "20261218t024105z", "20261219t041636z", "20261216t072653z"),
    ("4/1", "20261215t193954z", "20261219t014802z", "20261215t012728z"),
    ("10/1", "20261218t231605z", "20261218t231605z", "20261216t232316z"),
]


def boundary(run, policy):
    rates = defaultdict(list)
    with (FLEET / f"{run}-fleet" / "summary_strict.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            if row["policy"] == policy:
                rates[float(row["rate"])].append((row["seed"], row["slo_pass"]))
    best = None
    for rate, seeds in sorted(rates.items()):
        if sorted(seed for seed, _ in seeds) != ["0", "1", "2"]:
            raise ValueError(f"Incomplete seed set for {run} {policy} at {rate}")
        if any(passed != "1" for _, passed in seeds):
            if best is None:
                break
            return best, rate
        best = rate
    raise ValueError(f"No passing rate followed by a failure for {run} {policy}")


def comparisons():
    for fleet, lp_run, prefix_run, s3 in RUNS:
        lp, lp_next = boundary(lp_run, "lp_p2c")
        prefix, prefix_next = boundary(prefix_run, "prefix")
        plain, _ = boundary(s3, "lp")
        weighted, _ = boundary(s3, "weighted")
        yield (fleet, lp, prefix, lp / prefix, lp / prefix_next, lp_next / prefix,
               plain, weighted, plain / weighted)


if __name__ == "__main__":
    argparse.ArgumentParser(description="Recompute three-seed Strict goodput from the saved fleet CSVs.").parse_args()
    print("Fleet   LP+P2C   Prefix    L1    Grid bounds     LP   Weighted    S3")
    for fleet, lp, prefix, ratio, low, high, plain, weighted, s3 in comparisons():
        print(f"{fleet:5} {lp:8.2f} {prefix:8.2f} {ratio:5.2f}   {low:.2f}–{high:.2f}"
              f" {plain:7.2f} {weighted:9.2f} {s3:6.2f}")
