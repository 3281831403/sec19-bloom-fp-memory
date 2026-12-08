"""Benchmark the current membership gate at two sizes.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large

The script is self contained: it builds a deterministic workload, fits the
current implementation, serializes and restores it, scores the queries and
prints the quality and byte size next to the acceptance thresholds.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bloomgate import deserialize, fit, score, serialize  # noqa: E402

QUALITY_MIN = 0.85
SIZE_MAX = 1024


def make_workload(scale):
    distinct = 32 if scale == "small" else 600
    negatives = 320 if scale == "small" else 600
    rng = random.Random(20261119)
    inserted = [{"key": "obj/%04d" % index} for index in range(distinct)]
    known = ["obj/%04d" % index for index in range(distinct)]
    positives = rng.sample(known, len(known) // 2)
    missed = ["obj/miss-%04d" % index for index in range(negatives)]
    queries = [{"key": key} for key in positives + missed]
    truth = [True] * len(positives) + [False] * len(missed)
    order = list(range(len(queries)))
    rng.shuffle(order)
    return {
        "samples": inserted,
        "queries": [queries[index] for index in order],
        "truth": [truth[index] for index in order],
    }


def quality_of(preds, truth):
    false_pos = sum(1 for pred, real in zip(preds, truth) if pred and not real)
    false_neg = sum(1 for pred, real in zip(preds, truth) if not pred and real)
    negatives = sum(1 for real in truth if not real) or 1
    positives = sum(1 for real in truth if real) or 1
    return max(0.0, 1.0 - 4.0 * false_pos / negatives - 3.0 * false_neg / positives)


def main(argv=None):
    parser = argparse.ArgumentParser(description="membership gate benchmark")
    parser.add_argument("--scale", choices=("small", "large"), default="small")
    args = parser.parse_args(argv)
    workload = make_workload(args.scale)
    model = fit(workload["samples"])
    data = serialize(model)
    preds = score(deserialize(data), workload["queries"])
    quality = quality_of(preds, workload["truth"])
    verdict = "PASS" if quality >= QUALITY_MIN and len(data) <= SIZE_MAX else "FAIL"
    print(
        "scale=%s inserted=%d queries=%d quality=%.4f (min %.2f) size=%d (max %d) result=%s"
        % (
            args.scale,
            len(workload["samples"]),
            len(workload["queries"]),
            quality,
            QUALITY_MIN,
            len(data),
            SIZE_MAX,
            verdict,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())