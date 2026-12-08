"""Public multi-objective checks for the membership gate.

Both objectives are asserted by every test: the membership quality has to stay
above ``QUALITY_MIN`` and the serialized filter has to stay within ``SIZE_MAX``
bytes.  A filter that stores the raw identifiers keeps quality high but blows
the byte budget; a one bit per key filter fits the budget but floods the query
stream with false positives.  Only a balanced construction passes.
"""

from __future__ import annotations

import random

from bloomgate import deserialize, fit, score, serialize

QUALITY_MIN = 0.85
SIZE_MAX = 1024


def make_workload(seed, distinct, miss=320, dup=0.12):
    """Deterministic identifiers, insertions and membership questions."""
    rng = random.Random(seed)
    prefix = ("acct", "order", "cart", "ship", "bill", "user")[seed % 6]
    inserted = []
    for index in range(distinct):
        key = "%s/%03d/%04d" % (prefix, seed, index)
        inserted.append({"key": key})
        if rng.random() < dup:
            inserted.append({"key": key})
    rng.shuffle(inserted)
    known = sorted({row["key"] for row in inserted})
    positives = rng.sample(known, max(1, len(known) // 2))
    negatives = ["%s/%03d/miss-%04d" % (prefix, seed, index) for index in range(miss)]
    queries = [{"key": key} for key in positives] + [{"key": key} for key in negatives]
    truth = [True] * len(positives) + [False] * len(negatives)
    order = list(range(len(queries)))
    rng.shuffle(order)
    return {
        "samples": inserted,
        "queries": [queries[i] for i in order],
        "truth": [truth[i] for i in order],
    }


def quality_of(preds, truth):
    """One minus the weighted false positive and false negative rates."""
    false_pos = sum(1 for pred, real in zip(preds, truth) if pred and not real)
    false_neg = sum(1 for pred, real in zip(preds, truth) if not pred and real)
    neg = sum(1 for real in truth if not real) or 1
    pos = sum(1 for real in truth if real) or 1
    return max(0.0, 1.0 - 4.0 * false_pos / neg - 3.0 * false_neg / pos)


def build(seed, distinct, miss=320, dup=0.12):
    """Fit, serialize, restore and score; quality and bytes of the same run."""
    workload = make_workload(seed, distinct, miss, dup)
    model = fit(workload["samples"])
    data = serialize(model)
    restored = deserialize(data)
    preds = score(restored, workload["queries"])
    assert isinstance(preds, list) and len(preds) == len(workload["queries"])
    assert all(isinstance(value, bool) for value in preds)
    assert score(deserialize(data), workload["queries"]) == preds
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, distinct, miss=320, dup=0.12):
    """Both objectives have to hold in the same run."""
    quality, size = build(seed, distinct, miss, dup)
    assert quality >= QUALITY_MIN, "quality %.4f below %.2f" % (quality, QUALITY_MIN)
    assert size <= SIZE_MAX, "size %d above %d" % (size, SIZE_MAX)
    return quality, size


CASES = {
    "baseline": {"seed": 11, "distinct": 240},
    "medium": {"seed": 12, "distinct": 360},
    "similar": {"seed": 13, "distinct": 300, "dup": 0.05},
    "duplicates": {"seed": 14, "distinct": 420, "dup": 0.35},
    "balanced": {"seed": 15, "distinct": 480, "miss": 260},
}


def test_baseline_budget():
    assert_balanced(**CASES["baseline"])


def test_medium_budget():
    assert_balanced(**CASES["medium"])


def test_similar_identifiers():
    assert_balanced(**CASES["similar"])


def test_duplicate_heavy_stream():
    assert_balanced(**CASES["duplicates"])


def test_roundtrip_split():
    assert_balanced(**CASES["balanced"])