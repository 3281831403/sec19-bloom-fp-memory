"""Membership gate for request identifiers.

The gate keeps a compact bitmap so a lookup never hits storage.  The bitmap has
a fixed size that is tuned for the burst sizes seen in the default deployment.
"""

from __future__ import annotations

import hashlib

BITS = 512
PROBES = 3
HEADER = b"BF1"


def _probes(key, bits, count):
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    first = int.from_bytes(digest[0:8], "big")
    step = int.from_bytes(digest[8:16], "big") | 1
    return [(first + index * step) % bits for index in range(count)]


def fit(samples):
    """Mark the observed identifiers in the bitmap."""
    table = bytearray(BITS // 8)
    for row in samples:
        for position in _probes(str(row["key"]), BITS, PROBES):
            table[position >> 3] |= 1 << (position & 7)
    return {"bits": BITS, "probes": PROBES, "table": bytes(table)}


def score(model, queries):
    """Report whether each identifier is probably known."""
    bits = model["bits"]
    probes = model["probes"]
    table = model["table"]
    answers = []
    for row in queries:
        present = True
        for position in _probes(str(row["key"]), bits, probes):
            if not table[position >> 3] & (1 << (position & 7)):
                present = False
                break
        answers.append(present)
    return answers


def serialize(model):
    """Encode header plus bitmap; the length is the memory cost."""
    return HEADER + ("%d %d\n" % (model["bits"], model["probes"])).encode("ascii") + bytes(model["table"])


def deserialize(data):
    """Rebuild the bitmap from the serialized bytes."""
    if not data.startswith(HEADER):
        raise ValueError("bad magic")
    split = data.index(b"\n")
    bits, probes = (int(part) for part in data[len(HEADER):split].split())
    return {"bits": bits, "probes": probes, "table": bytes(data[split + 1:])}