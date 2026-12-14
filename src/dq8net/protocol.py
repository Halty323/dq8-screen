"""The contract between the server and a volunteer client.

Everything here is shared by both sides and must stay byte-compatible: the unit
id a client reports, the hash it checks a payload against, and the comparison
that decides whether two clients agree all depend on the same canonical JSON.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

PROTOCOL_VERSION = 1

# Unit kinds a client may be asked to run. A client advertises the kinds it
# knows; the server never leases a kind the client did not advertise, so an old
# client cannot be handed work it would silently get wrong.
#
# The version is part of the lease. If the computation changes, the kind gets a
# new version and old clients stop receiving it, exactly as a changed campaign
# definition becomes a different campaign.
UNIT_KINDS: dict[str, int] = {
    # Score a candidate structure against a published footprint: Track B's
    # coverage-and-specificity objective, pure geometry, no GPU and no licence.
    "cover-score": 1,
}

# One unit is a batch of candidates or poses, because a work unit should be
# minutes of work and one pose is a sixth of a second. These are the aggregate
# fields two clients are compared on, and how far they may differ before the
# server calls it a divergence.
#
# The objective is deterministic, so the tolerances are tight; they are not
# zero because a different numpy build can move the last bits of a sum of tens
# of thousands of floats, and an honest volunteer must not be quarantined for
# running a different BLAS.
COVER_SCORE_TOLERANCE: dict[str, float] = {
    "n_items": 0.0,
    "sum_coverage_A2": 0.5,
    "max_coverage_A2": 0.2,
    "sum_total_buried_A2": 0.5,
    "mean_specificity": 0.002,
    "max_specificity": 0.002,
    "sum_hard_clashes": 0.0,
    "passing": 0.0,
}


def canonical(obj: Any) -> str:
    """The one JSON spelling of an object, so that hashes agree everywhere."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True)


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def payload_digest(kind: str, payload: dict, inputs: list[dict]) -> str:
    """What a client checks before it runs anything.

    Covers the kind, the parameters and the content hash of every input file,
    so a payload cannot be pointed at a different structure after the fact.
    """
    return sha256_json({
        "protocol": PROTOCOL_VERSION,
        "kind": kind,
        "kind_version": UNIT_KINDS.get(kind),
        "payload": payload,
        "inputs": sorted(
            [{"name": i["name"], "sha256": i["sha256"]} for i in inputs],
            key=lambda i: i["name"]),
    })


class ProtocolError(RuntimeError):
    pass


def check_result_shape(kind: str, result: Any) -> dict:
    """Reject a malformed result at the door, before it reaches the database."""
    if not isinstance(result, dict):
        raise ProtocolError("result must be a JSON object")
    if kind == "cover-score":
        missing = [k for k in COVER_SCORE_TOLERANCE if k not in result]
        if missing:
            raise ProtocolError(f"cover-score result is missing {missing}")
        for k in COVER_SCORE_TOLERANCE:
            v = result[k]
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                raise ProtocolError(f"{k} must be a number, got {v!r}")
            if not math.isfinite(float(v)):
                raise ProtocolError(f"{k} is not finite")
    return result


def tolerance_for(kind: str, override: dict | None = None) -> dict[str, float]:
    base = dict(COVER_SCORE_TOLERANCE) if kind == "cover-score" else {}
    if override:
        base.update({k: float(v) for k, v in override.items()})
    return base


def compare(a: dict, b: dict, tolerance: dict[str, float]) -> dict:
    """Do two answers to the same unit agree?

    Returns the worst field and how far apart it was, so a divergence can be
    reported as a number rather than as a yes or no.
    """
    worst: tuple[str, float, float] | None = None
    for field, tol in tolerance.items():
        if field not in a or field not in b:
            return {"agree": False, "field": field, "delta": None,
                    "reason": "field missing from one of the results"}
        delta = abs(float(a[field]) - float(b[field]))
        excess = delta - float(tol)
        if worst is None or excess > worst[1]:
            worst = (field, excess, delta)
    if worst is None:
        return {"agree": True, "field": None, "delta": 0.0,
                "tolerance": None, "reason": ""}
    worst_field, worst_excess, worst_delta = worst
    agree = worst_excess <= 0
    return {"agree": agree, "field": worst_field, "delta": round(worst_delta, 6),
            "tolerance": tolerance.get(worst_field),
            "reason": "" if agree else
                      f"{worst_field} differs by {worst_delta:.6g}, tolerance "
                      f"{tolerance.get(worst_field)}"}


def consensus(results: list[dict], tolerance: dict[str, float]) -> dict:
    """Decide a unit from the answers in hand.

    Agreement is by clustering, not by voting on an exact value: results that
    agree with each other within tolerance form a group, and the largest group
    wins. With two results that agree, that is a quorum of two. With two that
    disagree, there is no majority and the unit needs a third.
    """
    if not results:
        return {"state": "pending", "groups": 0}
    groups: list[list[int]] = []
    for i, r in enumerate(results):
        for g in groups:
            if compare(results[g[0]], r, tolerance)["agree"]:
                g.append(i)
                break
        else:
            groups.append([i])
    groups.sort(key=len, reverse=True)
    biggest = groups[0]
    if len(groups) == 1:
        state = "agreed"
    elif len(biggest) > len(groups[1]):
        state = "majority"
    else:
        state = "split"
    return {
        "state": state,
        "groups": len(groups),
        "group_sizes": [len(g) for g in groups],
        "winning_indices": biggest,
        "disagreeing_indices": [i for g in groups[1:] for i in g],
        "value": results[biggest[0]] if state != "split" else None,
    }
