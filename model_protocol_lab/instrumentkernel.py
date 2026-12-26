"""Shared producer-side instrument kernel.

One implementation of the pure helpers the instrument modules
previously copied per module: text/id digests, canonical JSON
fingerprinting, deterministic draws, and record-cell accessors.
Producers import these names so each module keeps its public
surface; the diffreports mirrors deliberately do NOT import
this module -- mirror validators recompute independently, and
sharing this code across that boundary would let a producer
bug validate itself. One accepted exception (BH18-9, RR-03):
the negation mirror deliberately shares
``negation.aggregate_candidate`` / ``protocol_fingerprint`` /
``digest_text`` (the shape is independently gated, and literal
golden pins in the kernel pin tests anchor the shared values);
every other mirror recomputes independently.

This module is a leaf: it imports only the standard library
(and, for the classification guard, the exception taxonomy in
``core``, itself a leaf).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from typing import Any

from .core import ProtocolViolationError

__all__ = [
    "canonical_json",
    "canonical_json_unsorted",
    "cell_detail",
    "cell_get",
    "cell_verdict",
    "classify_headline",
    "decompose_pair",
    "derive_draw",
    "derive_namespaced",
    "digest_bytes",
    "digest_ids",
    "digest_ids_json",
    "digest_text",
    "digest_text_surrogatepass",
    "fingerprint_of",
    "fingerprint_of_unsorted",
    "fixture_set_sha256",
    "ids_identical",
    "rate",
    "selection_over",
]


def digest_bytes(data: bytes) -> str:
    """Return the SHA-256 hex digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def digest_text(text: str) -> str:
    """Hash text as strict UTF-8; lone surrogates raise."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def digest_text_surrogatepass(text: str) -> str:
    """Hash text as UTF-8 with surrogatepass; lone surrogates hash."""
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def canonical_json(payload: Any) -> str:
    """Serialize ``payload`` as compact, key-sorted, ASCII JSON."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def fingerprint_of(payload: Any) -> str:
    """Hash the canonical JSON form of ``payload``."""
    return digest_text(canonical_json(payload))


def canonical_json_unsorted(payload: Any) -> str:
    """Serialize ``payload`` as compact ASCII JSON, insertion order kept.

    A different wire format from :func:`canonical_json`: the
    generated-row grounds hash rows whose dicts carry producer
    insertion order, and recorded ground digests bind to those
    bytes. Sorting here would silently change every such digest
    whose rows contain a non-sorted dict.
    """
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=True)


def fingerprint_of_unsorted(payload: Any) -> str:
    """Hash the insertion-order JSON form of ``payload``."""
    return digest_text(canonical_json_unsorted(payload))


def digest_ids(ids: Iterable[int]) -> str:
    """Hash a token-id sequence as comma-separated ASCII integers.

    Elements are coerced with ``int()`` (the majority producer
    behaviour); for genuine token ids (``int``) this is the
    identity, so every producer copy agrees byte-for-byte.
    """
    return hashlib.sha256(",".join(str(int(i)) for i in ids).encode("ascii")).hexdigest()


def digest_ids_json(ids: Iterable[int]) -> str:
    """Hash a token-id sequence as a compact JSON array.

    A different wire format from :func:`digest_ids`; the two
    must never be merged (recorded digests bind to each form).
    """
    canonical = json.dumps(list(ids), separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def fixture_set_sha256(fixture_ids: Sequence[str]) -> str:
    """Hash the sorted fixture identifiers, newline-joined."""
    return hashlib.sha256("\n".join(sorted(fixture_ids)).encode("utf-8")).hexdigest()


def derive_draw(material: str) -> int:
    """One deterministic draw: first 8 SHA-256 bytes, big-endian.

    The material string is ASCII by construction at every call
    site (seed, namespace, indices); encoding is pinned to
    ASCII so a non-ASCII material fails closed instead of
    silently hashing different bytes than the mirror expects.
    """
    return int.from_bytes(hashlib.sha256(material.encode("ascii")).digest()[:8], "big")


def derive_namespaced(seed: int, namespace: str, index: int, slot: int, counter: int) -> int:
    """The common ``seed|namespace|index|slot|counter`` draw."""
    return derive_draw(f"{seed}|{namespace}|{index}|{slot}|{counter}")


def cell_get(record: dict[str, Any], key: str) -> dict[str, Any] | None:
    """Return ``record["cells"][key]`` when both levels are dicts.

    Exact-type checks (``type() is dict``), matching the
    fail-closed producer copies: a dict subclass cell is not
    a producer cell and reads as absent.
    """
    cells = record.get("cells")
    if type(cells) is not dict:
        return None
    cell = cells.get(key)
    return cell if type(cell) is dict else None


def cell_verdict(cell: dict[str, Any] | None) -> bool:
    """True only when ``cell`` carries the exact verdict ``True``.

    A missing or non-``True`` verdict reads False (fail-closed)
    instead of raising ``KeyError`` or accepting truthy values
    the producer never emits (producer verdicts are ``bool()``).
    """
    return cell is not None and cell.get("verdict") is True


def cell_detail(record: dict[str, Any], key: str) -> str:
    """Return ``record["cell_details"][key]`` when it is a string.

    Exact-dict only, matching :func:`cell_get` and the diff
    mirrors: a dict subclass is not a producer record (BH18-3).
    """
    details = record.get("cell_details")
    if type(details) is not dict:
        return ""
    detail = details.get(key, "")
    return detail if type(detail) is str else ""


def rate(numerator: int, denominator: int) -> float | None:
    """A rate is None iff its denominator is 0."""
    return numerator / denominator if denominator else None


def ids_identical(record: dict[str, Any], control_key: str, arm_key: str) -> bool:
    """Whether two recorded id digests are present and equal.

    Derived from the recorded id digests alone. The control
    digest must be a non-empty string (a digest the producer
    emits is 64 hex chars; an empty string is not a digest).
    """
    digests = record.get("id_digests")
    if not isinstance(digests, dict):
        return False
    control = digests.get(control_key)
    return type(control) is str and control != "" and control == digests.get(arm_key)


def decompose_pair(first_cell: dict[str, Any], second_cell: dict[str, Any]) -> str:
    """Classify a completed pair by answer and boundary evidence.

    ``boundary_only`` requires both answer digests to be the same
    non-empty string: two missing digests are absent evidence, not
    agreement (BH18-7). ``exact_only`` requires ``boundary_found``
    to be exactly ``True`` on both cells. Anything else is
    ``mixed``.
    """
    first_digest = first_cell.get("answer_digest")
    if (
        type(first_digest) is str
        and first_digest != ""
        and first_digest == second_cell.get("answer_digest")
    ):
        return "boundary_only"
    if first_cell.get("boundary_found") is True and second_cell.get("boundary_found") is True:
        return "exact_only"
    return "mixed"


def classify_headline(
    control_passes: int,
    wrong_values: int,
    n_incomplete: int,
    *,
    min_d: int,
    min_j: int,
    max_incomplete: int,
) -> str:
    """Apply the frozen completion guard to paired discordance counts.

    Thresholds are parameters, not constants: each instrument
    passes its own frozen ``MIN_D``/``MIN_J``/``MAX_INCOMPLETE``
    so a future protocol revision moves one instrument's guard
    without touching the others.
    """
    # Sequential single-condition checks (cycle 301): each guard
    # line and arc is individually measured, where a wrapped
    # BoolOp chain's operand lines are deferred-class evidence.
    if type(control_passes) is not int:
        raise ProtocolViolationError("invalid_discordance_counts")
    if type(wrong_values) is not int:
        raise ProtocolViolationError("invalid_discordance_counts")
    if type(n_incomplete) is not int:
        raise ProtocolViolationError("invalid_discordance_counts")
    if type(min_d) is not int:
        raise ProtocolViolationError("invalid_discordance_counts")
    if type(min_j) is not int:
        raise ProtocolViolationError("invalid_discordance_counts")
    if type(max_incomplete) is not int:
        raise ProtocolViolationError("invalid_discordance_counts")
    if wrong_values < 0:
        raise ProtocolViolationError("invalid_discordance_counts")
    if n_incomplete < 0:
        raise ProtocolViolationError("invalid_discordance_counts")
    if min_d < 1:
        raise ProtocolViolationError("invalid_discordance_counts")
    if min_j < 1:
        raise ProtocolViolationError("invalid_discordance_counts")
    if max_incomplete < 0:
        raise ProtocolViolationError("invalid_discordance_counts")
    if wrong_values > control_passes:
        raise ProtocolViolationError("invalid_discordance_counts")
    if n_incomplete > max_incomplete:
        return "insufficient"
    if control_passes < min_d:
        return "insufficient"
    if wrong_values >= min_j:
        return "discordant_asymmetric"
    if wrong_values == 0:
        return "no_discordance_observed" if n_incomplete == 0 else "insufficient"
    return "below_threshold" if wrong_values + n_incomplete < min_j else "insufficient"


def selection_over(
    records_by_candidate: dict[str, list[dict[str, Any]]],
    key: str,
    fixtures: frozenset[str],
) -> dict[str, Any] | None:
    """The conservative selection for one arm restricted to ``fixtures``.

    None when any candidate's completed set on that restriction
    is empty or the restricted completed sets differ across
    candidates; otherwise the unique all-pass candidate wins,
    ties read ``ambiguous``, and no passer reads
    ``no_candidate``.
    """
    if not records_by_candidate:
        # Zero candidates is zero evidence, not a no_candidate
        # decision (BH18-6).
        return None
    completed_sets: list[frozenset[str]] = []
    all_pass: dict[str, bool] = {}
    for name, records in records_by_candidate.items():
        completed = frozenset(
            str(record["fixture"])
            for record in records
            if record["fixture"] in fixtures and cell_get(record, key) is not None
        )
        completed_sets.append(completed)
        if not completed:
            return None
        all_pass[name] = all(
            cell_verdict(cell_get(record, key))
            for record in records
            if record["fixture"] in completed
        )
    if len(set(completed_sets)) > 1:
        return None
    passers = [name for name, ok in all_pass.items() if ok]
    if len(passers) == 1:
        return {"decision": "selected", "winner": passers[0]}
    if len(passers) > 1:
        return {"decision": "ambiguous", "winner": None}
    return {"decision": "no_candidate", "winner": None}


def format_number(value: Any, spec: str, *, via_float: bool = False, scale: float = 1.0) -> str:
    """Format a recorded number, or ``"n/a"`` when it is not one.

    Only exact ``int``/``float`` values format (``bool`` reads
    ``"n/a"``); an overflowing magnitude reads ``"n/a"``.
    ``via_float`` coerces through ``float`` first (the reporting
    sites that historically formatted ``float(value)``); the
    direct form formats the value itself, which differs for
    integers beyond float precision. ``scale`` multiplies the
    coerced float before formatting (percent sites).
    """
    if type(value) in (int, float):
        try:
            if via_float:
                return f"{float(value) * scale:{spec}}"
            return f"{value:{spec}}"
        except OverflowError:
            return "n/a"
    return "n/a"


def format_count(value: Any) -> str:
    """An exact int as decimal text, else ``"n/a"``."""
    return str(value) if type(value) is int else "n/a"


def format_name(value: Any) -> str:
    """A recorded name, or ``"(none)"`` when absent."""
    return "(none)" if value is None else str(value)


def format_exact(value: Any) -> str:
    """An exact int/float as text, else ``"n/a"``."""
    return str(value) if type(value) in (int, float) else "n/a"


def as_float(value: Any) -> float | None:
    """An exact int/float as a float, else None (overflow too)."""
    if type(value) in (int, float):
        try:
            return float(value)
        except OverflowError:
            return None
    return None


def is_cancelled(cancel: Any) -> bool:
    """Whether a stage cancel event is present and set.

    Exactly ``True`` counts: a truthy non-bool ``is_set()`` result
    is a malformed event, not a cancellation (BH18-13).
    """
    return cancel is not None and cancel.is_set() is True


def run_arm_cell(
    evaluate: Any,
    answer_digest: Any,
    backend: Any,
    fmt: Any,
    fixture: Any,
    ids: Any,
    *,
    boundary_ids: Any,
    max_new_tokens: int,
    max_context: int,
    seed: int,
    cancel: Any,
    cancelled_exc: type[BaseException],
    carry_answer_text: bool = False,
    build_cell: Any = None,
    input_count: int | None = None,
) -> tuple[str | None, dict[str, Any] | None]:
    """One arm generation: (detail, cell), exactly one set.

    The shared arm-cell protocol: an over-context arm reads
    ``arm_context_exceeded`` without generating; the cancel
    event is checked before and after ``evaluate`` (a cancel
    observed during a generation is never mislabelled an
    evaluation failure) and raises ``cancelled_exc``; an
    eligible report's first observation becomes the cell
    (``build_cell`` when the instrument's cell carries extra
    fields, else the standard verdict cell, with the answer
    text carried only for decomposition instruments);
    anything else reads ``arm_evaluation_failed``.
    ``input_count`` overrides ``len(ids)`` for stages whose
    context check uses a pre-measured token count. Negative
    counts are a protocol violation, never a smaller budget
    (BH18-13). The context refusal precedes the cancel check:
    neither path generates, and the recorded detail names the
    structural refusal first. A ``build_cell`` that does not
    return a dict reads as ``arm_evaluation_failed`` — the
    exactly-one-set contract is never violated by (None, None).
    """
    count = len(ids) if input_count is None else input_count
    if count < 0 or max_new_tokens < 0 or max_context < 0:
        raise ProtocolViolationError("invalid_arm_cell_counts")
    if count + max_new_tokens > max_context:
        return "arm_context_exceeded", None
    if is_cancelled(cancel):
        raise cancelled_exc
    report = evaluate(
        backend,
        fmt,
        (fixture,),
        boundary=boundary_ids,
        max_new_tokens=max_new_tokens,
        seed=seed,
        cancel=cancel,
    )
    if is_cancelled(cancel):
        raise cancelled_exc
    if report.aggregate_eligible and report.observations:
        obs = report.observations[0]
        if build_cell is not None:
            built = build_cell(obs)
            if type(built) is not dict:
                return "arm_evaluation_failed", None
            return None, built
        cell: dict[str, Any] = {
            "verdict": bool(obs.exact_match and obs.boundary_found),
            "boundary_found": bool(obs.boundary_found),
            "boundary_text_match": obs.boundary_text_match,
            "input_tokens": len(obs.input_ids),
            "answer_digest": answer_digest(obs.answer),
        }
        if carry_answer_text:
            cell["answer_text"] = obs.answer
        return None, cell
    return "arm_evaluation_failed", None
