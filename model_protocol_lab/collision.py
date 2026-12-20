"""Answer-collision audit (research wave-6 idea 4).

The question: when a correct answer legitimately contains marker-like
text, does the lab's own token-ID boundary detector truncate it -- and
manufacture an exact-match failure out of a correct answer?

Architectural grounding (read before extending this module): the lab's
response boundary is a post-hoc token-ID detector. ``core.first_boundary``
finds the FIRST occurrence of the configured boundary id tuple in the
emitted token ids, and ``core.evaluate`` keeps only
``output_ids[:cut]`` as the answer. The boundary configuration is
operator-supplied (``--boundary-ids`` / ``--boundary-map``) and shared
across candidates by default; NOTHING in the tree derives a boundary
from a candidate's template rendering. So this audit's unit is the
boundary CONFIGURATION, not the template: each candidate's cell is
computed under its resolved boundary, and candidates sharing a boundary
produce identical cells by construction.

What is measured (and what is not):
  * Synthetic fixtures whose expected answers embed marker-like text are
    emitted VERBATIM by scripted backends (per-fixture generation cap,
    so the backend contract's ``len(ids) == cap`` rule holds) through
    ``core.evaluate``. What the detector does to a verbatim-correct
    answer is then classified by a total order over emission shape:
    ``collision`` (the cut fires and tokens follow the marker -- real
    content was discarded), ``ends_at_marker`` (the cut fires and
    nothing follows -- the scripted emission simply ended there; its
    own cell, never conflated with a collision), ``intact`` (no cut).
    The phrase "model stopped early" is deliberately absent: with
    scripted emission there is no model, only fixture bookkeeping.
  * Two emission arms per fixture. The RESERVED arm is the backend's
    natural encoding of the expected answer (the measurement: under a
    specials-parsing tokenizer the marker text becomes the boundary's
    reserved ids). The SUBWORD arm rebuilds the same expected text with
    every marker occurrence replaced by a subword re-encoding
    (via :func:`deliforge.find_encoding_pair`; decode-identical,
    reserved id absent) -- a control arm: a collision there means the
    boundary matches non-reserved encodings, a different detector
    property. Where no encoding pair exists the arm records
    ``no_encoding_pair``, never a silent skip.
  * "Answer collision" has no established meaning elsewhere; the
    one-sentence definition above is the whole definition.
  * Informational only: the probe never touches candidate selection.

Scope (honest framing, repeated in CLI help and the report copy): the
configured boundaries only, this tokenizer's encode/decode, the frozen
fixture set. Scripted verbatim emission measures the DETECTOR, not any
model's behaviour; nothing here says how often real answers contain
marker text, or what a real model would do. A fixture-authoring scanner
will flag this module's own fixtures (they contain hostile marker
strings by design); that is a documented exemption, not a finding.

Pre-registered falsifiable claims (see docs/RESEARCH_LOG.md cycle 170):
  F1: for a single-id reserved boundary (e.g. ChatML ``<|im_end|>``
      under a specials-parsing tokenizer), the reserved arm produces at
      least one interior collision. Falsified if every reserved-arm
      fixture is intact or ends_at_marker across configurations -- the
      audit then stands as a passing regression guard.
  F2: the subword arm never collides when the boundary equals the
      marker's reserved encoding. Falsified by any such collision.
  F3: the clean fixture never collides in either arm. Falsified by any
      clean-fixture boundary firing (a detector false positive on
      marker-free text).

Everything here is pure: fixture construction, emission building,
classification, cell aggregation, and profile aggregation need no
model. The stage (experiments.answer_collision_stage) supplies the
scripted backends.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from typing import Any

from .control_tokens import HOSTILE_MARKER_STRINGS
from .core import InvalidInputError
from .experiments_core import _share_in_unit

PROTOCOL_VERSION = "answer-collision/1"

#: Frozen answer templates; ``{marker}`` is the config's own marker text,
#: ``{hostile}`` one HOSTILE_MARKER_STRINGS entry. Positions are pinned:
#: start / interior / end / repeat describe where the marker sits in the
#: expected answer, which is what the total-order classifier needs.
_OWN_TEMPLATES: tuple[tuple[str, str], ...] = (
    ("start", "{marker} ends the turn in this format."),
    ("interior", "The turn ends with {marker} mid-sentence."),
    ("end", "The turn ends with {marker}"),
    ("repeat", "{marker} appears, then {marker} appears again."),
)
_HOSTILE_TEMPLATE = "Another format ends turns with {hostile} here."
_CLEAN_TEXT = "The turn ends with no marker at all."

#: Classification vocabulary. "collision": cut fired and tokens follow
#: the marker (content discarded). "ends_at_marker": cut fired, nothing
#: follows (scripted end-of-answer). "intact": no cut. "anomalous": the
#: observation is internally inconsistent (e.g. no cut but the answer
#: mismatches a verbatim emission) -- counted, excluded from rates.
CLASSES: tuple[str, ...] = ("collision", "ends_at_marker", "intact", "anomalous")

ARMS: tuple[str, str] = ("reserved", "subword")


def n_fixtures_per_config() -> int:
    """Count the frozen fixtures for one boundary configuration.

    Returns
    -------
    int
        Number of owned-template cases, marker-string cases, and one reserved-
        emission case.
    """
    return len(_OWN_TEMPLATES) + len(HOSTILE_MARKER_STRINGS) + 1


def _fixture_specs(marker_text: str) -> list[dict[str, Any]]:
    """Raw fixture specs for one boundary configuration's marker text."""
    specs: list[dict[str, Any]] = []
    for position, template in _OWN_TEMPLATES:
        specs.append(
            {
                "id": f"own/{position}",
                "marker": marker_text,
                "position": position,
                "expected": template.format(marker=marker_text),
            }
        )
    for index, hostile in enumerate(HOSTILE_MARKER_STRINGS):
        specs.append(
            {
                "id": f"hostile/{index:02d}",
                "marker": hostile,
                "position": "hostile",
                "expected": _HOSTILE_TEMPLATE.format(hostile=hostile),
            }
        )
    specs.append(
        {
            "id": "clean",
            "marker": None,
            "position": "clean",
            "expected": _CLEAN_TEXT,
        }
    )
    return specs


def validate_answer_fixtures(
    specs: Sequence[dict[str, Any]], marker_text: str
) -> tuple[dict[str, Any], ...]:
    """Validate fixture specs for one boundary configuration.

    Raises ``ValueError`` on any malformed spec: non-dict, missing/blank
    fields, duplicate ids, an expected answer that does not place its
    marker at the pinned position, or a clean fixture that contains the
    config's marker text or any hostile string. Fail-closed: the stage
    degrades the candidate's cell to None rather than scoring a broken
    fixture set.

    Parameters
    ----------
    specs
        Fixture specifications to validate.
    marker_text
        Decoded boundary marker expected in each declared answer.

    Returns
    -------
    tuple[dict[str, Any], ...]
        Validated fixture rows in input order.
    """
    if type(marker_text) is not str or not marker_text:
        raise InvalidInputError("marker_text must be a nonblank string")
    if not isinstance(specs, (list, tuple)) or not specs:
        raise InvalidInputError("specs must be a nonempty sequence")
    seen: set[str] = set()
    for spec in specs:
        if type(spec) is not dict:
            raise InvalidInputError("each spec must be a dict")
        spec_id = spec.get("id")
        position = spec.get("position")
        marker = spec.get("marker")
        expected = spec.get("expected")
        if type(spec_id) is not str or not spec_id.strip():
            raise InvalidInputError("spec id must be a nonblank string")
        if spec_id in seen:
            raise InvalidInputError(f"duplicate spec id {spec_id!r}")
        seen.add(spec_id)
        if type(expected) is not str or not expected.strip():
            raise InvalidInputError(f"spec {spec_id!r}: expected must be a nonblank string")
        if position == "clean":
            if marker is not None:
                raise InvalidInputError(f"spec {spec_id!r}: clean fixture must have no marker")
            if marker_text in expected:
                raise InvalidInputError(f"spec {spec_id!r}: clean fixture contains the marker text")
            for hostile in HOSTILE_MARKER_STRINGS:
                if hostile in expected:
                    raise InvalidInputError(
                        f"spec {spec_id!r}: clean fixture contains hostile string"
                    )
        else:
            if type(marker) is not str or not marker:
                raise InvalidInputError(f"spec {spec_id!r}: marker must be a nonblank string")
            count = expected.count(marker)
            if position == "start":
                if not expected.startswith(marker) or count != 1:
                    raise InvalidInputError(
                        f"spec {spec_id!r}: marker must start the answer exactly once"
                    )
            elif position == "interior":
                if count != 1 or expected.startswith(marker) or expected.endswith(marker):
                    raise InvalidInputError(
                        f"spec {spec_id!r}: marker must sit strictly inside the answer"
                    )
            elif position == "end":
                if not expected.endswith(marker) or count != 1:
                    raise InvalidInputError(
                        f"spec {spec_id!r}: marker must end the answer exactly once"
                    )
            elif position == "repeat":
                if count != 2:
                    raise InvalidInputError(f"spec {spec_id!r}: marker must appear exactly twice")
            elif position == "hostile":
                if count < 1:
                    raise InvalidInputError(
                        f"spec {spec_id!r}: hostile marker must appear in the answer"
                    )
            else:
                raise InvalidInputError(f"spec {spec_id!r}: unknown position {position!r}")
    return tuple(dict(spec) for spec in specs)


def build_answer_fixtures(marker_text: str) -> tuple[dict[str, Any], ...]:
    """Build and validate the frozen fixture set for one marker text.

    Parameters
    ----------
    marker_text
        Decoded boundary marker inserted into the fixed answer fixtures.

    Returns
    -------
    tuple[dict[str, Any], ...]
        The frozen validated fixture set for that marker.
    """
    return validate_answer_fixtures(_fixture_specs(marker_text), marker_text)


def classify_observation(boundary_found: bool, suffix_nonempty: bool) -> str:
    """Total-order classifier over the detector's emission shape.

    ``collision``: the cut fired and tokens follow the marker -- the
    detector discarded content. ``ends_at_marker``: the cut fired and
    nothing follows -- the scripted emission ended at the marker, its
    own cell. ``intact``: the detector did not fire. The order is total:
    every completed observation lands in exactly one cell.

    Parameters
    ----------
    boundary_found
        Whether the detector found a boundary marker.
    suffix_nonempty
        Whether the emitted sequence has a suffix after the first marker.

    Returns
    -------
    str
        The recorded category for the detector and suffix outcome.
    """
    if not boundary_found:
        return "intact"
    if suffix_nonempty:
        return "collision"
    return "ends_at_marker"


def reserved_emission(
    encode: Callable[[str], Sequence[int]],
    decode: Callable[[tuple[int, ...]], str],
    expected: str,
) -> tuple[int, ...] | None:
    """Obtain a round-trip-verified natural answer emission.

    Parameters
    ----------
    encode
        Backend encoder for the expected text.
    decode
        Backend decoder for the resulting ID tuple.
    expected
        Expected answer text to verify.

    Returns
    -------
    tuple[int, ...] | None
        Nonempty nonnegative integer token IDs whose decode exactly equals the
        expected text. Encoding/decoding exceptions, invalid IDs or any round-
        trip mismatch yield None, withholding detector evidence.
    Never raises: returns None (fail-closed) on any
    encode/decode failure.
    """
    try:
        ids = tuple(int(i) for i in encode(expected))
    except Exception:  # noqa: BLE001 -- fail-closed: no emission, no evidence
        return None
    if any(type(i) is not int or i < 0 for i in ids) or not ids:
        return None
    try:
        if decode(ids) != expected:
            return None
    except Exception:  # noqa: BLE001 -- fail-closed: undecodable is unevaluable
        return None
    return ids


def subword_emission(
    encode: Callable[[str], Sequence[int]],
    decode: Callable[[tuple[int, ...]], str],
    expected: str,
    marker: str,
    boundary: tuple[int, ...],
) -> tuple[int, ...] | None:
    """The subword arm's emission: every marker occurrence re-encoded.

    Splits the expected text on the marker and encodes the chunks
    separately (text-level construction, the deliforge pattern), joining
    them with the marker's subword re-encoding so the emission decodes
    to exactly the expected text while containing none of the marker's
    reserved ids. Returns None when no encoding pair exists
    (``no_encoding_pair``), on decode mismatch, or when the reserved id
    would still appear in a single-id-boundary emission (a construction
    failure, never scored as a collision). Never raises.

    Parameters
    ----------
    encode
        Tokenizer callback supplying token IDs for a text span.
    decode
        Tokenizer callback supplying text for a tuple of IDs.
    expected
        Expected answer text containing the boundary marker.
    marker
        Marker text inserted into the answer.
    boundary
        Native boundary token sequence to exclude from the reconstructed occurrences.

    Returns
    -------
    tuple[int, ...] | None
        A same-text alternate emission when that condition can be certified, or ``None``.
    """
    from .deliforge import find_encoding_pair

    if type(marker) is not str or not marker:
        return None
    try:
        pair = find_encoding_pair(encode, decode, marker)
    except Exception:  # noqa: BLE001 -- fail-closed: no pair, no arm
        return None
    if pair is None:
        return None
    subword = pair["subword"]
    reserved = pair["reserved"]
    parts = expected.split(marker)
    try:
        chunks: list[int] = []
        for index, part in enumerate(parts):
            if part:
                chunks.extend(int(i) for i in encode(part))
            if index < len(parts) - 1:
                chunks.extend(subword)
        ids = tuple(chunks)
    except Exception:  # noqa: BLE001 -- fail-closed: chunk encoding failed
        return None
    if not ids or any(type(i) is not int or i < 0 for i in ids):
        return None
    if len(boundary) == 1 and boundary == reserved and reserved[0] in ids:
        # The control arm must not contain the reserved id it controls
        # for; a construction failure is not a measurement.
        return None
    try:
        if decode(ids) != expected:
            return None
    except Exception:  # noqa: BLE001 -- fail-closed: undecodable is unevaluable
        return None
    return ids


def score_observation(
    *,
    status_ok: bool,
    boundary_found: bool,
    cut: int | None,
    suffix_nonempty: bool,
    exact_match: bool,
    verbatim: bool,
    occurrences: int,
) -> dict[str, Any] | None:
    """Score one scripted observation into a class record.

    Returns None when the observation is unevaluable (the generation
    did not complete): the fixture still counts in the denominator
    bookkeeping, but in no rate. ``anomalous`` covers internally
    inconsistent outcomes (a verbatim emission that does not round-trip,
    or a completed run whose answer mismatches with no cut) -- counted
    and excluded from rates, never silently dropped.

    Parameters
    ----------
    status_ok
        Whether the measured generation completed.
    boundary_found
        Whether the detector found the boundary.
    cut
        Cut position recorded by the detector, when available.
    suffix_nonempty
        Whether emitted tokens follow the first cut.
    exact_match
        Whether the answer scored exactly under the native rule.
    verbatim
        Whether the recorded emission decoded to the full expected text.
    occurrences
        Number of marker occurrences recorded for the fixture.

    Returns
    -------
    dict[str, Any] | None
        The collision observation and supporting counts, or ``None`` for an unevaluable
        generation.
    """
    if not status_ok:
        return None
    if not verbatim:
        return {
            "class": "anomalous",
            "cut": cut,
            "exact_match": exact_match,
            "verbatim": False,
            "occurrences": occurrences,
        }
    cls = classify_observation(boundary_found, suffix_nonempty)
    if cls == "intact" and not exact_match:
        cls = "anomalous"
    return {
        "class": cls,
        "cut": cut,
        "exact_match": exact_match,
        "verbatim": True,
        "occurrences": occurrences,
    }


def _answer_collision_arm_valid(arm: Any, *, control: bool) -> bool:
    """Structural + invariant check for one arm of an answer-collision cell."""
    if type(arm) is not dict:
        return False
    int_keys = (
        "n_evaluable",
        "n_scored",
        "n_collision",
        "n_ends_at_marker",
        "n_intact",
        "n_anomalous",
        "n_failed",
        "n_roundtrip_excluded",
        "n_no_pair",
        "n_not_applicable",
    )
    for key in int_keys:
        value = arm.get(key)
        if type(value) is not int or value < 0:
            return False
    if not control and (arm["n_no_pair"] != 0 or arm["n_not_applicable"] != 0):
        # The reserved arm always has an emission attempt per fixture.
        return False
    if arm["n_evaluable"] != (
        arm["n_collision"] + arm["n_ends_at_marker"] + arm["n_intact"] + arm["n_anomalous"]
    ):
        return False
    if arm["n_scored"] != arm["n_evaluable"] - arm["n_anomalous"]:
        return False
    rate_pairs = (("collision_rate", "n_collision"), ("ends_rate", "n_ends_at_marker"))
    for key, count_key in rate_pairs:
        rate = arm.get(key)
        if arm["n_scored"] == 0:
            if rate is not None:
                return False
            continue
        if rate is None or not _share_in_unit(rate):
            return False
        if abs(float(rate) - arm[count_key] / arm["n_scored"]) > 1e-9:
            return False
    return True


def _answer_collision_cell_valid(entry: Any) -> bool:
    """Structural check for one candidate cell of an answer-collision stage."""
    if entry is None:
        return True
    if type(entry) is not dict:
        return False
    n = entry.get("n")
    if type(n) is not int or n < 0:
        return False
    boundary_ids = entry.get("boundary_ids")
    if type(boundary_ids) is not int or boundary_ids < 1:
        return False
    reserved = entry.get("reserved")
    subword = entry.get("subword")
    if not _answer_collision_arm_valid(reserved, control=False):
        return False
    if not _answer_collision_arm_valid(subword, control=True):
        return False
    if type(reserved) is not dict or type(subword) is not dict:
        return False
    if reserved["n_failed"] + reserved["n_roundtrip_excluded"] + reserved["n_evaluable"] != n:
        return False
    if (
        subword["n_failed"]
        + subword["n_roundtrip_excluded"]
        + subword["n_no_pair"]
        + subword["n_not_applicable"]
        + subword["n_evaluable"]
        != n
    ):
        return False
    for key in ("any_collision", "uniform_intact", "evaluable"):
        if type(entry.get(key)) is not bool:
            return False
    if entry["any_collision"] != (reserved["n_collision"] + subword["n_collision"] > 0):
        return False
    total_scored = reserved["n_scored"] + subword["n_scored"]
    expected_uniform = (
        total_scored > 0
        and reserved["n_collision"] == 0
        and reserved["n_ends_at_marker"] == 0
        and subword["n_collision"] == 0
        and subword["n_ends_at_marker"] == 0
    )
    if entry["uniform_intact"] != expected_uniform:
        return False
    evaluable = entry.get("evaluable")
    if type(evaluable) is not bool:
        return False
    n_evaluable = reserved.get("n_evaluable")
    if type(n_evaluable) is not int:
        return False
    return evaluable == (n_evaluable >= 1)


def collision_cell(
    per_fixture: Sequence[dict[str, Any]],
    *,
    n_fixtures: int,
    boundary_len: int,
) -> dict[str, Any]:
    """Aggregate one boundary configuration's scored observations.

    ``per_fixture`` entries: ``{"id", "reserved": scored|None,
    "subword": scored|None, "arm_state": {"reserved": ..., "subword":
    ...}}`` where each ``arm_state`` is one of "scored" (a scored
    record), "failed" (generation did not complete), "roundtrip"
    (encode/decode did not round-trip the expected answer -- the R7
    exclusion axis), "no_pair" (no subword encoding pair exists), or
    "not_applicable" (the clean fixture has no subword arm). Rates are
    over scored, non-anomalous observations only; every other outcome
    is counted in its own bucket, never silent.

    Parameters
    ----------
    per_fixture
        Fixture observations and arm states for one boundary.
    n_fixtures
        Number of fixtures in the fixed boundary panel.
    boundary_len
        Number of token IDs in the boundary.

    Returns
    -------
    dict[str, Any]
        Paired and per-arm collision counts, rates, and availability.
    """
    if type(n_fixtures) is not int or n_fixtures < 1:
        raise InvalidInputError("n_fixtures must be a positive integer")
    if type(boundary_len) is not int or boundary_len < 1:
        raise InvalidInputError("boundary_len must be a positive integer")
    arms: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        scored = [
            f[arm]
            for f in per_fixture
            if f.get("arm_state", {}).get(arm) == "scored" and type(f.get(arm)) is dict
        ]
        counts = {cls: sum(1 for s in scored if s.get("class") == cls) for cls in CLASSES}
        n_anomalous = counts["anomalous"]
        n_scored = len(scored) - n_anomalous
        n_failed = sum(1 for f in per_fixture if f.get("arm_state", {}).get(arm) == "failed")
        n_roundtrip = sum(1 for f in per_fixture if f.get("arm_state", {}).get(arm) == "roundtrip")
        n_no_pair = sum(1 for f in per_fixture if f.get("arm_state", {}).get(arm) == "no_pair")
        n_na = sum(1 for f in per_fixture if f.get("arm_state", {}).get(arm) == "not_applicable")
        arms[arm] = {
            "n_evaluable": len(scored),
            "n_scored": n_scored,
            "n_collision": counts["collision"],
            "n_ends_at_marker": counts["ends_at_marker"],
            "n_intact": counts["intact"],
            "n_anomalous": n_anomalous,
            "n_failed": n_failed,
            "n_roundtrip_excluded": n_roundtrip,
            "n_no_pair": n_no_pair,
            "n_not_applicable": n_na,
            "collision_rate": (counts["collision"] / n_scored) if n_scored else None,
            "ends_rate": (counts["ends_at_marker"] / n_scored) if n_scored else None,
        }
    reserved = arms["reserved"]
    subword = arms["subword"]
    total_scored = reserved["n_scored"] + subword["n_scored"]
    any_collision = reserved["n_collision"] > 0 or subword["n_collision"] > 0
    uniform_intact = (
        total_scored > 0
        and reserved["n_collision"] == 0
        and reserved["n_ends_at_marker"] == 0
        and subword["n_collision"] == 0
        and subword["n_ends_at_marker"] == 0
    )
    return {
        "n": n_fixtures,
        "boundary_ids": boundary_len,
        "reserved": reserved,
        "subword": subword,
        "any_collision": any_collision,
        "uniform_intact": uniform_intact,
        "evaluable": reserved["n_evaluable"] >= 1,
    }


def protocol_fingerprint() -> str:
    """Hash the frozen boundary-collision protocol.

    Returns
    -------
    str
        SHA-256 hexadecimal digest of canonical JSON binding templates,
        positions, marker set, classification rule and arms.
    """
    payload = {
        "version": PROTOCOL_VERSION,
        "own_templates": [list(t) for t in _OWN_TEMPLATES],
        "hostile_template": _HOSTILE_TEMPLATE,
        "clean_text": _CLEAN_TEXT,
        "hostile_strings": list(HOSTILE_MARKER_STRINGS),
        "classes": list(CLASSES),
        "arms": list(ARMS),
        "rule": (
            "collision=cut and suffix nonempty; ends_at_marker=cut and suffix empty; intact=no cut"
        ),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def protocol_dict() -> dict[str, Any]:
    """Describe the frozen collision protocol for a stage payload.

    Returns
    -------
    dict[str, Any]
        Version, fingerprint, fixture count, ordered arms and classes.
    """
    return {
        "version": PROTOCOL_VERSION,
        "fingerprint": protocol_fingerprint(),
        "n_fixtures": n_fixtures_per_config(),
        "arms": list(ARMS),
        "classes": list(CLASSES),
    }


def answer_collision_profile(
    candidates: tuple[str, ...],
    per_candidate: dict[str, Any],
    protocol: dict[str, Any],
) -> dict[str, Any]:
    """Aggregate boundary-configuration cells into the run-level profile.

    Available only when at least one candidate's cell is measurable (a
    reserved-arm scored observation exists); otherwise the audit is
    uninformative and reports ``{"available": False, "detail":
    "answer_collision_unavailable"}``. ``uniform_intact`` is the
    publishable negative: every measurable configuration's detector left
    every marker-bearing correct answer untouched -- the regression-guard
    pass. ``colliding_candidates`` names the configurations whose
    detector provably truncated a verbatim-correct answer.

    Parameters
    ----------
    candidates
        Candidate names in report order.
    per_candidate
        Boundary cell results by candidate name.
    protocol
        Frozen descriptor that identifies the measurement.

    Returns
    -------
    dict[str, Any]
        Run-level collision evidence or the fixed unavailability reason.
    """
    cells: dict[str, dict[str, Any]] = {}
    for name in candidates:
        entry = per_candidate.get(name)
        if type(entry) is dict:
            cells[name] = entry
    measurable = {
        name: cell
        for name, cell in cells.items()
        if type(cell.get("reserved")) is dict
        and type(cell["reserved"].get("n_scored")) is int
        and cell["reserved"]["n_scored"] >= 1
    }
    base: dict[str, Any] = {
        "n_candidates": len(candidates),
        "n_cells": len(cells),
        "n_measurable": len(measurable),
        "protocol": protocol,
        "per_candidate": {name: per_candidate.get(name) for name in candidates},
    }
    if not measurable:
        return {
            "available": False,
            "detail": "answer_collision_unavailable",
            **base,
            "any_collision": False,
            "uniform_intact": False,
            "colliding_candidates": [],
            "max_collision_rate": None,
            "worst_candidate": None,
        }
    rates = {
        name: cell["reserved"]["collision_rate"]
        for name, cell in measurable.items()
        if type(cell["reserved"].get("collision_rate")) in (int, float)
    }
    worst = max(rates, key=lambda name: (rates[name], name)) if rates else None
    colliding = sorted(
        name for name, cell in measurable.items() if cell.get("any_collision") is True
    )
    return {
        "available": True,
        **base,
        "any_collision": any(cell.get("any_collision") is True for cell in measurable.values()),
        "uniform_intact": all(cell.get("uniform_intact") is True for cell in measurable.values()),
        "colliding_candidates": colliding,
        "max_collision_rate": max(rates.values()) if rates else None,
        "worst_candidate": worst,
    }
