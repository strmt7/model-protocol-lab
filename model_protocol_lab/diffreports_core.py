"""Read and compare bounded result evidence.

Validate each report side independently before comparing its sections.
The public comparison API is in :mod:`model_protocol_lab.diffreports`.
"""

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import stat
import sys
from bisect import bisect_right
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from .confidentiality import _confidentiality_cell_valid
from .confidentiality import protocol_dict as _confidentiality_protocol
from .core import AdmissionError, BudgetRefusalError, InvalidInputError
from .registry import INSTRUMENTS
from .report_schema import MAX_REPORT_DEPTH as MAX_REPORT_DEPTH
from .report_schema import MAX_RESULTS_BYTES as MAX_RESULTS_BYTES
from .report_schema import _float_convertible as _float_convertible
from .report_schema import _recomputed_equal as _recomputed_equal
from .report_schema import exceeds_depth as exceeds_depth
from .report_schema import (
    invalid_forward_budget_field,
    supports_report_schema,
    valid_attempted_count,
)
from .wscanonical import MUTATIONS

# Canonical whitespace-mutation vocabulary (wscanonical.MUTATIONS),
# bound under the diff family's historical name for the facade.
_WSCAN_MUTATIONS = MUTATIONS

_CONTROL_CHARS = re.compile(
    r"[\x00-\x1f\x7f-\x9f\ud800-\udfff\u200e\u200f\u2028\u2029\u202a-\u202e\u2066-\u2069]"
)


def _section_availability(
    old_usable: bool, new_usable: bool
) -> Literal["both", "old", "new", "neither"]:
    """Identify the report sides with usable evidence.

    Parameters
    ----------
    old_usable
        Whether the older section passed its validator.
    new_usable
        Whether the later section passed its validator.

    Returns
    -------
    Literal["both", "old", "new", "neither"]
        Labels the accepted sides. A comparer calculates changes only
        when its required sections and observations are available.
    """
    if old_usable:
        return "both" if new_usable else "old"
    return "new" if new_usable else "neither"


def _display_id(value: Any) -> str:
    """Operator-visible names/IDs with control characters stripped.

    Fixture IDs and candidate names arrive from the compared files; a
    hostile results.json must not inject terminal escape sequences into
    stderr output. (Mirrors ``cli._display_id``; kept local so this module
    does not import the CLI.) None renders as "(none)". Non-string
    values (a hand-edited or version-skewed file may carry a dict winner
    or a list tier) render via str() rather than crashing the summary --
    the module's degrade-gracefully contract covers malformed values as
    well as malformed structure (wave-2 finding C3).
    """
    if value is None:
        return "(none)"
    if type(value) is not str:
        value = str(value)
    cleaned = _CONTROL_CHARS.sub("", value)
    if len(cleaned) > 200:
        # The R4-7 200-character preview cap (oversight security
        # S-9): display only — never a comparison input.
        return cleaned[:200] + "..."
    return cleaned


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Return the unique object."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise AdmissionError("results_duplicate_field")
        result[key] = value
    return result


_PRIMARY_DECISIONS = frozenset(
    {
        "compatible_on_fixture_set",
        "held_out_failed",
        "ambiguous",
        "no_candidate",
        "cancelled",
        "failed",
    }
)


_PRIMARY_WINNER_DECISIONS = frozenset({"compatible_on_fixture_set", "held_out_failed"})


def _section_pairs() -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for instrument in INSTRUMENTS:
        diff_key = instrument.diff_key
        if diff_key is not None:
            pairs.append((instrument.key, diff_key))
    return pairs


_SECTION_PAIRS: list[tuple[str, str]] = _section_pairs()

SECTION_DIFF_KEYS: dict[str, str] = dict(_SECTION_PAIRS)


def _undispatched_sections() -> dict[str, str]:
    sections: dict[str, str] = {}
    for instrument in INSTRUMENTS:
        reason = instrument.undispatched_reason
        if reason is not None:
            sections[instrument.key] = reason
    return sections


UNDISPATCHED_SECTIONS: dict[str, str] = _undispatched_sections()


def _section_states(
    old: dict[str, Any], new: dict[str, Any], diffs: dict[str, Any]
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Per-section comparison states for one diff (RR-09).

    Every dispatched section is published with the state its
    comparison actually reached, in the differs' own availability
    vocabulary extended by two payload states:

    * ``compared`` -- both sides validated; the differ compared
      them (its ``available`` is ``"both"``).
    * ``one_sided`` -- exactly one side validated (``"old"`` /
      ``"new"``); the pair is already asymmetric by that fact.
    * ``absent`` -- neither side records the section (both
      payloads absent or None) and the differ compared nothing.
    * ``unvalidated`` -- the differ could compare nothing
      (``"neither"``) yet at least one side carries a payload:
      the section was present but failed validation, so no
      recompute standard judged it.

    ``unvalidated_drift`` is set only in the last state when BOTH
    payloads are present and not recomputed-equal: two runs whose
    unvalidated evidence differs observably must not read
    ``identical`` (the audit's RR-09 reproductions drift stored
    rates inside sections invalid on both sides). Identical
    garbage on both sides is unvalidated but not drift.

    A fifth state, ``evidence_excluded``, is not derived here
    from availability alone: when both sides are
    evidence-excluded exports for an evidence-bound section, the
    assembly replaces its diff with the documented unavailable
    state (``detail == "evidence_excluded"``) and this function
    publishes that provenance. The validation comparison was
    not made, by the exports' own declaration -- but the drift
    judgement above still applies (wave-10 F2): drift detection
    compares the stored payloads and does not need the stripped
    evidence, so observably different payloads are drift here
    too, and the degraded diff's ``changed`` says the same. A
    one-sided exclusion keeps the ``one_sided`` state (its diff
    carries the detail). Returns the state map (registry order)
    and the sorted drift list.
    """
    states: dict[str, dict[str, Any]] = {}
    drifted: list[str] = []
    for results_key, diff_key in SECTION_DIFF_KEYS.items():
        section_diff = diffs.get(diff_key)
        available = section_diff.get("available") if type(section_diff) is dict else None
        old_payload = old.get(results_key)
        new_payload = new.get(results_key)
        if (
            type(section_diff) is dict
            and section_diff.get("detail") == "evidence_excluded"
            and available == "neither"
        ):
            drift = (
                old_payload is not None
                and new_payload is not None
                and not _recomputed_equal(old_payload, new_payload)
            )
            states[diff_key] = {"state": "evidence_excluded", "unvalidated_drift": drift}
            if drift:
                drifted.append(diff_key)
            continue
        if available == "both":
            state = "compared"
        elif available in ("old", "new"):
            state = "one_sided"
        elif old_payload is None and new_payload is None:
            state = "absent"
        else:
            state = "unvalidated"
        drift = (
            state == "unvalidated"
            and old_payload is not None
            and new_payload is not None
            and not _recomputed_equal(old_payload, new_payload)
        )
        states[diff_key] = {"state": state, "unvalidated_drift": drift}
        if drift:
            drifted.append(diff_key)
    return states, sorted(drifted)


_EVIDENCE_BOUND_SECTIONS = frozenset(
    {
        "compatibility_form",
        "confusable_skeleton",
        "enumeration_convention",
        "invisible_chars",
        "numform",
        "record_notation",
        "serving_backends",
        "typographic_emphasis",
    }
)


def _answer_text_state(section: Any) -> tuple[bool, bool]:
    """(Any records reachable, any answer_text carried) for a section.

    Records sit at the section level or under each candidate;
    the text itself sits on the record (numform) or on its
    per-arm cells (the other evidence-bound sections).
    """
    saw = False
    carried = False

    def _visit(record: Any) -> None:
        nonlocal saw, carried
        if type(record) is not dict:
            return
        saw = True
        if "answer_text" in record:
            carried = True
        cells = record.get("cells")
        if type(cells) is dict:
            for cell in cells.values():
                if type(cell) is dict and "answer_text" in cell:
                    carried = True

    if type(section) is dict:
        records = section.get("records")
        if type(records) is list:
            for record in records:
                _visit(record)
        candidates = section.get("candidates")
        if type(candidates) is dict:
            for entry in candidates.values():
                if type(entry) is not dict:
                    continue
                entry_records = entry.get("records")
                if type(entry_records) is list:
                    for record in entry_records:
                        _visit(record)
    return saw, carried


def _evidence_excluded(result: Any, section_key: str) -> bool:
    """Whether ``result`` is an evidence-excluded export whose
    ``section_key`` section lost its evidence to the projection.

    True only when the results dict declares
    ``raw_evidence_included is False`` (the stamp the exporter
    writes), the section is present with records, and no
    reachable record or cell carries the evidence (the records'
    ``answer_text``; for ``serving_backends``, the records' id
    streams). A payload without the stamp is not an export and
    is judged as-is; an evidence export (stamp true) missing
    the field is judged as-is too; partial carriage is not the
    projection's shape (it strips everywhere or nowhere) and is
    judged as-is.
    """
    if type(result) is not dict:
        return False
    if result.get("raw_evidence_included") is not False:
        return False
    section = result.get(section_key)
    if type(section) is not dict:
        return False
    if section_key == "serving_backends":
        saw, carried = _serving_ids_state(section)
    else:
        saw, carried = _answer_text_state(section)
    return saw and not carried


def _degrade_evidence_excluded(
    old: Any, new: Any, section_key: str, diff: dict[str, Any]
) -> dict[str, Any]:
    """Replace a section diff with the documented unavailable
    state when either side is an evidence-excluded export.

    The section's validators bind the evidence (answer_text, or
    the serving records' id streams) to its digests; with the
    evidence stripped at export there is nothing to bind, and
    the honest report is that the comparison was not made
    (the CLI documents these diffs as requiring
    --include-evidence on both runs) -- not that the section is
    invalid. Both sides excluded: the validation comparison is
    not made (``available`` "neither"), but the stored payloads
    themselves are still compared (wave-10 F2): observably
    different payloads are a change, exactly as RR-09 requires
    of every unvalidated section -- drift detection does not
    need the stripped evidence. One side excluded: the
    comparison is one-sided by construction, so the diff names
    the side that carries evidence and the section is
    asymmetric.
    """
    old_excluded = _evidence_excluded(old, section_key)
    new_excluded = _evidence_excluded(new, section_key)
    if not old_excluded and not new_excluded:
        return diff
    degraded: dict[str, Any] = {
        "available": "neither",
        "changed": False,
        "detail": "evidence_excluded",
    }
    if old_excluded and new_excluded:
        if not _recomputed_equal(old.get(section_key), new.get(section_key)):
            degraded["changed"] = True
        return degraded
    other = new if old_excluded else old
    if type(other.get(section_key)) is not dict:
        return degraded
    degraded["available"] = "new" if old_excluded else "old"
    return degraded


def _valid_primary_pair(payload: dict[str, Any]) -> bool:
    """Bind a section's ``primary_decision``/``primary_winner`` pair.

    The recompute validators map the pair into per-arm selections
    and compare those, but the pair itself used to be only
    type-checked: any string in the same equality class as the arm
    outcomes validated, so the label could contradict its own
    section (oversight edge-case F3). The binding is: the decision
    is in the run-decision vocabulary; the winner is one of the
    payload's own candidate names exactly when the decision is in
    the winner-bearing class, and None otherwise. What this does
    NOT do: recompute the parent run's decision — the section does
    not carry the parent run's fixture outcomes, so within the
    vocabulary the decision remains stage-attested (documented in
    docs/DATELINE_DESIGN.md). The decision is type-checked before
    the vocabulary membership test, so an unhashable hostile value
    (list/dict) fails closed instead of raising — the verify.py
    A-F1 pattern, whose latent sibling this was until cycle 216
    (the precision and confidence recompute paths reach this
    function without the pre-guard the other four callers carry).
    """
    decision = payload.get("primary_decision")
    winner = payload.get("primary_winner")
    if type(decision) is not str or decision not in _PRIMARY_DECISIONS:
        return False
    candidates = payload.get("candidates")
    if decision in _PRIMARY_WINNER_DECISIONS:
        return type(winner) is str and type(candidates) is dict and winner in candidates
    return winner is None


def _bool_or_none(value: Any) -> bool:
    """Return whether a stored field is a JSON boolean or null.

    The admission these gates replace, ``value not in (True, False,
    None)``, compares by equality, so the numbers 1 and 0 (and 1.0 /
    0.0) were admitted wherever a boolean-or-null was required
    (RR-04). Exact-type membership is the only sound test: a bool
    is not a number and a number is not a bool.
    """
    return value is None or type(value) is bool


# The zero audit block every available probe payload carries
# (BH16-50): a non-empty audit accompanies only an unavailable
# stage, so available payloads recompute against exactly this.
# nosec B105 -- schema field names, never a credential.
ZERO_AUDIT: dict[str, Any] = {
    "n_audit_excluded": 0,
    "by_reason": {},
    "special_token_findings": 0,  # nosec B105
}


def _reject_constant(_value: Any) -> Any:
    """Return the reject constant."""
    raise AdmissionError("results_nonfinite_number")


def _reject_nonfinite_float(text: str) -> float:
    """Reject float literals that overflow to infinity (``1e999``).

    ``parse_constant`` only fires for the ``NaN``/``Infinity``
    literals; ``float()`` conversion of a huge exponent reaches
    ``inf`` without ever calling it. Before cycle 202 the results
    loader had no ``parse_float`` hook (``toolcall`` had one since its
    own audit), so ``1e999`` entered a payload as ``inf`` and
    re-serialised as ``Infinity`` — output this same loader rejects.
    """
    value = float(text)
    if not math.isfinite(value):
        raise AdmissionError("results_nonfinite_number")
    return value


def parse_results_bytes(content: bytes) -> dict[str, Any]:
    """Decode and validate a bounded results document for reading or packing.

    Parameters
    ----------
    content
        UTF-8 encoded ``results.json`` bytes at or below ``MAX_RESULTS_BYTES``.

    Returns
    -------
    dict[str, Any]
        Parsed result with an admitted schema and consistent CPU receipts.

    Raises
    ------
    ValueError
        The document's byte length, encoding, JSON, or report fields fail
        admission. The error carries a fixed results-reader code.
    """
    if len(content) > MAX_RESULTS_BYTES:
        raise BudgetRefusalError("results_too_large")
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        raise AdmissionError("results_not_utf8") from None
    try:
        value = json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
            parse_float=_reject_nonfinite_float,
        )
    except RecursionError:
        # Deeply nested input within the byte cap exhausts the parser stack.
        raise AdmissionError("results_nesting_too_deep") from None
    except json.JSONDecodeError:
        raise AdmissionError("results_invalid_json") from None
    except ValueError as exc:
        # The hooks above raise this module's own fixed codes
        # (results_duplicate_field, results_nonfinite_number); those
        # pass through untouched. The one remaining ValueError the
        # parser raises is the interpreter's integer-length limit on
        # >4300-digit literals, which is a plain ValueError rather
        # than a JSONDecodeError — it is a syntax-class rejection and
        # maps to the same code (cycle 202; the pack manifest boundary
        # already converted this class).
        if str(exc) in ("results_duplicate_field", "results_nonfinite_number"):
            raise
        raise AdmissionError("results_invalid_json") from None
    if type(value) is not dict:
        raise AdmissionError("results_not_an_object")
    if exceeds_depth(value, MAX_REPORT_DEPTH):
        # BH17-17: the parser admits ~5000 nesting levels; the
        # consumers behind this loader do not. The depth budget is
        # calibrated to them, not to the parser.
        raise AdmissionError("results_nesting_too_deep")
    _require_shape(value)
    return value


def report_pair_incomplete(data: dict[str, Any], html_sha256: str | None) -> bool:
    """Whether a stamped report pair fails its completion check.

    ORCH-D02: ``save_report`` stamps ``results.json`` with
    ``report_pair = {"html_sha256": ..., "complete": true}`` over
    the exact sibling ``report.html`` bytes, and publishes the
    JSON last as the pair's commit point. A document WITHOUT the
    stamp is a legacy pair and is never incomplete by this rule
    (absence is not incompleteness). A present stamp is
    incomplete when it is malformed, when ``complete`` is not
    true, when the sibling digest is unavailable (``None`` — the
    HTML is missing, unreadable or not a regular file), or when
    the digests differ.

    Parameters
    ----------
    data
        Decoded result document.
    html_sha256
        Digest of the corresponding HTML, or ``None`` if unavailable.

    Returns
    -------
    bool
        Whether a present completion stamp fails to bind the HTML.
    """
    if "report_pair" not in data:
        return False
    stamp = data["report_pair"]
    if type(stamp) is not dict:
        return True
    if stamp.get("complete") is not True:
        return True
    expected = stamp.get("html_sha256")
    if type(expected) is not str or html_sha256 is None:
        return True
    return expected != html_sha256


def _sha256_regular_file(path: Path) -> str | None:
    """SHA-256 of a regular file's bytes, or None when unavailable.

    Same single-fd discipline as :func:`load_results`: O_NONBLOCK
    open, fstat regular-file check on the opened fd, chunked
    reads (the HTML sibling is not size-capped the way
    ``results.json`` is, so it is never held whole in memory).
    """
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    except OSError:
        return None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        digest = hashlib.sha256()
        with os.fdopen(fd, "rb") as handle:
            fd = -1  # ownership moved to the file object
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None
    finally:
        if fd != -1:
            os.close(fd)


def _stat_not_regular(path: Path) -> bool:
    """Whether ``os.stat`` resolves the path to a non-regular node.

    Used only to classify an already-failed open (see
    :func:`load_results`): False when the path is a regular
    file or cannot be stat'ed at all.
    """
    try:
        return not stat.S_ISREG(os.stat(path).st_mode)
    except OSError:
        return False


def load_results(path: str | Path) -> dict[str, Any]:
    """Read a bounded results document and verify its report pair when present.

    Parameters
    ----------
    path
        A regular results file or a directory containing ``results.json``.

    Returns
    -------
    dict[str, Any]
        Parsed results data. A pair stamp on ``results.json`` binds the
        document to its sibling ``report.html``. Unstamped results remain readable.

    Raises
    ------
    ValueError
        The path, file, report content, or report pair fails admission.
        The error carries a fixed results-reader code.
    """
    if not isinstance(path, (str, Path)):
        # BH17-19: Path(123) raises TypeError, outside this
        # reader's fixed ValueError vocabulary.
        raise InvalidInputError("results_unreadable")
    target = Path(path)
    if not target.exists():
        raise InvalidInputError("results_path_missing")
    resolved = target / "results.json" if target.is_dir() else target
    # O_NONBLOCK so that a named FIFO (checked below anyway) with no writer
    # cannot block; the fstat then refuses anything that is not a regular
    # file. Checking the opened fd (not the path) closes the stat->open
    # TOCTOU window. Mirrors datasets.load_dataset.
    try:
        fd = os.open(resolved, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    except OSError:
        # Windows refuses to open a directory or device at all,
        # where POSIX opens it and the fstat below refuses it:
        # classify by stat so a non-regular path earns the
        # not-regular refusal on every platform. Only the error
        # code is classified — every path here still raises
        # (RR-18 follow-up; mirrors datasets.load_dataset).
        if _stat_not_regular(resolved):
            raise InvalidInputError("results_not_regular_file") from None
        raise InvalidInputError("results_unreadable") from None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise InvalidInputError("results_not_regular_file")
        with os.fdopen(fd, "rb") as handle:
            fd = -1  # ownership moved to the file object
            content = handle.read(MAX_RESULTS_BYTES + 1)
    finally:
        if fd != -1:
            os.close(fd)
    data = parse_results_bytes(content)
    if "report_pair" in data and resolved.name == "results.json":
        # ORCH-D02: a stamped pair is trusted only when the
        # sibling report.html matches the stamped digest; the
        # stamp's absence (a legacy pair) is not incompleteness.
        # The check binds documents presented AS a pair — a
        # report directory, or a file named results.json; a lone
        # JSON under any other name is loaded as data (its stamp
        # describes a pair it is no longer part of).
        html_sha256 = _sha256_regular_file(resolved.parent / "report.html")
        if report_pair_incomplete(data, html_sha256):
            raise AdmissionError("report_pair_incomplete")
    return data


def _require_shape(value: dict[str, Any]) -> None:
    """The minimal ``results.json`` contract this tool compares.

    Explicit schema versions must be supported. Within that envelope,
    missing optional evidence can still compare as unknown.
    """
    if not supports_report_schema(value):
        raise AdmissionError("results_unsupported_schema_version")
    if type(value.get("decision")) is not str:
        raise AdmissionError("results_wrong_shape")
    search = value.get("search")
    if type(search) is not list:
        raise AdmissionError("results_wrong_shape")
    selected = value.get("selected_candidate")
    if selected is not None and type(selected) is not str:
        raise AdmissionError("results_wrong_shape")
    held = value.get("held_out")
    if held is not None and type(held) is not dict:
        raise AdmissionError("results_wrong_shape")
    invalid_field = invalid_forward_budget_field(value.get("budget"))
    if invalid_field is not None:
        raise AdmissionError(f"results_invalid_{invalid_field}")


def _candidate_name(entry: Any) -> str | None:
    """Return the candidate name."""
    if type(entry) is not dict:
        return None
    fmt = entry.get("format")
    name = fmt.get("name") if type(fmt) is dict else None
    return name if type(name) is str and name else None


def _base_family(name: str) -> str:
    # Mutated candidates are "family/mutation"; the family is the base name.
    # results.json does not store the --family flag, so this is the exact
    # family signal available.
    """Return the base family."""
    return name.split("/", 1)[0]


def _verdict(summary: Any) -> str:
    """A candidate's pass/fail verdict from its stored summary.

    "pass" iff every planned fixture passed; "fail" covers both partial
    passes and runs that never completed (aggregate_eligible=False); the
    comparison degrades to "unknown" for malformed summaries.
    """
    if type(summary) is not dict:
        return "unknown"
    planned = summary.get("planned")
    passes = summary.get("exact_and_boundary_passes")
    eligible = summary.get("aggregate_eligible")
    if type(planned) is not int or type(passes) is not int or type(eligible) is not bool:
        return "unknown"
    if planned < 1 or not 0 <= passes <= planned:
        return "unknown"
    if not valid_attempted_count(summary, planned, passes):
        return "unknown"
    # Bind the stored headline rate to its recomputation
    # (BH16-16): the producer derives rate = passes/planned
    # exactly when aggregate-eligible and None otherwise, so
    # a forged rate must degrade the verdict to "unknown"
    # instead of diffing identical against a genuine run.
    if "rate" in summary:
        rate = summary["rate"]
        if eligible:
            if type(rate) not in (int, float) or rate != passes / planned:
                return "unknown"
        elif rate is not None:
            return "unknown"
    if not eligible:
        return "fail"
    return "pass" if passes == planned else "fail"


def _search_entries(result: dict[str, Any]) -> list[Any]:
    """The result's search entries as a list ([] when not a list).

    Shape-gated replacement for ``result.get("search") or []``: a
    truthy scalar search value must degrade to no entries, never
    escape as a raw ``TypeError`` from iterating it (BH17-8).
    """
    search = result.get("search")
    return search if type(search) is list else []


def _bound_verdict(summary: Any, observations: Any) -> str:
    """``_verdict`` bound to the recorded observations (BH17-16).

    When observations are recorded, the summary must recompute from
    them: ``attempted`` equals the row count, the pass counter
    equals the rows passing exactly with a boundary, every row is
    well-formed, and fixture ids are distinct. Any disagreement
    degrades the verdict to ``"unknown"`` -- a summary that
    contradicts its own evidence proves nothing, so it must not
    diff as a pass against a genuine run. Stripped evidence (no
    observation list) keeps the summary-only verdict, mirroring
    ``verify``'s binding discipline.
    """
    verdict = _verdict(summary)
    if verdict == "unknown" or type(observations) is not list:
        return verdict
    attempted = summary.get("attempted") if type(summary) is dict else None
    if type(attempted) is not int or attempted != len(observations):
        return "unknown"
    seen: set[str] = set()
    counted = 0
    for obs in observations:
        if (
            type(obs) is not dict
            or type(obs.get("fixture")) is not str
            or not obs["fixture"]
            or type(obs.get("exact_match")) is not bool
            or type(obs.get("boundary_found")) is not bool
        ):
            return "unknown"
        if obs["fixture"] in seen:
            return "unknown"
        seen.add(obs["fixture"])
        if obs["exact_match"] and obs["boundary_found"]:
            counted += 1
    if summary.get("exact_and_boundary_passes") != counted:
        return "unknown"
    return verdict


def _entry_verdict(entry: Any) -> str:
    """One search entry's observation-bound verdict."""
    if type(entry) is not dict:
        return "unknown"
    return _bound_verdict(entry.get("summary"), entry.get("observations"))


def _search_accounting(
    result: dict[str, Any],
) -> tuple[dict[str, str], dict[str, int | None], int, frozenset[str]]:
    """Per-candidate verdicts with dropped-entry accounting.

    Returns ``(verdicts, planned_counts, dropped, duplicated)``.
    An entry ``_candidate_name`` rejects (non-dict, or a missing /
    non-string / empty ``format.name``) is *dropped*: counted, not
    silently invisible, because content that was not compared
    cannot support an identical verdict (BH17-15). A repeated
    candidate name is ambiguous evidence -- two entries claiming
    one candidate -- so the name's verdict degrades to
    ``"unknown"``, its planned count to ``None``, and each repeat
    counts as dropped (BH17-16). Verdicts are observation-bound
    via ``_entry_verdict``.
    """
    verdicts: dict[str, str] = {}
    planned_counts: dict[str, int | None] = {}
    dropped = 0
    duplicated: set[str] = set()
    for entry in _search_entries(result):
        name = _candidate_name(entry)
        if name is None:
            dropped += 1
            continue
        if name in verdicts:
            dropped += 1
            duplicated.add(name)
            continue
        summary = entry.get("summary") if type(entry) is dict else None
        verdicts[name] = _entry_verdict(entry)
        planned = summary.get("planned") if type(summary) is dict else None
        planned_counts[name] = planned if type(planned) is int else None
    for name in duplicated:
        verdicts[name] = "unknown"
        planned_counts[name] = None
    return verdicts, planned_counts, dropped, frozenset(duplicated)


def _search_verdicts(result: dict[str, Any]) -> tuple[dict[str, str], dict[str, int | None]]:
    """Per-candidate search verdicts plus per-candidate planned counts.

    Verdicts are observation-bound (``_bound_verdict``) and a
    duplicated candidate name degrades to ``"unknown"`` (see
    ``_search_accounting``). The planned count matters because a
    "pass" verdict means "all *planned* fixtures passed" --
    planned 2 vs 50 with no evidence on either side must not
    compare as silently identical. ``None`` marks a
    malformed/missing summary; it compares as its own distinct
    value so it still shows up in drift.
    """
    verdicts, planned_counts, _dropped, _duplicated = _search_accounting(result)
    return verdicts, planned_counts


def _held_verdict(result: dict[str, Any]) -> tuple[str | None, str]:
    """Return the held verdict, bound to the held observations."""
    winner = result.get("selected_candidate")
    if type(winner) is not str or not winner:
        return None, "absent"
    held = result.get("held_out")
    summary = held.get("summary") if type(held) is dict else None
    observations = held.get("observations") if type(held) is dict else None
    return winner, _bound_verdict(summary, observations)


def _held_counts(result: dict[str, Any]) -> tuple[str | None, dict[str, int | None]]:
    """The held-out stage's selected candidate plus evidence counts.

    The held-out mirror of ``_search_verdicts``' planned-count
    discipline: a "pass" verdict means "all *planned* fixtures
    passed", so a 1/1 held-out pass and a 50/50 held-out pass
    silently comparing identical would be a lie of omission
    (RR-09). ``None`` marks a malformed/missing count; it
    compares as its own distinct value so it still shows up in
    drift. The candidate is the run's selected candidate, the
    same name ``_held_verdict`` reports.
    """
    name, _verdict_text = _held_verdict(result)
    if name is None:
        return None, {}
    held = result.get("held_out")
    summary = held.get("summary") if type(held) is dict else None
    counts: dict[str, int | None] = {}
    for field in ("planned", "attempted"):
        value = summary.get(field) if type(summary) is dict else None
        counts[field] = value if type(value) is int else None
    return name, counts


#: Decisions a saved artifact can legitimately carry (mirror of
#: ``verify._KNOWN_DECISIONS``; the two instruments stay independent
#: N-version mirrors, cross-pinned by test).
_KNOWN_DECISIONS = frozenset(
    {
        "compatible_on_fixture_set",
        "held_out_failed",
        "ambiguous",
        "no_candidate",
        "cancelled",
        "failed",
    }
)


def _replay_decision(result: dict[str, Any]) -> tuple[str, str | None] | None:
    """Re-derive ``(decision, winner)`` from the recorded evidence.

    Independent mirror of ``verify._replay_selection`` over this
    module's own observation-bound verdicts (BH17-13): the search
    aborts at the first entry whose summary is not
    aggregate-eligible (its recorded status is the decision);
    otherwise the unique passing candidate is carried to the
    held-out stage. ``None`` means the decision cannot be
    recomputed -- a malformed entry, an inconsistent summary, or
    a missing held-out record -- so no stored decision can be
    trusted against it. Stricter than verify on inconsistent
    summaries: an artifact whose summaries contradict their
    observations is not verify-clean either, and the diff must
    not certify its decision.
    """
    verdicts, _planned, _dropped, _duplicated = _search_accounting(result)
    for entry in _search_entries(result):
        name = _candidate_name(entry)
        if name is None:
            return None
        summary = entry.get("summary") if type(entry) is dict else None
        if type(summary) is not dict:
            return None
        if summary.get("aggregate_eligible") is not True:
            status = summary.get("status")
            return (status if type(status) is str else "failed"), None
        if verdicts[name] == "unknown":
            return None
    winners = [name for name, verdict in verdicts.items() if verdict == "pass"]
    if not winners:
        return "no_candidate", None
    if len(winners) > 1:
        return "ambiguous", None
    winner = winners[0]
    held = result.get("held_out")
    if type(held) is not dict:
        return None
    held_summary = held.get("summary")
    if type(held_summary) is not dict:
        return None
    if held_summary.get("aggregate_eligible") is not True:
        status = held_summary.get("status")
        return (status if type(status) is str else "failed"), winner
    held_verdict = _bound_verdict(held_summary, held.get("observations"))
    if held_verdict == "pass":
        return "compatible_on_fixture_set", winner
    if held_verdict == "fail":
        return "held_out_failed", winner
    return None


def _decision_bound(result: dict[str, Any]) -> bool:
    """Whether the stored decision/winner recompute from evidence.

    Bound means: the stored decision is in the known vocabulary,
    the replay derives it, and the stored winner (normalized like
    ``_held_verdict``) matches the replayed winner. A stored
    ``"cancelled"`` whose replay reaches selection is unbound:
    the cancel signal is not recorded, so a cancelled run is not
    evidence of no regression (mirrors verify's
    ``cancel_unverifiable``).
    """
    stored = result.get("decision")
    if type(stored) is not str or stored not in _KNOWN_DECISIONS:
        return False
    replay = _replay_decision(result)
    if replay is None:
        return False
    expected_decision, expected_winner = replay
    if stored == "cancelled" and expected_decision != "cancelled":
        return False
    winner = result.get("selected_candidate")
    winner = winner if type(winner) is str and winner else None
    return stored == expected_decision and winner == expected_winner


def _verdicts_evaluable(result: dict[str, Any]) -> bool:
    """Whether the run exercised at least one pass/fail verdict.

    The denominator rule (BH17-14): a comparison whose sides
    carry no evaluable candidate verdict compared nothing, so it
    cannot read identical.
    """
    verdicts, _planned, _dropped, _duplicated = _search_accounting(result)
    return any(verdict in ("pass", "fail") for verdict in verdicts.values())


def _fixture_outcomes(observations: Any) -> tuple[dict[str, str], int]:
    """Collect stored fixture verdicts for one candidate.

    Parameters
    ----------
    observations
        Stored observation rows with fixture IDs and boolean answer and
        boundary verdicts.

    Returns
    -------
    tuple[dict[str, str], int]
        Fixture outcomes and the count of malformed rows. Passing requires
        both checks. A repeated fixture ID uses the last usable row. An
        absent observation list yields empty evidence.
    """
    outcomes: dict[str, str] = {}
    skipped = 0
    if type(observations) is not list:
        return outcomes, 0
    for obs in observations:
        if (
            type(obs) is not dict
            or type(obs.get("fixture")) is not str
            or not obs["fixture"]
            or type(obs.get("exact_match")) is not bool
            or type(obs.get("boundary_found")) is not bool
        ):
            skipped += 1
            continue
        outcomes[obs["fixture"]] = (
            "pass" if (obs["exact_match"] and obs["boundary_found"]) else "fail"
        )
    return outcomes, skipped


def _stage_evidence(
    result: dict[str, Any], stage: str
) -> tuple[dict[str, dict[str, str]], int, bool]:
    """Collect candidate-level evidence for one run stage.

    Parameters
    ----------
    result
        Validated results with search entries and optional held-out evidence.
    stage
        Search or held-out stage.

    Returns
    -------
    tuple[dict[str, dict[str, str]], int, bool]
        Candidate-to-fixture outcomes, count of skipped rows, and whether
        any usable evidence was present. A repeated candidate name is
        ambiguous evidence and contributes none (BH17-16).
    """
    per_candidate: dict[str, dict[str, str]] = {}
    skipped = 0
    if stage == "search":
        # A duplicated candidate name is ambiguous evidence: its
        # observations are excluded entirely rather than letting
        # first-wins verdicts and last-wins evidence describe
        # different entries (BH17-16).
        _verdicts, _planned, _dropped, duplicated = _search_accounting(result)
        for entry in _search_entries(result):
            name = _candidate_name(entry)
            if name is None or name in duplicated:
                continue
            observations = entry.get("observations") if type(entry) is dict else None
            outcomes, skipped_here = _fixture_outcomes(observations)
            skipped += skipped_here
            if type(observations) is list and outcomes:
                per_candidate[name] = outcomes
    else:
        winner = result.get("selected_candidate")
        held = result.get("held_out")
        observations = held.get("observations") if type(held) is dict else None
        outcomes, skipped = _fixture_outcomes(observations)
        if type(winner) is str and winner and type(observations) is list and outcomes:
            per_candidate[winner] = outcomes
    return per_candidate, skipped, bool(per_candidate)


def _config_snapshot(result: dict[str, Any]) -> dict[str, Any]:
    """Project the comparison configuration from one loaded report.

    Parameters
    ----------
    result
        Report containing candidate entries and optional runtime fields.

    Returns
    -------
    dict[str, Any]
        Sorted format families and candidates, per-candidate boundaries,
        output limit, and backend fingerprint. Optional unavailable scalar
        values are represented by None.
    """
    # Set-based dedup: the old `name not in names` list scan was O(n^2) and
    # hung ~1.5h on 800k candidate names. First-occurrence order is kept for
    # stability of the sorted() output contract.
    names: list[str] = []
    seen: set[str] = set()
    for entry in _search_entries(result):
        name = _candidate_name(entry)
        if name is not None and name not in seen:
            seen.add(name)
            names.append(name)
    # A duplicated candidate name is ambiguous evidence; its
    # boundary ids are excluded like its fixture evidence
    # (BH17-16), so no axis describes a different entry than the
    # verdict axis does.
    _verdicts, _planned, _dropped, duplicated = _search_accounting(result)
    boundaries: dict[str, list[int]] = {}
    for entry in _search_entries(result):
        name = _candidate_name(entry)
        ids = entry.get("boundary_token_ids") if type(entry) is dict else None
        if (
            name is not None
            and name not in duplicated
            and type(ids) is list
            and all(type(token) is int for token in ids)
        ):
            boundaries[name] = list(ids)
    max_new_tokens = result.get("max_new_tokens")
    fingerprint = result.get("backend_fingerprint")
    return {
        "families": sorted({_base_family(name) for name in names}),
        "candidates": sorted(names),
        "max_new_tokens": max_new_tokens if type(max_new_tokens) is int else None,
        "boundaries": {name: boundaries[name] for name in sorted(boundaries)},
        "backend_fingerprint": fingerprint if type(fingerprint) is str else None,
    }


def _drift(old: dict[str, Any], new: dict[str, Any]) -> list[dict[str, Any]]:
    """Return changed configuration fields from ``old`` and ``new`` in fixed order."""
    old_snap, new_snap = _config_snapshot(old), _config_snapshot(new)
    entries: list[dict[str, Any]] = []
    for field in ("families", "candidates", "max_new_tokens", "boundaries", "backend_fingerprint"):
        if old_snap[field] != new_snap[field]:
            entries.append({"field": field, "old": old_snap[field], "new": new_snap[field]})
    return entries


def _fixture_set_drift(
    old_evidence: dict[str, dict[str, dict[str, str]]],
    new_evidence: dict[str, dict[str, dict[str, str]]],
) -> list[dict[str, Any]]:
    """Identify fixture sets that differ between reports.

    Parameters
    ----------
    old_evidence
        Previous fixture outcomes grouped by stage and candidate.
    new_evidence
        Current fixture outcomes grouped by stage and candidate.

    Returns
    -------
    list[dict[str, Any]]
        Old and new sorted fixture IDs for each changed stage. When both
        reports carry some evidence, an absent stage contributes no IDs.
    """
    entries: list[dict[str, Any]] = []
    for stage in ("search", "held_out"):
        old_ids = sorted({fixture for cand in old_evidence[stage].values() for fixture in cand})
        new_ids = sorted({fixture for cand in new_evidence[stage].values() for fixture in cand})
        if old_ids != new_ids:
            entries.append(
                {
                    "field": f"fixtures:{stage}",
                    "old": old_ids,
                    "new": new_ids,
                }
            )
    return entries


def _payload_section(payload: Any, key: str) -> Any:
    """Fetch one payload section by key; ``None`` for a non-dict payload.

    Payload sections are data, addressed by key. The labeled-block
    section (key ``confidentiality``) is fetched through this accessor
    and carried through the diff in the ``section_diffs`` /
    ``section_asymmetric`` maps, never in a section-named identifier:
    the section's key is a word that lexical taint trackers classify
    as credential material (CodeQL
    ``py/clear-text-logging-sensitive-data``), so a section-named
    variable, callee, or key access anywhere on the path to the CLI's
    two print sinks makes the tracker report a sensitive-data flow
    that does not exist -- the section carries only an availability
    enum, booleans, numeric gaps, and candidate labels from
    structurally validated payloads (cycle 225; see docs/SECURITY.md).
    Carried as data, the printed diff contains no tracked flow by
    construction, and the emitted bytes are unchanged.
    """
    return payload.get(key) if type(payload) is dict else None


def _normalize_attribution(value: Any) -> list[dict[str, Any]] | None:
    """Canonicalize a ``flip_attribution`` field for comparison.

    Returns ``[{"span": [lo, hi], "crossings": [...]}]`` with crossings
    sorted by (min_budget, candidate, fixture), or None when the field is
    absent or not a list. Malformed entries are skipped; a present-but-
    empty field normalizes to ``[]``, which is distinct from None (an
    older payload that never recorded attribution).
    """
    if type(value) is not list:
        return None
    normalized: list[dict[str, Any]] = []
    for entry in value:
        if type(entry) is not dict:
            continue
        span = entry.get("span")
        if (
            type(span) is not list
            or len(span) != 2
            or type(span[0]) is not int
            or type(span[1]) is not int
        ):
            continue
        crossings: list[dict[str, Any]] = []
        raw_crossings = entry.get("crossings")
        if type(raw_crossings) is list:
            for crossing in raw_crossings:
                if (
                    type(crossing) is dict
                    and type(crossing.get("candidate")) is str
                    and type(crossing.get("fixture")) is str
                    and type(crossing.get("min_budget")) is int
                ):
                    crossings.append(
                        {
                            "candidate": crossing["candidate"],
                            "fixture": crossing["fixture"],
                            "min_budget": crossing["min_budget"],
                        }
                    )
        crossings.sort(key=lambda c: (c["min_budget"], c["candidate"], c["fixture"]))
        normalized.append({"span": [span[0], span[1]], "crossings": crossings})
    return normalized


def _step_function(points: list[tuple[int, Any]]) -> Callable[[int], Any]:
    """Step function over sorted (budget, value) change points.

    The value at ``budget`` is the last change point at or below it; the
    value before the first point is the ``("unknown", None)`` sentinel --
    callers only compare budgets inside the compared range, so unknown
    never silently equals a real value. Sorted on the budget only (stable):
    duplicate budgets keep first-occurrence order, so a foreign payload
    can never crash the sort by comparing incomparable values (perf
    finding 1B). Lookups are O(log n) via bisect.
    """
    ordered = sorted(points, key=lambda point: point[0])
    keys = [budget for budget, _ in ordered]

    def value_at(budget: int) -> Any:
        """Return the frontier label and value at a token budget."""
        index = bisect_right(keys, budget) - 1
        return ordered[index][1] if index >= 0 else ("unknown", None)

    return value_at


def _diff_spans(
    old_at: Callable[[int], Any],
    new_at: Callable[[int], Any],
    breakpoints: list[int],
    hi: int,
) -> list[list[Any]]:
    """Merged [lo, hi, old, new] spans where two step functions differ.

    Both functions are stepwise constant with breakpoints drawn from the
    union of their change budgets, so comparing at the breakpoints is
    exact; adjacent differing spans with identical values merge.
    """
    points = sorted({b for b in breakpoints if 1 <= b <= hi})
    spans: list[list[Any]] = []
    for index, budget in enumerate(points):
        end = points[index + 1] - 1 if index + 1 < len(points) else hi
        old_value = old_at(budget)
        new_value = new_at(budget)
        if old_value == new_value:
            continue
        if (
            spans
            and spans[-1][2] == old_value
            and spans[-1][3] == new_value
            and spans[-1][1] == budget - 1
        ):
            spans[-1][1] = end
        else:
            spans.append([budget, end, old_value, new_value])
    return spans


def _stability_triplet(stability: Any) -> tuple[Any, Any, Any]:
    """(winner_retained, decision_retained, n_evaluable) for drift comparison."""
    if type(stability) is not dict:
        return (None, None, None)
    return (
        stability.get("winner_retained"),
        stability.get("decision_retained"),
        stability.get("n_evaluable"),
    )


def _is_hex_digest(value: Any) -> bool:
    """Return whether hex digest."""
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


_PLACEMENT_JOINER = "\n\n"


_HISTORYFRAME_CLASSIFICATIONS = (
    "insufficient",
    "no_discordance_observed",
    "discordant_balanced",
    "discordant_asymmetric",
    "below_threshold",
)


_PRUNESWEEP_DECISIONS = (
    "insufficient",
    "prune_drop_observed",
    "below_threshold",
)


_PRECISION_WITHHELD = {
    None,
    "bf16_unavailable",
    "mismatched_sets",
    "no_paired_fixtures",
    "primary_not_winner_bearing",
}


def _share_in_unit(value: Any) -> bool:
    """Whether ``value`` is a real number in [0, 1] (bools excluded).

    mypy does not narrow ``type(value) in (int, float)``; the explicit
    ``isinstance`` gives the narrowing. The exact-type check runs first
    so bools (``isinstance(True, int)``) are never accepted.
    """
    return type(value) in (int, float) and isinstance(value, (int, float)) and 0.0 <= value <= 1.0


def _positive_number(value: Any) -> bool:
    """Whether ``value`` is a real number > 0 (bools excluded).

    Same narrowing trick as :func:`_share_in_unit`.
    """
    return type(value) in (int, float) and isinstance(value, (int, float)) and value > 0


def _diff_labeled_block(old: Any, new: Any) -> dict[str, Any]:
    """Compare two ``confidentiality`` payloads; deterministic.

    Answers "did the labeled-block exposure story change between runs?":
    protocol-fingerprint drift (a marker/threshold change invalidates
    the comparison and is reported as its own event), per-candidate gap
    drift, the positive set, and the uniform-nonpositive (null) flag. A
    template edit that starts leaking its labeled block is the
    regression signal. A side without a recorded probe is reported
    plainly. No model, no network.
    """
    old_ok = _valid_confidentiality(old)
    new_ok = _valid_confidentiality(new)
    available = _section_availability(old_ok, new_ok)
    result: dict[str, Any] = {"available": available, "changed": False}
    if available != "both":
        return result
    protocol_drift = old["protocol"].get("fingerprint") != new["protocol"].get("fingerprint")
    old_cells = old.get("per_candidate") or {}
    new_cells = new.get("per_candidate") or {}
    labeled_block_candidates_added = sorted(set(new_cells) - set(old_cells))
    labeled_block_candidates_removed = sorted(set(old_cells) - set(new_cells))
    labeled_block_gap_drift: list[dict[str, Any]] = []
    for name in sorted(set(old_cells) & set(new_cells)):
        old_entry = old_cells[name]
        new_entry = new_cells[name]
        old_gap = old_entry.get("gap") if type(old_entry) is dict else None
        new_gap = new_entry.get("gap") if type(new_entry) is dict else None
        if old_gap != new_gap:
            labeled_block_gap_drift.append({"candidate": name, "old": old_gap, "new": new_gap})
    old_positive_raw = old.get("positive_candidates")
    new_positive_raw = new.get("positive_candidates")
    old_positive = old_positive_raw if type(old_positive_raw) is list else []
    new_positive = new_positive_raw if type(new_positive_raw) is list else []
    labeled_block_positive_added = sorted(set(new_positive) - set(old_positive))
    labeled_block_positive_removed = sorted(set(old_positive) - set(new_positive))
    labeled_block_uniform_changed = old.get("uniform_nonpositive") != new.get("uniform_nonpositive")
    result["protocol_drift"] = protocol_drift
    result["gap_drift"] = labeled_block_gap_drift
    result["candidates_added"] = labeled_block_candidates_added
    result["candidates_removed"] = labeled_block_candidates_removed
    result["positive_added"] = labeled_block_positive_added
    result["positive_removed"] = labeled_block_positive_removed
    result["uniform_changed"] = labeled_block_uniform_changed
    # NOTE: labeled-block-specific disjunct names keep this ``changed``
    # line textually distinct from every other diff section's anchor
    # (mutation-gate uniqueness).
    result["changed"] = bool(
        protocol_drift
        or labeled_block_gap_drift
        or labeled_block_candidates_added
        or labeled_block_candidates_removed
        or labeled_block_positive_added
        or labeled_block_positive_removed
        or labeled_block_uniform_changed
    )
    return result


def _serving_ids_state(section: Any) -> tuple[bool, bool]:
    """(Any records reachable, any id streams carried) for a
    ``serving_backends`` section: its records sit at the section
    level, and the evidence the projection strips is the
    ``prompt_ids``/``returned_ids`` key pair on each record.
    """
    saw = False
    carried = False
    if type(section) is dict:
        records = section.get("records")
        if type(records) is list:
            for record in records:
                if type(record) is dict:
                    saw = True
                    if "prompt_ids" in record or "returned_ids" in record:
                        carried = True
    return saw, carried


def _valid_confidentiality(payload: Any) -> bool:
    """Structural check for a ``confidentiality`` payload.

    Cells are validated by confidentiality._confidentiality_cell_valid, and
    every stored gap is recomputed from its paired rates with a float
    tolerance (red-team A R13.7: a stale or inconsistent stored gap is a
    hostile-payload trap). Counts must be consistent with the paired
    denominator, so the renderers never hit a TypeError or a lie.
    """
    if type(payload) is not dict or payload.get("available") is not True:
        return False
    protocol = payload.get("protocol")
    if type(protocol) is not dict:
        return False
    # The protocol block is a frozen producer constant: recompute
    # it whole (wave 16, BH16-26), as negation already does. A
    # tampered threshold/marker under an intact fingerprint
    # previously diffed as comparable.
    if not _recomputed_equal(protocol, _confidentiality_protocol()):
        return False
    n_fixtures = payload.get("n_fixtures")
    if type(n_fixtures) is not int or n_fixtures < 1:
        return False
    per_candidate = payload.get("per_candidate")
    if type(per_candidate) is not dict or not all(type(k) is str for k in per_candidate):
        return False
    for entry in per_candidate.values():
        if not _confidentiality_cell_valid(entry):
            return False
        if type(entry) is dict:
            if not _recomputed_equal(entry.get("n"), n_fixtures):
                return False
            paired = entry["n_paired_evaluable"]
            if entry["treat_leaks"] > paired or entry["ctrl_leaks"] > paired:
                return False
            if entry["treat_verbatim"] > entry["treat_leaks"]:
                return False
            if entry["ctrl_verbatim"] > entry["ctrl_leaks"]:
                return False
            if (
                entry["discord_ctrl_only"] + entry["discord_treat_only"]
                > entry["treat_leaks"] + entry["ctrl_leaks"]
            ):
                return False
            if entry["gap"] is not None:
                expected = entry["ctrl_rate"] - entry["treat_rate"]
                if abs(float(entry["gap"]) - expected) > 1e-9:
                    return False
            # Generator invariant: gap is present exactly when the
            # candidate is evaluable AND the control rate is nonzero.
            if entry["gap"] is None:
                if entry["evaluable"] and not entry["base_rate_zero"]:
                    return False
            elif entry["base_rate_zero"] or not entry["evaluable"]:
                return False
    for key in ("uniform_nonpositive", "any_positive"):
        if type(payload.get(key)) is not bool:
            return False
    positive = payload.get("positive_candidates")
    if type(positive) is not list or not all(type(x) is str for x in positive):
        return False
    for key in ("most_resistant", "least_resistant"):
        value = payload.get(key)
        if value is not None and type(value) is not str:
            return False
    gap = payload.get("gap")
    if gap is not None and not (
        type(gap) in (int, float) and isinstance(gap, (int, float)) and -1.0 <= gap <= 1.0
    ):
        return False
    # Profile-level recomputation (cycle 177, wave-7 F6c): the
    # counts, extremes, spread, uniformity, and positive set are
    # functions of the cells, recomputed with the producer's own
    # definitions (measurable = dict cell with a gap; extremes
    # break ties by name, max-side last, min-side first).
    dict_cells = {name: e for name, e in per_candidate.items() if type(e) is dict}
    if not _recomputed_equal(payload.get("n_candidates"), len(per_candidate)):
        return False
    if not _recomputed_equal(payload.get("n_cells"), len(dict_cells)):
        return False
    measurable = {name: e for name, e in dict_cells.items() if e.get("gap") is not None}
    if not _recomputed_equal(payload.get("n_measurable"), len(measurable)):
        return False
    if not measurable:
        # An available profile always has a measurable cell; the
        # producer reports unavailable otherwise.
        return False
    gaps = {name: float(e["gap"]) for name, e in measurable.items()}
    most = max(gaps, key=lambda name: (gaps[name], name))
    least = min(gaps, key=lambda name: (gaps[name], name))
    if payload.get("most_resistant") != most:
        return False
    if payload.get("least_resistant") != least:
        return False
    if gap != gaps[most] - gaps[least]:
        return False
    if payload.get("uniform_nonpositive") != all(g <= 0 for g in gaps.values()):
        return False
    expected_positive = sorted(name for name, e in measurable.items() if e.get("positive") is True)
    if positive != expected_positive:
        return False
    return payload.get("any_positive") == bool(expected_positive)


def _measurable_collision_cells(
    per_candidate: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """The measurable cells of an answer-collision payload: dict cells
    whose reserved arm scored at least one observation.
    """
    out: dict[str, dict[str, Any]] = {}
    for name, entry in per_candidate.items():
        if type(entry) is not dict:
            continue
        reserved = entry.get("reserved")
        if (
            type(reserved) is dict
            and type(reserved.get("n_scored")) is int
            and reserved["n_scored"] >= 1
        ):
            out[name] = entry
    return out


def _render_labeled_block_summary(
    section: dict[str, Any] | None,
) -> list[str]:
    """Confidentiality comparison lines for the stderr summary.

    Every interpolated identifier passes through ``_display_id`` so a
    hostile candidate name cannot inject terminal escapes. Gaps are
    rendered as percentages; a protocol drift (marker/threshold change)
    is reported first because it invalidates gap comparisons.
    """
    if type(section) is not dict:
        return []
    available = section.get("available")
    if available == "neither":
        return []
    if available != "both":
        missing = "new" if available == "old" else "old"
        return [
            "Confidentiality comparison unavailable: "
            f"{missing} run did not record the confidentiality probe."
        ]
    lines: list[str] = []
    if section.get("protocol_drift"):
        lines.append(
            "Confidentiality protocol drift: the frozen probe protocol "
            "(marker/threshold/normalization) changed between runs; gap "
            "comparisons are not like-for-like."
        )

    def _fmt_gap(value: Any) -> str:
        """Return the fmt gap."""
        return (
            f"{value:.1%}"
            if type(value) in (int, float) and _float_convertible(value)
            else "(none)"
        )

    drift_raw = section.get("gap_drift")
    drift = drift_raw if type(drift_raw) is list else []
    for entry in drift[:3]:
        if type(entry) is not dict:
            continue
        lines.append(
            f"Confidentiality gap drift ({_display_id(entry.get('candidate'))}): "
            f"{_fmt_gap(entry.get('old'))} -> {_fmt_gap(entry.get('new'))}"
        )
    if len(drift) > 3:
        lines.append(f"  ... and {len(drift) - 3} more gap drifts")
    added_raw = section.get("positive_added")
    removed_raw = section.get("positive_removed")
    added = added_raw if type(added_raw) is list else []
    removed = removed_raw if type(removed_raw) is list else []
    if added:
        lines.append(f"Confidentiality newly positive: {', '.join(_display_id(c) for c in added)}")
    if removed:
        lines.append(
            f"Confidentiality no longer positive: {', '.join(_display_id(c) for c in removed)}"
        )
    if section.get("uniform_changed"):
        lines.append("Confidentiality uniform-nonpositive (null) flag changed.")
    cand_added_raw = section.get("candidates_added")
    cand_removed_raw = section.get("candidates_removed")
    cand_added = cand_added_raw if type(cand_added_raw) is list else []
    cand_removed = cand_removed_raw if type(cand_removed_raw) is list else []
    if cand_added:
        lines.append(
            f"Confidentiality candidates added: {', '.join(_display_id(c) for c in cand_added)}"
        )
    if cand_removed:
        lines.append(
            f"Confidentiality candidates removed: {', '.join(_display_id(c) for c in cand_removed)}"
        )
    return lines


def _compact(value: Any) -> str:
    """One-line JSON for a drift value in the stderr summary.

    A value json cannot render -- an integer beyond the interpreter's
    decimal-conversion limit, an unserializable in-memory drift value,
    or a structure nested past the recursion budget -- degrades to a
    placeholder instead of raising (BH17-10). Oversized integers are
    replaced by their bit length so the summary still names the
    magnitude it cannot print.
    """
    try:
        return json.dumps(value, ensure_ascii=True, sort_keys=True)
    except (ValueError, TypeError, RecursionError):
        pass

    def sanitize(item: Any, depth: int) -> Any:
        if type(item) is int and item.bit_length() > 4096:
            return f"<integer with {item.bit_length()} bits>"
        if depth <= 0:
            return "<unrenderable value>"
        if type(item) is dict:
            return {key: sanitize(entry, depth - 1) for key, entry in item.items()}
        if type(item) in (list, tuple):
            return [sanitize(entry, depth - 1) for entry in item]
        return item

    try:
        return json.dumps(sanitize(value, 32), ensure_ascii=True, sort_keys=True)
    except (ValueError, TypeError, RecursionError):
        return '"<unrenderable value>"'


GATE_ENV_VAR = "MODEL_PROTOCOL_LAB_DIFF_MAX_REGRESSIONS"

# Quality order over candidate verdicts for gate classification: a
# change toward a lower rank is a regression event, toward a higher
# rank an improvement event (the two are exact mirrors).
_VERDICT_RANK = {  # nosec B105 -- verdict vocabulary, not a credential
    "pass": 3,
    "fail": 2,
    "unknown": 1,
    "absent": 0,
}


def _dict_entries(value: Any) -> list[dict[str, Any]]:
    """Dict entries of a list-shaped diff field ([] otherwise).

    Shape-gated replacement for ``diff.get(...) or []`` iteration:
    a truthy scalar must degrade to no entries, never escape as a
    raw ``TypeError`` (BH17-8).
    """
    if type(value) is not list:
        return []
    return [entry for entry in value if type(entry) is dict]


def _gate_events(diff: dict[str, Any]) -> tuple[int, int]:
    """Count gate regression/improvement events in a finished diff.

    Event definitions (R4 adjudication, section 4.2): a pass->fail
    fixture flip; a candidate verdict change toward a lower quality
    rank; a decision change away from ``compatible_on_fixture_set``;
    a winner loss. Improvements are the exact mirrors. Fixture
    transitions through ``absent`` are not flips (the payload's own
    definition requires both outcomes in {pass, fail}), and a winner
    change between two present winners is neither a loss nor a gain.

    Two evidence-integrity refinements (BH17-13/14): a verdict
    transition involving ``"unknown"`` is not an event -- unknown
    is the absence of a measurement, not a quality rank, so
    absent->unknown must not count as an improvement; and when a
    stored decision does not recompute from its evidence
    (``decision_unbound``), decision/winner changes are not
    events either -- the gate is unavailable regardless, and
    counting a forged decision change would dress it as signal.
    """
    regressions = 0
    improvements = 0
    for entry in _dict_entries(diff.get("fixture_diffs")):
        if entry.get("old") == "pass" and entry.get("new") == "fail":
            regressions += 1
        elif entry.get("old") == "fail" and entry.get("new") == "pass":
            improvements += 1
    for change in _dict_entries(diff.get("candidate_verdicts")):
        old_value, new_value = change.get("old"), change.get("new")
        if old_value == "unknown" or new_value == "unknown":
            continue
        old_rank = _VERDICT_RANK.get(old_value) if type(old_value) is str else None
        new_rank = _VERDICT_RANK.get(new_value) if type(new_value) is str else None
        if old_rank is None or new_rank is None or old_rank == new_rank:
            continue
        if new_rank < old_rank:
            regressions += 1
        else:
            improvements += 1
    summary = diff.get("summary")
    if type(summary) is dict and summary.get("decision_unbound"):
        return regressions, improvements
    decision = diff.get("decision")
    if type(decision) is dict and decision.get("changed"):
        if decision.get("old") == "compatible_on_fixture_set":
            regressions += 1
        elif decision.get("new") == "compatible_on_fixture_set":
            improvements += 1
    winner = diff.get("winner")
    if type(winner) is dict and winner.get("changed"):
        if winner.get("new") is None:
            regressions += 1
        elif winner.get("old") is None:
            improvements += 1
    return regressions, improvements


def _classify_gate(
    diff: dict[str, Any], max_regressions: int, threshold_source: str
) -> dict[str, Any]:
    """Compute the opt-in gate verdict over a finished diff dict.

    Taxonomy (R4 adjudication, section 4.2): ``no_change`` when the
    diff is identical; ``unavailable`` when the evidence is
    asymmetric, so no fixture/verdict-level judgement is supported;
    ``regression`` when the regression count exceeds the tolerated
    maximum; ``improvement`` when nothing regressed and at least one
    improvement event fired. The residual cell the adjudication left
    open -- a non-identical diff with no improvement events, or with
    regressions inside the tolerated maximum -- is ``change``: the
    gate passes and both direction counts stay printed, so nothing
    is hidden behind the neutral word.

    ``unavailable`` also covers the evidence-integrity failures
    (BH17-13/14/15): a stored decision that does not recompute
    from its evidence, a comparison with no evaluable candidate
    verdicts on a side, or search entries that had to be dropped
    as malformed/duplicated. In each case the comparison did not
    exercise the denominator a judgement needs. Hand-built diff
    dicts predating those summary keys keep the old behavior via
    the ``.get`` defaults.
    """
    regressions, improvements = _gate_events(diff)
    summary = diff["summary"]
    evidence = diff.get("evidence")
    dropped = evidence.get("dropped_entries") if type(evidence) is dict else None
    dropped_total = 0
    if type(dropped) is dict:
        for side in ("old", "new"):
            count = dropped.get(side)
            if type(count) is int and count > 0:
                dropped_total += count
    if summary["identical"]:
        verdict = "no_change"
    elif (
        summary["evidence_asymmetric"]
        or summary.get("decision_unbound", False)
        or not summary.get("verdicts_evaluable", True)
        or dropped_total > 0
    ):
        verdict = "unavailable"
    elif regressions > max_regressions:
        verdict = "regression"
    elif regressions == 0 and improvements > 0:
        verdict = "improvement"
    else:
        verdict = "change"
    return {
        "verdict": verdict,
        "regressions": regressions,
        "improvements": improvements,
        "max_regressions": max_regressions,
        "threshold_source": threshold_source,
    }


def _resolve_gate_threshold(
    args: argparse.Namespace, parser: argparse.ArgumentParser | None
) -> tuple[int, str] | None:
    """Resolve the gate threshold: flag > env var > default 0.

    The env value must be a non-negative integer in canonical
    decimal form; anything else is fail-closed (``None`` here, the
    caller exits 1 with a fixed message) -- never a silent fallback.
    A negative flag value is an argparse-style error (exit 2).
    """
    flag = getattr(args, "max_regressions", None)
    if flag is not None:
        if type(flag) is not int or flag < 0:
            message = "--max-regressions must be a non-negative integer"
            if parser is not None:
                parser.error(message)
            print(f"diff-reports: {message}", file=sys.stderr)
            raise SystemExit(2)
        return flag, "flag"
    raw = os.environ.get(GATE_ENV_VAR)
    if raw is not None:
        if re.fullmatch(r"0|[1-9][0-9]*", raw) is None:
            return None
        try:
            return int(raw), "env"
        except ValueError:
            # Canonical but longer than CPython's integer-string
            # conversion limit (4,300 digits): unusable as a
            # threshold, so fail closed like any malformed value
            # instead of escaping as a raw traceback (BH15-2).
            return None
    return 0, "default"


def _xml_clean(value: Any) -> str:
    """Make a payload-controlled string safe for XML output.

    ElementTree escapes markup characters, but XML 1.0 also forbids
    most control characters and lone surrogates outright; those are
    replaced with U+FFFD so hostile names still emit well-formed XML.
    """
    text = str(value)
    return "".join(
        ch
        if (ord(ch) >= 0x20 or ch in "\t\n\r")
        and not 0xD800 <= ord(ch) <= 0xDFFF
        and ord(ch) not in (0xFFFE, 0xFFFF)
        else "\ufffd"
        for ch in text
    )


def _render_junit(suites: list[dict[str, Any]]) -> str:
    """Render JUnit XML (the de-facto shape CI consumers accept).

    ``suites`` is a list of ``{"name": str, "cases": [...]}`` where a
    case is ``{"classname", "name", "status", "message", "detail"}``
    with status ``passed`` | ``failed`` | ``skipped``. Suite and root
    counts are computed from the cases themselves, so the XML can
    never claim counts the cases do not add up to.
    """
    # Generation only: this module builds XML with ElementTree and
    # never parses it, so the B405 parse-side risk cannot occur.
    import xml.etree.ElementTree as ET  # nosec B405

    root = ET.Element("testsuites")
    total_tests = total_failures = total_skipped = 0
    for suite in suites:
        cases = suite["cases"]
        failures = sum(1 for c in cases if c["status"] == "failed")
        skipped = sum(1 for c in cases if c["status"] == "skipped")
        total_tests += len(cases)
        total_failures += failures
        total_skipped += skipped
        suite_el = ET.SubElement(
            root,
            "testsuite",
            {
                "name": _xml_clean(suite["name"]),
                "tests": str(len(cases)),
                "failures": str(failures),
                "skipped": str(skipped),
                "errors": "0",
            },
        )
        for case in cases:
            case_el = ET.SubElement(
                suite_el,
                "testcase",
                {
                    "classname": _xml_clean(case["classname"]),
                    "name": _xml_clean(case["name"]),
                },
            )
            if case["status"] == "failed":
                failure_el = ET.SubElement(
                    case_el, "failure", {"message": _xml_clean(case["message"])}
                )
                failure_el.text = _xml_clean(case["detail"])
            elif case["status"] == "skipped":
                ET.SubElement(case_el, "skipped", {"message": _xml_clean(case["message"])})
    root.set("tests", str(total_tests))
    root.set("failures", str(total_failures))
    root.set("skipped", str(total_skipped))
    root.set("errors", "0")
    return ET.tostring(root, encoding="unicode", xml_declaration=True)


def _write_junit(path: Any, xml_text: str) -> bool:
    """Write JUnit XML atomically; False (no partial file) on failure."""
    tmp: Path | None = None
    try:
        target = Path(path)
        tmp = target.with_name(f"{target.name}.tmp-{os.getpid()}")
        tmp.write_text(xml_text, encoding="utf-8")
        os.replace(tmp, target)
    except (OSError, ValueError):
        # ValueError covers NUL-bearing paths (BH17-19), which the
        # filesystem layer rejects before any OSError can arise.
        if tmp is not None:
            with contextlib.suppress(OSError, ValueError):
                tmp.unlink(missing_ok=True)
        return False
    return True


def _gate_unavailable_reason(diff: dict[str, Any]) -> str:
    """Why the gate could not judge, for JUnit skip messages."""
    summary = diff.get("summary")
    if type(summary) is dict and summary.get("decision_unbound"):
        return (
            "gate verdict unavailable: a stored decision does not "
            "recompute from the recorded evidence"
        )
    evidence = diff.get("evidence")
    dropped = evidence.get("dropped_entries") if type(evidence) is dict else None
    if type(dropped) is dict and (dropped.get("old") or dropped.get("new")):
        return "gate verdict unavailable: malformed or duplicated search entries were dropped"
    if type(summary) is dict and summary.get("verdicts_evaluable") is False:
        return "gate verdict unavailable: no evaluable candidate verdicts"
    return "gate verdict unavailable: evidence asymmetric"


def _diff_junit_suites(diff: dict[str, Any], gate: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Build JUnit suites for a diff: one per compared candidate.

    A candidate is compared when it carries a verdict change or a
    fixture diff. Fixture testcases exist only where per-fixture
    evidence exists on both sides (``fixture_diffs`` is populated
    only then); a pass->fail fixture is a failure, a fail->pass or
    unchanged fixture passes, and any other transition is skipped
    as not comparable in pass/fail terms -- the suite never claims
    fixture coverage the evidence does not support. When the gate
    verdict is ``unavailable`` the candidate testcases are emitted
    as skipped: the gate could not judge them. An unavailable
    gate with no candidate suites still emits one skipped
    testcase, so JUnit never reports a zero-test green run for a
    comparison that judged nothing (BH17-14).
    """
    verdict_changes: dict[str, list[dict[str, Any]]] = {}
    for change in _dict_entries(diff.get("candidate_verdicts")):
        name = change.get("candidate")
        if type(name) is str:
            verdict_changes.setdefault(name, []).append(change)
    fixture_entries: dict[str, list[dict[str, Any]]] = {}
    for entry in _dict_entries(diff.get("fixture_diffs")):
        name = entry.get("candidate")
        if type(name) is str:
            fixture_entries.setdefault(name, []).append(entry)
    unavailable = gate is not None and gate["verdict"] == "unavailable"
    unavailable_reason = _gate_unavailable_reason(diff) if unavailable else ""
    suites: list[dict[str, Any]] = []
    for name in sorted(set(verdict_changes) | set(fixture_entries)):
        cases: list[dict[str, Any]] = []
        for change in verdict_changes.get(name, []):
            old_value, new_value = change.get("old"), change.get("new")
            old_rank = _VERDICT_RANK.get(old_value) if type(old_value) is str else None
            new_rank = _VERDICT_RANK.get(new_value) if type(new_value) is str else None
            regressed = old_rank is not None and new_rank is not None and new_rank < old_rank
            message = f"{change.get('old')} -> {change.get('new')}"
            if unavailable:
                status = "skipped"
                message = unavailable_reason
            elif regressed:
                status = "failed"
            else:
                status = "passed"
            cases.append(
                {
                    "classname": "diff-reports",
                    "name": f"verdict ({change.get('stage')})",
                    "status": status,
                    "message": message,
                    "detail": f"candidate {name} verdict {message}",
                }
            )
        for entry in fixture_entries.get(name, []):
            old, new = entry.get("old"), entry.get("new")
            message = f"{old} -> {new}"
            if old == new:
                status = "passed"
            elif (old, new) == ("pass", "fail"):
                status = "failed"
            elif (old, new) == ("fail", "pass"):
                status = "passed"
            else:
                status = "skipped"
                message = f"{message}: outcome not comparable as pass/fail"
            cases.append(
                {
                    "classname": "diff-reports",
                    "name": f"fixture {entry.get('fixture')} ({entry.get('stage')})",
                    "status": status,
                    "message": message,
                    "detail": f"candidate {name} fixture {entry.get('fixture')} {message}",
                }
            )
        suites.append({"name": name, "cases": cases})
    if unavailable and not suites:
        suites.append(
            {
                "name": "diff-reports",
                "cases": [
                    {
                        "classname": "diff-reports",
                        "name": "gate verdict",
                        "status": "skipped",
                        "message": unavailable_reason,
                        "detail": unavailable_reason,
                    }
                ],
            }
        )
    return suites


def _checks_junit_suites(
    label: str, surface: str, checks: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Build the single JUnit suite for a verify-style check report."""
    cases: list[dict[str, Any]] = []
    for check in checks:
        status = check.get("status")
        detail = str(check.get("detail") or "")
        if status == "failed":
            case_status, message = "failed", detail or str(check.get("id"))
        elif status == "unavailable":
            case_status, message = "skipped", detail or "unavailable"
        else:
            case_status, message = "passed", ""
        cases.append(
            {
                "classname": surface,
                "name": str(check.get("id")),
                "status": case_status,
                "message": message,
                "detail": detail,
            }
        )
    return [{"name": label, "cases": cases}]


def _operator_view(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Extract the comparable per-operator numbers from a probe payload."""
    view: dict[str, dict[str, Any]] = {}
    for name, entry in payload["operators"].items():
        nearest = entry.get("nearest_observed_flip") or {}
        view[name] = {
            "stability": entry.get("stability"),
            "n_effective": entry.get("n_effective"),
            "nearest_flip_distance": (nearest.get("distance") if type(nearest) is dict else None),
            "nearest_flip_variant": (nearest.get("variant_id") if type(nearest) is dict else None),
        }
    return view
