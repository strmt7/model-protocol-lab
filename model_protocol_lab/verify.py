"""Independent results-integrity replay (``mpl verify``).

Re-derives an experiment's recorded decision, winner, and post-hoc
diagnostics from the stored ``results.json`` artifact alone, through code
paths independent of the ones that produced them (N-version cross-check):

- the selection rule is re-implemented as :func:`oracle_select_winner`
  instead of re-calling ``experiments._select_winner``;
- the token-budget frontier and the held-out budget floor are recomputed
  from the recorded observations and compared for exact equality with the
  stored sections;
- the search/held-out fixture split is checked for overlap, and every
  candidate is checked to have run the same search fixtures.

What verify can and cannot prove is stated on every check. Cancelled runs
do not record the cancel signal, so a stored ``"cancelled"`` decision is
reported ``"unavailable"`` rather than re-derived. Runs written without
``--include-evidence`` strip the raw observations, so
observation-dependent checks report ``"unavailable"`` instead of
pretending. A check is ``"failed"`` only when the artifact positively
contradicts what the pipeline would have written.

Plain verification loads no model and uses no network, and is
deterministic. The one exception is the opt-in ``--determinism``
audit: it loads the operator's local checkpoint through the same
backend ``run`` uses and re-executes the recorded search observations
(see ``determinism.py`` and ``docs/DETERMINISM_AUDIT_DESIGN.md``).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .report_schema import (
    invalid_forward_budget_field,
    supports_report_schema,
    uses_request_cache,
    valid_attempted_count,
)

# Mirrors diffreports._CONTROL_CHARS (kept local so this module does not
# import the CLI or the diff engine): strips ASCII controls, DEL, C1
# controls, lone surrogates, and Unicode bidi controls. A hostile
# results.json must not inject terminal escape sequences or Trojan Source
# reordering into the stderr summary. BOM, zero-width space and soft
# hyphen are deliberately preserved: they are diagnostically valuable and
# cannot reorder displayed text.
_CONTROL_CHARS = re.compile(
    r"[\x00-\x1f\x7f-\x9f\ud800-\udfff\u200e\u200f\u2028\u2029\u202a-\u202e\u2066-\u2069]"
)


def _display_id(value: str) -> str:
    """Operator-visible names/IDs with control characters stripped
    and the R4-7 200-character preview cap applied: a hostile name
    must not be able to flood a report detail or a terminal
    (oversight security S-9b — one 60,000-character entry name
    produced a 60,013-character seal detail before the cap).
    """
    cleaned = _CONTROL_CHARS.sub("", value)
    if len(cleaned) > 200:
        return cleaned[:200] + "..."
    return cleaned


_PASSED = "passed"
_FAILED = "failed"
_UNAVAILABLE = "unavailable"

#: Decisions a saved artifact can legitimately carry. "not_started" is the
#: in-memory initial value and must never appear in a saved report.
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

#: Decisions that imply a selected search candidate was carried forward.
_SELECTED_DECISIONS = frozenset({"compatible_on_fixture_set", "held_out_failed"})

#: RunStatus values a per-candidate summary can carry on the abort path.
_ABORT_STATUSES = frozenset({"cancelled", "failed"})


def oracle_select_winner(winner_names: list[str]) -> tuple[str, str | None]:
    """Independent reimplementation of the search-phase selection decision.

    N-version oracle for ``experiments._select_winner``: exactly one
    winner selects it; zero winners abstain as ``"no_candidate"``; more
    than one abstain as ``"ambiguous"``. Cancellation is deliberately not
    part of this oracle -- the cancel signal is not recorded in
    ``results.json``, so verify treats a stored ``"cancelled"`` decision
    as unverifiable rather than re-deriving it.

    A Hypothesis cross-test
    (``tests/test_cycle131_verify_audit.py``) pins agreement with
    ``experiments._select_winner`` on generated winner lists.

    Parameters
    ----------
    winner_names
        Candidates that passed the independent search checks.

    Returns
    -------
    tuple[str, str | None]
        The decision label and unique selected name if one exists.
    """
    if len(winner_names) == 1:
        return "selected", winner_names[0]
    if winner_names:
        return "ambiguous", None
    return "no_candidate", None


def _record(checks: list[dict[str, str]], check_id: str, status: str, detail: str = "") -> None:
    """Record."""
    checks.append({"id": check_id, "status": status, "detail": detail})


def _json_equal(first: Any, second: Any) -> bool:
    """Exact structural equality via canonical JSON encoding."""
    return json.dumps(first, sort_keys=True, ensure_ascii=True) == json.dumps(
        second, sort_keys=True, ensure_ascii=True
    )


def _valid_token_ids(value: Any) -> bool:
    """Return whether token ids is valid."""
    return type(value) is list and bool(value) and all(type(v) is int and v >= 0 for v in value)


def _entry_name(entry: Any) -> str | None:
    """Return the entry name."""
    if type(entry) is not dict:
        return None
    fmt = entry.get("format")
    name = fmt.get("name") if type(fmt) is dict else None
    return name if type(name) is str and name else None


def _entry_boundary(entry: dict[str, Any], top_level: list[int]) -> list[int] | None:
    """The boundary a search entry was measured with (per-candidate first).

    Mirrors ``experiments.budget_frontier``'s rule: an entry's own
    ``boundary_token_ids`` wins; older artifacts without the field fall
    back to the run-level boundary.
    """
    entry_boundary = entry.get("boundary_token_ids")
    if entry_boundary is None:
        return top_level
    return entry_boundary if _valid_token_ids(entry_boundary) else None


def _check_schema(data: Any, checks: list[dict[str, str]]) -> dict[str, Any] | None:
    """Minimal artifact contract. Returns the data on success, else None."""
    if type(data) is not dict:
        _record(checks, "schema", _FAILED, "results.json is not a JSON object")
        return None
    problems: list[str] = []
    if not supports_report_schema(data):
        problems.append("unsupported schema_version")
    # Type-guard before the frozenset membership test: an unhashable
    # decision (dict/list from parsed JSON) raised TypeError here
    # instead of recording a failed schema check (cycle 207,
    # wave-10 A-F1). Every sibling field is already type-guarded
    # first; decision was the only one relying on hashability.
    if type(data.get("decision")) is not str or data.get("decision") not in _KNOWN_DECISIONS:
        problems.append("decision not in known vocabulary")
    if type(data.get("search")) is not list:
        problems.append("search is not a list")
    selected = data.get("selected_candidate")
    if selected is not None and type(selected) is not str:
        problems.append("selected_candidate is not a string or null")
    max_new_tokens = data.get("max_new_tokens")
    if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 4096:
        problems.append("max_new_tokens is not an integer in 1..4096")
    if not _valid_token_ids(data.get("boundary_token_ids")):
        problems.append("boundary_token_ids is not a nonempty ID list")
    if type(data.get("failure_taxonomy")) is not dict:
        problems.append("failure_taxonomy missing")
    if "eos_token_ids" in data:
        # The producer records the full declared EOS set sorted and
        # unique, with eos_token_id as its primary (BH17-28); a
        # stored set that disagrees with the primary is forged or
        # corrupt, never a second opinion.
        eos_ids = data.get("eos_token_ids")
        eos_primary = data.get("eos_token_id")
        if (
            type(eos_ids) is not list
            or any(type(item) is not int or item < 0 for item in eos_ids)
            or eos_ids != sorted(set(eos_ids))
            or (eos_primary is None) != (eos_ids == [])
            or (type(eos_primary) is int and eos_primary not in eos_ids)
        ):
            problems.append("eos_token_ids is not the sorted declared EOS set")
    if "budget" in data and type(data["budget"]) is not dict:
        # A non-object budget previously passed schema silently
        # (invalid_forward_budget_field returns None off-shape);
        # the producer always writes an object (movement review
        # 2026-12-16).
        problems.append("budget is not an object")
    invalid_field = invalid_forward_budget_field(data.get("budget"))
    if invalid_field is not None:
        problems.append(f"invalid {invalid_field}")
    if problems:
        _record(checks, "schema", _FAILED, "; ".join(problems))
        return None
    _record(checks, "schema", _PASSED)
    return data


def _check_candidates_unique(data: dict[str, Any], checks: list[dict[str, str]]) -> None:
    """Check candidates unique."""
    names: list[str] = []
    for entry in data["search"]:
        name = _entry_name(entry)
        if name is None:
            _record(
                checks,
                "candidates_unique",
                _FAILED,
                "a search entry has no usable format.name",
            )
            return
        names.append(name)
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        _record(
            checks,
            "candidates_unique",
            _FAILED,
            "duplicate candidate names: " + ", ".join(_display_id(n) for n in duplicates),
        )
        return
    selected = data.get("selected_candidate")
    if selected is not None and selected not in names:
        _record(
            checks,
            "candidates_unique",
            _FAILED,
            "selected_candidate not among search candidates: " + _display_id(selected),
        )
        return
    _record(checks, "candidates_unique", _PASSED)


def _summary_inconsistency(entry: Any) -> str | None:
    """Return why one entry's summary is inconsistent, or None.

    A summary is bound to its ground records: the producing
    pipeline (experiments._summary over a core EvaluationReport)
    derives planned from planned_count, which construction pins
    at >= 1, attempted as len(observations), the pass counter as
    the count of observations passing exactly with a boundary,
    and aggregate_eligible as a genuine bool. A summary that
    disagrees with its own observations -- or claims a vacuous
    planned == 0 win -- is inconsistent on its face, whatever the
    selection replay would make of it (BH2B-03/06/07). When the
    observations were stripped there is nothing to bind against
    and only the intrinsic checks apply.
    """
    summary = entry.get("summary") if type(entry) is dict else None
    if type(summary) is not dict:
        return "an entry has no summary dict"
    planned = summary.get("planned")
    passes = summary.get("exact_and_boundary_passes")
    if type(planned) is not int or planned < 1:
        return "summary.planned is not a positive integer"
    if type(passes) is not int or not 0 <= passes <= planned:
        return "summary passes not in 0..planned"
    if "aggregate_eligible" in summary and type(summary["aggregate_eligible"]) is not bool:
        return "summary.aggregate_eligible is not a boolean"
    # Intrinsic identities the producer derives (wave 16,
    # BH16-16): rate is passes/planned exactly when the summary
    # is aggregate-eligible and None otherwise; token counters
    # are nonnegative exact ints. These recompute with the
    # observations stripped, so a forged headline rate or a
    # negative token count cannot verify.
    if "rate" in summary:
        rate = summary["rate"]
        if summary.get("aggregate_eligible") is True:
            if type(rate) not in (int, float) or rate != passes / planned:
                return "summary.rate does not equal passes/planned"
        elif rate is not None:
            return "summary.rate must be null when not aggregate-eligible"
    for counter in ("encoded_input_tokens", "retained_output_tokens"):
        if counter in summary and (type(summary[counter]) is not int or summary[counter] < 0):
            return f"summary.{counter} is not a nonnegative integer"
    observations = entry.get("observations")
    if type(observations) is list:
        if any(type(observation) is not dict for observation in observations):
            return "an observation is not a dict"
        attempted = summary.get("attempted")
        if type(attempted) is not int or attempted != len(observations):
            return "summary.attempted does not equal the observation count"
        counted = sum(
            1
            for observation in observations
            if observation.get("exact_match") is True and observation.get("boundary_found") is True
        )
        if passes != counted:
            return "summary passes do not match the observations"
        for counter, field in (
            ("encoded_input_tokens", "input_ids"),
            ("retained_output_tokens", "output_ids"),
        ):
            if (
                counter in summary
                and all(
                    isinstance(observation.get(field), (list, tuple))
                    for observation in observations
                )
                and summary[counter] != sum(len(observation[field]) for observation in observations)
            ):
                return f"summary.{counter} does not match the observations"
    if not valid_attempted_count(summary, planned, passes):
        return "summary.attempted is inconsistent with planned, pass or completion counts"
    return None


def _check_summaries_consistent(data: dict[str, Any], checks: list[dict[str, str]]) -> None:
    """Check summaries consistent."""
    for entry in data["search"]:
        problem = _summary_inconsistency(entry)
        if problem is not None:
            _record(checks, "summaries_consistent", _FAILED, problem)
            return
    held = data.get("held_out")
    if type(held) is dict and "summary" in held:
        problem = _summary_inconsistency(held)
        if problem is not None:
            _record(checks, "summaries_consistent", _FAILED, "held_out: " + problem)
            return
    _record(checks, "summaries_consistent", _PASSED)


def _replay_selection(data: dict[str, Any]) -> tuple[str, str | None, str]:
    """Re-derive (decision, selected_candidate, note) from stored summaries.

    The note explains the derivation path for the check detail; it is
    "cancel_unverifiable" when the stored decision is "cancelled" with no
    aborted search summary to explain it -- the cancel signal is not
    recorded in the artifact.
    """
    # Search-phase abort: the pipeline stops at the first candidate whose
    # report is not aggregate-eligible and records its status verbatim.
    # Non-dict entries (or entries without a dict summary) are fail-closed
    # as "malformed": verify never crashes on hostile input, it reports.
    for entry in data["search"]:
        if type(entry) is not dict or type(entry.get("summary")) is not dict:
            return "malformed", None, "search entry malformed"
        summary = entry["summary"]
        if summary.get("aggregate_eligible") is not True:
            status = summary.get("status")
            expected = status if type(status) is str else "failed"
            return expected, None, "search aborted at " + str(_entry_name(entry))
    winner_names = [
        name
        for entry in data["search"]
        if (name := _entry_name(entry)) is not None
        and entry["summary"].get("aggregate_eligible") is True
        and type(entry["summary"].get("planned")) is int
        and entry["summary"]["planned"] >= 1
        and entry["summary"].get("exact_and_boundary_passes") == entry["summary"].get("planned")
    ]
    if data.get("decision") == "cancelled":
        # All summaries are aggregate-eligible, so the cancel happened
        # after the search completed; the signal itself is not recorded.
        return "cancelled", None, "cancel_unverifiable"
    search_decision, winner = oracle_select_winner(winner_names)
    if search_decision != "selected" or winner is None:
        return search_decision, None, "search decision replayed"
    held = data.get("held_out")
    if type(held) is not dict:
        return "incomplete", winner, "held_out missing for selected candidate"
    held_summary = held.get("summary")
    if type(held_summary) is not dict:
        return "incomplete", winner, "held_out summary missing"
    if held_summary.get("aggregate_eligible") is not True:
        status = held_summary.get("status")
        expected = status if type(status) is str else "failed"
        return expected, winner, "held-out aborted"
    passes = held_summary.get("exact_and_boundary_passes")
    planned = held_summary.get("planned")
    if type(passes) is int and type(planned) is int and planned >= 1 and passes == planned:
        return "compatible_on_fixture_set", winner, "held-out passed"
    return "held_out_failed", winner, "held-out verdict replayed"


def _check_selection_decision(data: dict[str, Any], checks: list[dict[str, str]]) -> None:
    """Check selection decision."""
    expected_decision, expected_winner, note = _replay_selection(data)
    if note == "cancel_unverifiable":
        _record(
            checks,
            "selection_decision",
            _UNAVAILABLE,
            "cancel signal not recorded in results.json",
        )
        return
    stored_decision = data.get("decision")
    stored_winner = data.get("selected_candidate")
    if stored_decision == expected_decision and stored_winner == expected_winner:
        _record(checks, "selection_decision", _PASSED, note)
        return
    _record(
        checks,
        "selection_decision",
        _FAILED,
        "stored decision "
        + repr(stored_decision)
        + "/winner "
        + repr(stored_winner)
        + " but replay derives "
        + repr(expected_decision)
        + "/"
        + repr(expected_winner)
        + " ("
        + note
        + ")",
    )


def _check_selected_boundary(data: dict[str, Any], checks: list[dict[str, str]]) -> None:
    """Check selected boundary."""
    key = "selected_boundary_token_ids"
    selected = data.get("selected_candidate")
    stored = data.get(key)
    if selected is None:
        if stored is not None:
            _record(
                checks,
                "selected_boundary",
                _FAILED,
                key + " set without a selected candidate",
            )
            return
        _record(checks, "selected_boundary", _PASSED)
        return
    entry = next((e for e in data["search"] if _entry_name(e) == selected), None)
    if entry is None:
        _record(
            checks,
            "selected_boundary",
            _FAILED,
            "selected candidate has no search entry",
        )
        return
    expected = _entry_boundary(entry, data["boundary_token_ids"])
    if (
        expected is None
        or type(stored) is not list
        or not _valid_token_ids(stored)
        or list(stored) != list(expected)
    ):
        _record(
            checks,
            "selected_boundary",
            _FAILED,
            key + " does not match the selected candidate's boundary",
        )
        return
    _record(checks, "selected_boundary", _PASSED)


def _observations_present(entry: Any) -> bool:
    """Return the observations present."""
    observations = entry.get("observations") if type(entry) is dict else None
    return type(observations) is list and bool(observations)


def _check_budget_ledger(data: dict[str, Any], checks: list[dict[str, str]]) -> None:
    """Bind the recorded token-budget ledger to the stored observations.

    The producer derives ``actual_total_tokens`` and
    ``cells_executed`` by summing the stored observations on
    every return path, records an estimate exactly when a cap
    was set, and never lets actual spend exceed the preflight
    estimate. A ledger contradicting its own observations is
    internally inconsistent (movement review 2026-12-16: verify
    previously checked only the optional CPU receipts' internal
    consistency, so a tampered ledger verified ok). The CPU
    forward-work receipt, when present, must likewise account
    for the phases that stored observations.
    """
    budget = data.get("budget")
    if budget is None:
        _record(
            checks,
            "budget_ledger",
            _UNAVAILABLE,
            "artifact predates the token-budget ledger",
        )
        return
    if type(budget) is not dict:  # schema already failed; defensive
        _record(checks, "budget_ledger", _FAILED, "budget is not an object")
        return
    cap = budget.get("max_total_tokens")
    estimate = budget.get("estimated_total_tokens")
    actual = budget.get("actual_total_tokens")
    planned = budget.get("cells_planned")
    executed = budget.get("cells_executed")
    if (
        (cap is not None and (type(cap) is not int or cap < 1))
        or (estimate is not None and (type(estimate) is not int or estimate < 0))
        or (cap is None) != (estimate is None)
        or (cap is not None and estimate is not None and estimate > cap)
        or type(actual) is not int
        or actual < 0
        or type(planned) is not int
        or planned < 0
        or type(executed) is not int
        or executed < 0
        or executed > planned
        or budget.get("estimate_includes_held_out") is not True
        or (estimate is not None and actual > estimate)
    ):
        _record(checks, "budget_ledger", _FAILED, "budget ledger fields are inconsistent")
        return
    search_lists: list[Any] = []
    for entry in data["search"]:
        observations = entry.get("observations") if type(entry) is dict else None
        if type(observations) is not list:
            _record(
                checks,
                "budget_ledger",
                _UNAVAILABLE,
                "observations stripped; ledger cannot be recomputed",
            )
            return
        search_lists.append(observations)
    held = data.get("held_out")
    held_observations: list[Any] = []
    if type(held) is dict:
        if type(held.get("observations")) is not list:
            _record(
                checks,
                "budget_ledger",
                _UNAVAILABLE,
                "observations stripped; ledger cannot be recomputed",
            )
            return
        held_observations = held["observations"]
    recomputed_actual = 0
    recomputed_cells = 0
    for observations in [*search_lists, held_observations]:
        for obs in observations:
            if type(obs) is not dict:
                _record(checks, "budget_ledger", _FAILED, "an observation is not a dict")
                return
            input_ids = obs.get("input_ids")
            output_ids = obs.get("output_ids")
            if not isinstance(input_ids, (list, tuple)) or not isinstance(
                output_ids, (list, tuple)
            ):
                # Token streams stripped: the ledger still binds
                # to the summaries' intrinsic counters (wave 16,
                # BH16-16) -- actual spend is the sum of encoded
                # plus retained tokens, executed cells the sum
                # of attempted counts.
                summaries = [
                    entry.get("summary") for entry in data["search"] if type(entry) is dict
                ]
                if type(held) is dict:
                    summaries.append(held.get("summary"))
                dict_summaries = [s for s in summaries if type(s) is dict]
                if len(dict_summaries) == len(summaries) and all(
                    type(summary.get("encoded_input_tokens")) is int
                    and type(summary.get("retained_output_tokens")) is int
                    and type(summary.get("attempted")) is int
                    for summary in dict_summaries
                ):
                    bound_actual = sum(
                        summary["encoded_input_tokens"] + summary["retained_output_tokens"]
                        for summary in dict_summaries
                    )
                    bound_cells = sum(summary["attempted"] for summary in dict_summaries)
                    if bound_actual != actual or bound_cells != executed:
                        _record(
                            checks,
                            "budget_ledger",
                            _FAILED,
                            "ledger actuals disagree with the summary token counters",
                        )
                        return
                    _record(
                        checks,
                        "budget_ledger",
                        _PASSED,
                        "ledger bound to the summary token counters",
                    )
                    return
                _record(
                    checks,
                    "budget_ledger",
                    _UNAVAILABLE,
                    "token streams stripped; ledger cannot be recomputed",
                )
                return
            recomputed_actual += len(input_ids) + len(output_ids)
            recomputed_cells += 1
    if recomputed_actual != actual or recomputed_cells != executed:
        _record(
            checks,
            "budget_ledger",
            _FAILED,
            "ledger actuals disagree with the stored observations",
        )
        return
    work = budget.get("forward_work")
    if type(work) is dict:
        search_cells = sum(len(observations) for observations in search_lists)
        for phase, cells in (("search", search_cells), ("held_out", len(held_observations))):
            section = work.get(phase)
            submitted = (
                sum(row.get("submitted_calls", 0) for row in section.values())
                if type(section) is dict
                else 0
            )
            if cells > 0 and submitted == 0:
                _record(
                    checks,
                    "budget_ledger",
                    _FAILED,
                    f"forward_work records no {phase} work for stored observations",
                )
                return
    _record(checks, "budget_ledger", _PASSED, "ledger recomputed from the stored observations")


def _check_budget_frontier_replay(data: dict[str, Any], checks: list[dict[str, str]]) -> None:
    """Check budget frontier replay."""
    stored = data.get("budget_frontier")
    if stored is None:
        _record(
            checks,
            "budget_frontier_replay",
            _UNAVAILABLE,
            "artifact predates the token-budget frontier",
        )
        return
    if type(stored) is not dict:
        _record(checks, "budget_frontier_replay", _FAILED, "budget_frontier malformed")
        return
    if stored.get("available") is False:
        # The CLI's degrade-to-unavailable marker (successful payloads
        # carry no "available" key at all).
        detail = stored.get("detail")
        if type(detail) is str and detail:
            _record(checks, "budget_frontier_replay", _PASSED, "unavailable: " + detail)
        else:
            _record(checks, "budget_frontier_replay", _FAILED, "unavailable without a reason")
        return
    if any(not _observations_present(entry) for entry in data["search"]):
        _record(
            checks,
            "budget_frontier_replay",
            _UNAVAILABLE,
            "observations stripped; rerun with --include-evidence",
        )
        return
    try:
        from .experiments import budget_frontier

        recomputed = budget_frontier(
            data["search"],
            boundary=tuple(data["boundary_token_ids"]),
            max_new_tokens=data["max_new_tokens"],
            native_decision=data["decision"],
            native_winner=data.get("selected_candidate"),
        )
    except ValueError as exc:
        _record(checks, "budget_frontier_replay", _FAILED, "recompute failed: " + str(exc))
        return
    if _json_equal(recomputed, stored):
        _record(checks, "budget_frontier_replay", _PASSED, "exact replay match")
    else:
        _record(
            checks,
            "budget_frontier_replay",
            _FAILED,
            "recomputed frontier differs from the stored section",
        )


def _check_held_out_floor_replay(data: dict[str, Any], checks: list[dict[str, str]]) -> None:
    """Check held out floor replay."""
    stored = data.get("held_out_budget_floor")
    if stored is None:
        _record(
            checks,
            "held_out_floor_replay",
            _UNAVAILABLE,
            "artifact predates the held-out budget floor",
        )
        return
    if type(stored) is not dict:
        _record(checks, "held_out_floor_replay", _FAILED, "held_out_budget_floor malformed")
        return
    if stored.get("available") is False:
        # The CLI's degrade-to-unavailable marker (successful payloads
        # carry no "available" key at all).
        detail = stored.get("detail")
        if type(detail) is str and detail:
            _record(checks, "held_out_floor_replay", _PASSED, "unavailable: " + detail)
        else:
            _record(checks, "held_out_floor_replay", _FAILED, "unavailable without a reason")
        return
    held = data.get("held_out")
    observations = held.get("observations") if type(held) is dict else None
    if type(observations) is not list or not observations:
        _record(
            checks,
            "held_out_floor_replay",
            _UNAVAILABLE,
            "held-out observations stripped; rerun with --include-evidence",
        )
        return
    held_boundary = data.get("selected_boundary_token_ids") or data["boundary_token_ids"]
    if not _valid_token_ids(held_boundary):
        _record(checks, "held_out_floor_replay", _FAILED, "held-out boundary malformed")
        return
    try:
        from .experiments import held_out_budget_floor

        recomputed = held_out_budget_floor(
            observations,
            boundary=tuple(held_boundary),
            max_new_tokens=data["max_new_tokens"],
            native_verdict=data["decision"],
        )
    except ValueError as exc:
        _record(checks, "held_out_floor_replay", _FAILED, "recompute failed: " + str(exc))
        return
    if _json_equal(recomputed, stored):
        _record(checks, "held_out_floor_replay", _PASSED, "exact replay match")
    else:
        _record(
            checks,
            "held_out_floor_replay",
            _FAILED,
            "recomputed floor differs from the stored section",
        )


def _check_split_separation(data: dict[str, Any], checks: list[dict[str, str]]) -> None:
    """Check split separation."""
    if any(not _observations_present(entry) for entry in data["search"]):
        _record(
            checks,
            "split_separation",
            _UNAVAILABLE,
            "observations stripped; rerun with --include-evidence",
        )
        return
    # _observations_present already guaranteed a nonempty observations
    # list on a dict entry for every search entry (non-dict entries took
    # the unavailable branch above); observations themselves are still
    # fail-closed per element -- never AttributeError on hostile input.
    search_sets = []
    for entry in data["search"]:
        fixtures = set()
        for obs in entry["observations"]:
            fixtures.add(str(obs.get("fixture")) if type(obs) is dict else "")
        search_sets.append(fixtures)
    first = search_sets[0] if search_sets else set()
    if any(s != first for s in search_sets):
        _record(
            checks,
            "split_separation",
            _FAILED,
            "candidates were not evaluated on the same search fixtures",
        )
        return
    held = data.get("held_out")
    if type(held) is dict and _observations_present(held):
        held_ids = set()
        for obs in held["observations"]:
            held_ids.add(str(obs.get("fixture")) if type(obs) is dict else "")
        overlap = sorted(first & held_ids)
        if overlap:
            _record(
                checks,
                "split_separation",
                _FAILED,
                "held-out fixtures overlap search: "
                + ", ".join(_display_id(f) for f in overlap[:5]),
            )
            return
    _record(checks, "split_separation", _PASSED)


def verify_results(data: Any) -> dict[str, Any]:
    """Verify an experiment from its parsed results and retained evidence.

    Parameters
    ----------
    data
        Parsed ``results.json`` value. Malformed results receive a failed
        schema check, including inconsistent CPU forward receipts.

    Returns
    -------
    dict[str, Any]
        Verdict and individual checks with ``id``, ``status``, and ``detail``.
        A verdict of ``ok`` allows passed and unavailable checks. Any failed
        check produces the ``failed`` verdict.
    """
    checks: list[dict[str, str]] = []
    shaped = _check_schema(data, checks)
    if shaped is None:
        for check_id in (
            "candidates_unique",
            "summaries_consistent",
            "selection_decision",
            "selected_boundary",
            "budget_ledger",
            "budget_frontier_replay",
            "held_out_floor_replay",
            "split_separation",
        ):
            _record(checks, check_id, _UNAVAILABLE, "schema check failed")
        return {"verdict": "failed", "checks": checks}
    _check_candidates_unique(shaped, checks)
    _check_summaries_consistent(shaped, checks)
    _check_selection_decision(shaped, checks)
    _check_selected_boundary(shaped, checks)
    _check_budget_ledger(shaped, checks)
    _check_budget_frontier_replay(shaped, checks)
    _check_held_out_floor_replay(shaped, checks)
    _check_split_separation(shaped, checks)
    verdict = "ok" if all(c["status"] != _FAILED for c in checks) else "failed"
    return {"verdict": verdict, "checks": checks}


def _render_summary(report: dict[str, Any], label: str) -> str:
    """Render summary."""
    checks = report["checks"]
    passed = sum(1 for c in checks if c["status"] == _PASSED)
    failed = [c for c in checks if c["status"] == _FAILED]
    unavailable = [c for c in checks if c["status"] == _UNAVAILABLE]
    lines = [
        "verify: "
        + _display_id(label)
        + ": "
        + str(passed)
        + "/"
        + str(len(checks))
        + " checks passed"
        + (", " + str(len(unavailable)) + " unavailable" if unavailable else "")
        + ", verdict "
        + report["verdict"]
    ]
    for check in failed:
        detail = " (" + check["detail"] + ")" if check["detail"] else ""
        lines.append("FAILED: " + check["id"] + detail)
    for check in unavailable:
        detail = " (" + check["detail"] + ")" if check["detail"] else ""
        lines.append("unavailable: " + check["id"] + detail)
    return "\n".join(lines)


def _append_determinism_check(report: dict[str, Any], audit: dict[str, Any]) -> None:
    """Map a determinism audit onto verify's check vocabulary.

    ``diverged`` is ``failed``: the recorded outputs positively
    contradict the re-execution, which is verify's standing doctrine
    for a failed check. Every other non-deterministic outcome is
    ``unavailable`` -- the audit could not establish the claim either
    way; the JSON ``determinism`` section carries the full result.
    """
    checks = report["checks"]
    if not audit["available"]:
        _record(checks, "determinism_replay", _UNAVAILABLE, audit["detail"])
    elif audit["verdict"] == "deterministic":
        _record(
            checks,
            "determinism_replay",
            _PASSED,
            str(audit["n_reproduced"]) + " re-executed search cells reproduced token-identically",
        )
    elif audit["verdict"] == "diverged":
        _record(
            checks,
            "determinism_replay",
            _FAILED,
            str(audit["n_diverged"])
            + " of "
            + str(audit["n_attempted"])
            + " re-executed search cells diverged (backend-determinism "
            "finding; see the determinism section)",
        )
    else:
        detail = (
            "determinism not established: "
            + str(audit["n_error"])
            + " error cells, "
            + str(audit["n_skipped"])
            + " skipped cells"
        )
        if audit["search_incomplete"]:
            detail += ", search incomplete"
        _record(checks, "determinism_replay", _UNAVAILABLE, detail)
    report["determinism"] = audit
    report["verdict"] = "ok" if all(c["status"] != _FAILED for c in checks) else "failed"


def run_verify(
    args: argparse.Namespace,
    _parser: argparse.ArgumentParser,
    bundle_runner: Callable[[argparse.Namespace], int] | None = None,
) -> int:
    """Verify stored results or a sealed report bundle.

    Parameters
    ----------
    args
        Parsed verification command. A determinism audit replays search
        observations using the local checkpoint and recorded cache policy.
    _parser
        Root parser accepted for the common CLI handler signature.
    bundle_runner
        Sealed-bundle verifier supplied by the CLI (``pack`` composes
        this module's result verification, so the dispatch lives at
        the CLI layer; cycle 247, SCC break). ``--bundle`` without a
        runner fails closed.

    Returns
    -------
    int
        Zero when the applicable checks pass, two when a check fails,
        and one for invalid input or an operational failure. Writes JSON
        to stdout and the summary to stderr.
    """
    from .diffreports import load_results

    if args.bundle is not None and args.results is not None:
        print("verify: exactly one of results and --bundle", file=sys.stderr)
        return 1
    if args.determinism and args.bundle is not None:
        print("verify: --determinism cannot be combined with --bundle", file=sys.stderr)
        return 1
    if args.determinism and args.expect_digest is not None:
        print(
            "verify: --determinism cannot be combined with --expect-digest",
            file=sys.stderr,
        )
        return 1
    if args.model is not None and not args.determinism:
        print("verify: --model requires --determinism", file=sys.stderr)
        return 1
    # Replay parameters without --determinism must never be
    # silently ignored (wave 16, BH16-22), and the context cap
    # is range-checked before any backend construction.
    if not args.determinism and (args.device is not None or args.max_context is not None):
        print("verify: --device and --max-context require --determinism", file=sys.stderr)
        return 1
    if args.max_context is not None and not 1 <= args.max_context <= 32768:
        print("verify: --max-context must be between 1 and 32768", file=sys.stderr)
        return 1
    if args.bundle is not None:
        if bundle_runner is None:
            print("verify: bundle verification is unavailable", file=sys.stderr)
            return 1
        return bundle_runner(args)
    if args.expect_digest is not None:
        print("verify: --expect-digest requires --bundle", file=sys.stderr)
        return 1
    if args.determinism and args.results is None:
        print("verify: --determinism requires a results path", file=sys.stderr)
        return 1
    if args.determinism and args.model is None:
        print("verify: --determinism requires --model", file=sys.stderr)
        return 1
    if args.results is None:
        print("verify: exactly one of results and --bundle", file=sys.stderr)
        return 1
    try:
        data = load_results(args.results)
    except ValueError as exc:
        # Fixed error vocabulary from load_results; safe to show and never
        # a traceback.
        print(f"verify: {exc}", file=sys.stderr)
        return 1
    report = verify_results(data)
    if args.determinism:
        from .determinism import audit_determinism, precheck

        if precheck(data) is not None:
            # audit_determinism returns the unavailable report without
            # touching the backend when planning fails, so no
            # checkpoint is constructed (or loaded) for it.
            audit = audit_determinism(data, None)
        else:
            from .backends import LocalHFBackend

            request_cache = uses_request_cache(data.get("budget"))
            device = args.device if args.device is not None else "cpu"
            max_context = args.max_context if args.max_context is not None else 2048
            if request_cache and device != "cpu":
                print("verify: a request-cache replay requires --device cpu", file=sys.stderr)
                return 1
            cache_options: dict[str, Any] = {"request_cache": True} if request_cache else {}
            try:
                backend = LocalHFBackend(
                    args.model, device=device, max_context=max_context, **cache_options
                )
            except Exception:  # noqa: BLE001 -- fixed message, never a traceback
                print(
                    "verify: determinism audit unavailable: local backend could not be initialized",
                    file=sys.stderr,
                )
                return 1
            audit = audit_determinism(
                data,
                backend,
                replay={"device": device, "max_context": max_context},
            )
        _append_determinism_check(report, audit)
    junit_path = getattr(args, "junit", None)
    if junit_path is not None:
        from .diffreports_core import _checks_junit_suites, _render_junit, _write_junit

        suites = _checks_junit_suites(str(args.results), "verify", report["checks"])
        if not _write_junit(junit_path, _render_junit(suites)):
            # The verification itself succeeded, so its outputs still
            # print; the unwritable JUnit path is an operational
            # failure (exit 1) and no partial XML file is left behind.
            print(json.dumps(report, indent=2, ensure_ascii=True, sort_keys=True))
            print(_render_summary(report, str(args.results)), file=sys.stderr)
            print(f"verify: junit_unwritable ({junit_path})", file=sys.stderr)
            return 1
    print(json.dumps(report, indent=2, ensure_ascii=True, sort_keys=True))
    print(_render_summary(report, str(args.results)), file=sys.stderr)
    return 0 if report["verdict"] == "ok" else 2


def _expect_digest_type(value: str) -> str:
    """Expect digest type."""
    if re.fullmatch(r"[0-9a-f]{64}", value or "") is None:
        raise argparse.ArgumentTypeError("expect-digest must be 64 lowercase hex characters")
    return value


def build_verify_parser(sub: Any) -> None:
    """Register the ``verify`` subcommand (called from cli.build_parser).

    Parameters
    ----------
    sub
        CLI subparser registry.

    Returns
    -------
    None
        No value. Registers the verify command and its arguments.
    """
    verify_cmd = sub.add_parser(
        "verify",
        help="Independently re-derive an experiment's recorded decision and diagnostics. "
        "Monday morning, a user asks 'is this result self-consistent and was "
        "it edited since packing' — verify answers the first, and "
        "--bundle answers the second",
        allow_abbrev=False,
        epilog=(
            "Exit codes: 0 when the report (or bundle, with --bundle) "
            "verifies; 2 when it does not; 1 on input failure. Output: "
            "the verdict as JSON on stdout. --junit also writes a JUnit "
            "XML report of the checks."
        ),
    )
    verify_cmd.add_argument(
        "results",
        type=Path,
        nargs="?",
        default=None,
        help="Report directory (containing results.json) or results.json path",
    )
    verify_cmd.add_argument(
        "--bundle",
        type=Path,
        default=None,
        help="Sealed bundle to verify (exactly one of results and --bundle)",
    )
    verify_cmd.add_argument(
        "--expect-digest",
        type=_expect_digest_type,
        default=None,
        help="64-char hex bundle digest obtained through an independent "
        "channel (only with --bundle)",
    )
    verify_cmd.add_argument(
        "--determinism",
        action="store_true",
        help="Re-execute the recorded search observations against a local "
        "checkpoint and audit token-exact reproduction. Monday morning, a "
        "reviewer asks 'prove the backend actually generated those tokens "
        "deterministically' — this answers with a certificate or a "
        "per-cell divergence table (requires a results path and --model)",
    )
    verify_cmd.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Local checkpoint for --determinism (requires --determinism)",
    )
    verify_cmd.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        # None default so an explicit value without
        # --determinism is an error, never silently ignored
        # (wave 16, BH16-22); resolved at the replay site.
        default=None,
        help="Replay device for --determinism (default cpu)",
    )
    verify_cmd.add_argument(
        "--max-context",
        type=int,
        default=None,
        help="Replay context limit for --determinism (default 2048)",
    )
    verify_cmd.add_argument(
        "--junit",
        type=Path,
        default=None,
        metavar="PATH",
        help="Also write a JUnit XML report of the verification checks to PATH",
    )
