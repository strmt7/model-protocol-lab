"""Shared structural checks for stored experiment reports."""

from collections.abc import Mapping
from typing import Any, Literal

FORWARD_WORK_SCHEMA = "model-protocol-lab.forward-work.v1"
FORWARD_WORK_SCOPE = "primary_cpu_backend"
FORWARD_PHASES = frozenset({"search", "held_out", "diagnostics"})
_FORWARD_KINDS = frozenset(
    {"prefill", "context_rebuild", "batch_prefill", "batch_context_rebuild", "healing", "scoring"}
)
_FORWARD_COUNTS = frozenset(
    {"submitted_calls", "submitted_positions", "returned_calls", "returned_positions"}
)


def valid_forward_work(work: Any) -> bool:
    """Return whether ``work`` is a consistent primary CPU counter receipt.

    Each invocation phase contains operation counts for submitted and returned
    calls and positions. The receipt must identify the supported schema and
    account for any forward that was submitted and did not return.
    """
    if (
        type(work) is not dict
        or work.keys() != FORWARD_PHASES | {"schema", "scope"}
        or type(work["schema"]) is not str
        or work["schema"] != FORWARD_WORK_SCHEMA
        or type(work["scope"]) is not str
        or work["scope"] != FORWARD_WORK_SCOPE
    ):
        return False
    for phase in FORWARD_PHASES:
        section = work[phase]
        if type(section) is not dict or not section.keys() <= _FORWARD_KINDS:
            return False
        for counts in section.values():
            if (
                type(counts) is not dict
                or counts.keys() != _FORWARD_COUNTS
                or any(type(value) is not int or value < 0 for value in counts.values())
            ):
                return False
            sent, returned = counts["submitted_calls"], counts["returned_calls"]
            sent_positions, returned_positions = (
                counts["submitted_positions"],
                counts["returned_positions"],
            )
            if (
                sent == 0
                or returned > sent
                or returned_positions < returned
                or sent_positions - returned_positions < sent - returned
                or (returned == 0 and returned_positions != 0)
                or (returned == sent and returned_positions != sent_positions)
            ):
                return False
    return True


def valid_forward_position_caps(caps: Any, work: Any) -> bool:
    """Return whether the recorded caps agree with submitted forward work.

    Parameters
    ----------
    caps
        Report object containing per-phase limits, submitted positions, and
        request-refusal counts.
    work
        Report object containing the primary CPU backend's phase counters.

    Returns
    -------
    bool
        True when all capped phases match ``work`` and fit their limits.
        Malformed, empty, or inconsistent cap receipts return False.
    """
    if type(caps) is not dict or not caps or not caps.keys() <= FORWARD_PHASES:
        return False
    if not valid_forward_work(work):
        return False
    for phase, receipt in caps.items():
        if (
            type(receipt) is not dict
            or receipt.keys() != {"limit", "submitted_positions", "refused_requests"}
            or any(type(value) is not int or value < 0 for value in receipt.values())
        ):
            return False
        submitted = sum(row["submitted_positions"] for row in work[phase].values())
        if receipt["submitted_positions"] != submitted or submitted > receipt["limit"]:
            return False
    return True


def invalid_forward_budget_field(
    budget: Any,
) -> Literal["forward_work", "forward_position_caps"] | None:
    """Return the first invalid CPU receipt field in ``budget``, if present."""
    if type(budget) is not dict:
        return None
    if "forward_work" in budget and not valid_forward_work(budget["forward_work"]):
        return "forward_work"
    if "forward_position_caps" in budget and not valid_forward_position_caps(
        budget["forward_position_caps"], budget.get("forward_work")
    ):
        return "forward_position_caps"
    return None


def supports_report_schema(report: Mapping[str, Any]) -> bool:
    """Return whether ``report`` is unstamped or declares integer schema version 1."""
    version = report.get("schema_version", 1)
    return type(version) is int and version == 1


def valid_attempted_count(summary: Mapping[str, Any], planned: int, passes: int) -> bool:
    """Check the summary's optional attempted count against planned and passed cells.

    Parameters
    ----------
    summary
        Result summary with optional ``attempted`` and ``aggregate_eligible`` fields.
    planned
        Number of fixtures in the evaluation plan.
    passes
        Number of fixtures meeting the relevant success criterion.

    Returns
    -------
    bool
        True for legacy summaries or counts between ``passes`` and ``planned``.
        An aggregate-eligible summary must show every planned fixture attempted.
    """
    if "attempted" not in summary:
        return True
    attempted = summary["attempted"]
    return (
        type(attempted) is int
        and passes <= attempted <= planned
        and (summary.get("aggregate_eligible") is not True or attempted == planned)
    )
