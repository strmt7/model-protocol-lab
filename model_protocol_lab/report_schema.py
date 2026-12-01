"""Shared structural checks for stored experiment reports."""

from collections.abc import Mapping
from typing import Any


def supports_report_schema(report: Mapping[str, Any]) -> bool:
    """Accept unstamped legacy reports and the explicitly supported version."""
    version = report.get("schema_version", 1)
    return type(version) is int and version == 1


def valid_attempted_count(summary: Mapping[str, Any], planned: int, passes: int) -> bool:
    """Check declared counts even when the report omits raw observations."""
    if "attempted" not in summary:
        return True
    attempted = summary["attempted"]
    return (
        type(attempted) is int
        and passes <= attempted <= planned
        and (summary.get("aggregate_eligible") is not True or attempted == planned)
    )
