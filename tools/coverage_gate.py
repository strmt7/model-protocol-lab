#!/usr/bin/env python3
"""Check the exact combined statement and branch coverage against 95%."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING or __package__:
    from .json_input import decode_json
else:
    from json_input import decode_json

MINIMUM = 95


@dataclass(frozen=True)
class CoverageTotals:
    """Integer counts from a branch-enabled coverage.py JSON report."""

    covered_lines: int
    num_statements: int
    covered_branches: int
    num_branches: int

    @classmethod
    def from_report(cls, raw: bytes) -> CoverageTotals:
        """Read and validate the statement and branch denominators."""
        report = decode_json(raw)
        if not isinstance(report, dict):
            raise ValueError("coverage report must be a JSON object")
        meta = report.get("meta")
        if not isinstance(meta, dict) or meta.get("branch_coverage") is not True:
            raise ValueError("coverage JSON does not contain branch coverage")
        totals = report.get("totals")
        if not isinstance(totals, dict):
            raise ValueError("coverage JSON has no totals")
        keys = ("covered_lines", "num_statements", "covered_branches", "num_branches")
        counts = []
        for key in keys:
            value = totals.get(key)
            if type(value) is not int:
                raise ValueError("coverage counts must be integers")
            counts.append(value)
        lines, statements, covered_branches, branches = counts
        if not (0 <= lines <= statements and 0 <= covered_branches <= branches):
            raise ValueError("coverage counts disagree with their denominators")
        if not statements or not branches:
            raise ValueError("coverage needs positive statement and branch denominators")
        files = report.get("files")
        if not isinstance(files, dict) or not files:
            raise ValueError("coverage JSON has no per-file evidence")
        recomputed = [0, 0, 0, 0]
        for path, record in files.items():
            if not isinstance(path, str) or not path or not isinstance(record, dict):
                raise ValueError("coverage per-file evidence is malformed")
            line_sets = []
            for key in ("executed_lines", "missing_lines"):
                value = record.get(key)
                if (
                    not isinstance(value, list)
                    or any(type(item) is not int or item <= 0 for item in value)
                    or len(set(value)) != len(value)
                ):
                    raise ValueError(f"coverage {key} for {path} is malformed")
                line_sets.append(set(value))
            if line_sets[0] & line_sets[1]:
                raise ValueError(f"coverage lines for {path} are both executed and missing")
            arc_sets = []
            for key in ("executed_branches", "missing_branches"):
                value = record.get(key)
                arcs = set()
                if not isinstance(value, list):
                    raise ValueError(f"coverage {key} for {path} is malformed")
                for item in value:
                    if (
                        not isinstance(item, list)
                        or len(item) != 2
                        or type(item[0]) is not int
                        or type(item[1]) is not int
                        or item[0] <= 0
                        or item[1] == 0
                    ):
                        raise ValueError(f"coverage {key} for {path} is malformed")
                    arcs.add((item[0], item[1]))
                if len(arcs) != len(value):
                    raise ValueError(f"coverage {key} for {path} contains duplicates")
                arc_sets.append(arcs)
            if arc_sets[0] & arc_sets[1]:
                raise ValueError(f"coverage branches for {path} are both executed and missing")
            summary = record.get("summary")
            if summary is not None:
                if not isinstance(summary, dict):
                    raise ValueError(f"coverage summary for {path} is malformed")
                expected_summary = {
                    "covered_lines": len(line_sets[0]),
                    "num_statements": len(line_sets[0]) + len(line_sets[1]),
                    "covered_branches": len(arc_sets[0]),
                    "num_branches": len(arc_sets[0]) + len(arc_sets[1]),
                }
                if any(summary.get(key) != value for key, value in expected_summary.items()):
                    raise ValueError(f"coverage summary for {path} disagrees with its evidence")
            recomputed[0] += len(line_sets[0])
            recomputed[1] += len(line_sets[0]) + len(line_sets[1])
            recomputed[2] += len(arc_sets[0])
            recomputed[3] += len(arc_sets[0]) + len(arc_sets[1])
        if recomputed != counts:
            raise ValueError("coverage totals disagree with per-file evidence")
        return cls(lines, statements, covered_branches, branches)

    @property
    def covered(self) -> int:
        return self.covered_lines + self.covered_branches

    @property
    def total(self) -> int:
        return self.num_statements + self.num_branches

    @property
    def passes(self) -> bool:
        return 100 * self.covered >= MINIMUM * self.total


def main(argv: list[str] | None = None) -> int:
    """Report the measured ratio and return its exact gate result.

    Parameters
    ----------
    argv
        Command-line arguments, or None to read the process arguments.

    Returns
    -------
    int
        Zero when the exact coverage ratio meets the minimum, one when it falls short,
        or two when evidence is unreadable or invalid.

    Raises
    ------
    SystemExit
        Argparse handles help or a usage error.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="coverage.py JSON report")
    args = parser.parse_args(argv)
    try:
        totals = CoverageTotals.from_report(args.report.read_bytes())
    except (OSError, ValueError, RecursionError) as error:
        print(f"Coverage evidence error: {error}", file=sys.stderr)
        return 2
    result = "passed" if totals.passes else "failed"
    print(f"Exact {MINIMUM}% coverage gate {result} ({totals.covered}/{totals.total} covered)")
    return 0 if totals.passes else 1


if __name__ == "__main__":
    raise SystemExit(main())
