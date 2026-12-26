"""Cycle 289 mypy-over-tools regression plants.

Spec: wiring strict mypy over ``tools/`` must not change tool
behaviour. These tests pin the behaviour-touching narrowings the
type fixes introduced (numeric score validation, advisory-id
collection, rootless junit refusal, the POSIX-only kill-group
branch, and the ``_first`` glob contract) so a future annotation
edit cannot silently widen or narrow what the tools accept.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import (
    cocoindex_agent_search,
    local_ci,
    local_ci_checks,
    release_build,
    sdist_scope,
)


def _hits(score: object) -> str:
    """One-row CocoIndex response carrying the given score value."""
    return json.dumps(
        {
            "success": True,
            "results": [
                {
                    "file_path": "tools/local_ci.py",
                    "start_line": 1,
                    "end_line": 2,
                    "score": score,
                    "content": "excerpt",
                }
            ],
        }
    )


class ScoreNarrowingTests(unittest.TestCase):
    """The isinstance score narrowing preserves bool/overflow rejection."""

    def test_numeric_score_accepted_as_float(self) -> None:
        """Purpose: an int score still validates and records as float
        Inputs: one hit with score 1
        Outputs: the distinct row carries 1.0 (BH20-30 bounds scores to [-1, 1]).
        """
        rows = cocoindex_agent_search._validated_hits(
            _hits(1), {"tools/local_ci.py": ("excerpt", "second")}, fetch=4, limit=4
        )
        self.assertEqual(rows[0][3], 1.0)

    def test_bool_score_rejected(self) -> None:
        """Purpose: bool is not a score even though isinstance(bool, int)
        Inputs: one hit with score true
        Outputs: RuntimeError, as before the narrowing change.
        """
        with self.assertRaises(RuntimeError):
            cocoindex_agent_search._validated_hits(
                _hits(True), {"tools/local_ci.py": ("excerpt", "second")}, fetch=4, limit=4
            )

    def test_huge_int_score_rejected_not_overflow(self) -> None:
        """Purpose: an int too large for float fails closed
        Inputs: one hit with score 10**400
        Outputs: RuntimeError, never a bare OverflowError.
        """
        with self.assertRaises(RuntimeError):
            cocoindex_agent_search._validated_hits(
                _hits(10**400), {"tools/local_ci.py": ("excerpt", "second")}, fetch=4, limit=4
            )


class AdvisoryIdTests(unittest.TestCase):
    """Advisory ids are collected as proven strings only."""

    def _raw(self, vulns: object) -> bytes:
        return json.dumps(
            {"dependencies": [{"name": "demo", "version": "1.0", "vulns": vulns}]}
        ).encode()

    def test_sorted_string_ids_recorded(self) -> None:
        """Purpose: well-formed advisory ids sort into the finding
        Inputs: two vuln entries with string ids
        Outputs: one finding with both ids sorted.
        """
        findings = local_ci_checks.audit_findings(
            self._raw([{"id": "GHSA-b"}, {"id": "GHSA-a"}]), {("demo", "1.0")}
        )
        self.assertEqual(findings[0]["advisories"], ["GHSA-a", "GHSA-b"])

    def test_non_string_id_rejected(self) -> None:
        """Purpose: a non-string advisory id is malformed evidence
        Inputs: one vuln entry with a numeric id
        Outputs: EvidenceError.
        """
        with self.assertRaises(local_ci_checks.EvidenceError):
            local_ci_checks.audit_findings(self._raw([{"id": 7}]), {("demo", "1.0")})

    def test_non_object_vuln_rejected(self) -> None:
        """Purpose: a non-object vuln entry is malformed evidence
        Inputs: one vuln entry that is a bare string
        Outputs: EvidenceError (the old length check caught this too).
        """
        with self.assertRaises(local_ci_checks.EvidenceError):
            local_ci_checks.audit_findings(self._raw(["GHSA-a"]), {("demo", "1.0")})


class RootlessJunitTests(unittest.TestCase):
    """A junit record with no root element is unreadable evidence."""

    def test_rootless_record_refused(self) -> None:
        """Purpose: getroot() returning None fails closed
        Inputs: an empty junit file
        Outputs: ScopeFailure naming the unreadable record.
        """
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "junit.xml"
            path.write_bytes(b"")
            with self.assertRaises(sdist_scope.ScopeFailure):
                sdist_scope._verify_executed(path, ["tests.test_demo"])


class KillGroupPlatformTests(unittest.TestCase):
    """Process-group cleanup states its POSIX-only surface."""

    def test_win32_branch_reports_no_leftovers(self) -> None:
        """Purpose: on win32 the helper returns False without killpg
        Inputs: sys.platform patched to win32
        Outputs: False, and os.killpg is never consulted.
        """
        with patch.object(sys, "platform", "win32"):
            self.assertFalse(local_ci._kill_group(12345))


class FirstContractTests(unittest.TestCase):
    """_first takes a glob iterable of Path and demands exactly one."""

    def test_single_match_returned(self) -> None:
        """Purpose: the sole glob match is returned
        Inputs: a one-element generator of Path
        Outputs: that path.
        """
        self.assertEqual(
            release_build._first(iter([Path("dist/demo.whl")]), "wheel"),
            Path("dist/demo.whl"),
        )

    def test_zero_and_multiple_matches_refused(self) -> None:
        """Purpose: zero or multiple matches fail by name
        Inputs: empty and two-element iterables
        Outputs: SystemExit naming the artifact label.
        """
        with self.assertRaises(SystemExit):
            release_build._first(iter([]), "wheel")
        with self.assertRaises(SystemExit):
            release_build._first(iter([Path("a.whl"), Path("b.whl")]), "wheel")


if __name__ == "__main__":
    unittest.main()
