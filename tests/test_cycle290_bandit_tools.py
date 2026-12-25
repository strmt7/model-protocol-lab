"""Cycle 290 bandit-over-tools regression plants.

Spec: the two B607 partial-path git call sites now resolve git to
an absolute path against the child environment and fail closed
when it is absent, so a hostile PATH entry cannot substitute the
executable. These tests pin both halves for both tools.
"""

from __future__ import annotations

import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import coverage_gate, diff_coverage_gate, local_ci


class DiffCoverageGitResolutionTests(unittest.TestCase):
    """diff gate git (shared coverage_gate.git_bytes) resolves absolute or refuses."""

    def test_missing_git_fails_closed(self) -> None:
        """Purpose: no git on the child PATH is a named refusal
        Inputs: shutil.which patched to None
        Outputs: ValueError naming the missing executable.
        """
        with (
            patch.object(coverage_gate.shutil, "which", return_value=None),
            self.assertRaisesRegex(ValueError, "git executable not found"),
        ):
            diff_coverage_gate._git(Path("."), "rev-parse", "HEAD")

    def test_argv0_is_the_resolved_absolute_path(self) -> None:
        """Purpose: the child starts from the resolved absolute git
        Inputs: which returns /usr/bin/git; subprocess.run captured
        Outputs: argv[0] is /usr/bin/git, never the bare name.
        """
        completed = subprocess.CompletedProcess([], 0, stdout=b"abc\n", stderr=b"")
        with (
            patch.object(coverage_gate.shutil, "which", return_value="/usr/bin/git"),
            patch.object(coverage_gate.subprocess, "run", return_value=completed) as run,
        ):
            self.assertEqual(diff_coverage_gate._git(Path("repo"), "rev-parse"), "abc\n")
        self.assertEqual(run.call_args.args[0][0], "/usr/bin/git")


class LocalCiGitResolutionTests(unittest.TestCase):
    """local_ci._git resolves git absolute or refuses."""

    def test_missing_git_fails_closed(self) -> None:
        """Purpose: no git on the child PATH is a named refusal
        Inputs: shutil.which patched to None
        Outputs: SourceError naming the missing executable.
        """
        with (
            patch.object(local_ci.shutil, "which", return_value=None),
            self.assertRaisesRegex(local_ci.SourceError, "git executable not found"),
        ):
            local_ci._git(Path("."), "rev-parse", "HEAD")

    def test_argv0_is_the_resolved_absolute_path(self) -> None:
        """Purpose: the child starts from the resolved absolute git
        Inputs: which returns /usr/bin/git; subprocess.run captured
        Outputs: argv[0] is /usr/bin/git, never the bare name.
        """
        completed = subprocess.CompletedProcess([], 0, stdout="abc\n", stderr="")
        with (
            patch.object(local_ci.shutil, "which", return_value="/usr/bin/git"),
            patch.object(local_ci.subprocess, "run", return_value=completed) as run,
        ):
            self.assertEqual(local_ci._git(Path("repo"), "rev-parse"), "abc")
        self.assertEqual(run.call_args.args[0][0], "/usr/bin/git")


if __name__ == "__main__":
    unittest.main()
