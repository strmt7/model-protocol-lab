"""Cycle 28: docstring-contract regression tests for diffreports.py.

Cycle 27's differential verification found no functional bug, but it did
find two docstrings whose claims did not match the (pinned, unchanged)
code behavior. The docstrings were corrected in cycle 28; these tests pin
the code behavior so a future doc edit cannot quietly lie again:

1. Duplicate candidate names in "search" (contract changed in
   cycle 249, BH17-16): the name degrades to an "unknown" verdict
   and contributes no per-fixture evidence -- two entries under
   one name are contradictory records, and the earlier
   first-wins-verdict/last-wins-evidence split let one report
   produce a regression verdict and fixture improvements from
   the same entries.
2. Fixture-set drift gating is a single any-stage flag per side: one side
   carrying only search evidence and the other only held-out evidence
   still emits ``fixtures:search``/``fixtures:held_out`` drift entries and
   "absent" fixture diffs on the empty stages.

All tests run against the implementation (no oracle here); the goal is
the doc <-> behavior contract, not the behavior itself.
"""

from __future__ import annotations

import unittest
from typing import Any

from model_protocol_lab import diffreports


def _summary(planned: int, passes: int) -> dict[str, Any]:
    """Summary."""
    return {
        "planned": planned,
        "exact_and_boundary_passes": passes,
        "aggregate_eligible": True,
    }


class EvidenceDuplicateNameContractTests(unittest.TestCase):
    """Duplicate names: verdict unknown, evidence excluded (BH17-16)."""

    @staticmethod
    def _dup_run() -> dict[str, Any]:
        """Dup run."""
        first = {
            "format": {"name": "dup"},
            "summary": _summary(1, 1),
            "observations": [{"fixture": "f1", "exact_match": True, "boundary_found": True}],
        }
        second = {
            "format": {"name": "dup"},
            "summary": _summary(1, 0),
            "observations": [
                {"fixture": "f1", "exact_match": False, "boundary_found": True},
                {"fixture": "f2", "exact_match": True, "boundary_found": True},
            ],
        }
        return {
            "decision": "s",
            "search": [first, second],
            "selected_candidate": None,
            "held_out": None,
        }

    def test_verdicts_degrade_to_unknown(self) -> None:
        """A duplicated name's verdict is unknown, planned None."""
        verdicts, planned = diffreports._search_verdicts(self._dup_run())
        self.assertEqual(verdicts, {"dup": "unknown"})
        self.assertEqual(planned, {"dup": None})

    def test_evidence_excluded(self) -> None:
        """The evidence map carries nothing for a duplicated name."""
        evidence, _, present = diffreports._stage_evidence(self._dup_run(), "search")
        self.assertFalse(present)
        self.assertEqual(evidence, {})

    def test_later_entry_without_usable_evidence_still_excluded(self) -> None:
        """A later duplicate with no usable observations still
        excludes the name: the contradiction is the duplication
        itself, not the second entry's evidence.
        """
        run = {
            "decision": "s",
            "search": [
                {
                    "format": {"name": "dup"},
                    "summary": _summary(1, 1),
                    "observations": [
                        {"fixture": "f1", "exact_match": True, "boundary_found": True}
                    ],
                },
                {
                    "format": {"name": "dup"},
                    "summary": _summary(1, 0),
                    # observations present but malformed -> no usable outcomes
                    "observations": [{"fixture": "f1"}],
                },
            ],
            "selected_candidate": None,
            "held_out": None,
        }
        evidence, _, present = diffreports._stage_evidence(run, "search")
        self.assertFalse(present)
        self.assertEqual(evidence, {})


class FixtureSetDriftGatingContractTests(unittest.TestCase):
    """Any-stage evidence gating: per-stage entries fire on empty stages."""

    @staticmethod
    def _search_evidence_only() -> dict[str, Any]:
        """Search evidence only."""
        return {
            "decision": "s",
            "search": [
                {
                    "format": {"name": "a"},
                    "summary": _summary(1, 1),
                    "observations": [
                        {
                            "fixture": "f1",
                            "exact_match": True,
                            "boundary_found": True,
                        }
                    ],
                }
            ],
            "selected_candidate": None,
            "held_out": None,
        }

    @staticmethod
    def _held_out_evidence_only() -> dict[str, Any]:
        """Held out evidence only."""
        return {
            "decision": "s",
            "search": [
                {
                    "format": {"name": "a"},
                    "summary": _summary(1, 1),
                    # no observations -> no usable evidence on the search stage
                }
            ],
            "selected_candidate": "a",
            "held_out": {
                "observations": [{"fixture": "f9", "exact_match": True, "boundary_found": True}]
            },
        }

    def test_fixture_set_drift_fires_per_stage(self) -> None:
        """Both stages emit drift entries even though each side has only one."""
        diff = diffreports.diff_reports(
            self._search_evidence_only(), self._held_out_evidence_only()
        )
        fields = {
            e["field"]: (e["old"], e["new"])
            for e in diff["config_drift"]
            if e["field"].startswith("fixtures:")
        }
        # old: search [f1], held_out []; new: search [], held_out [f9]
        self.assertEqual(
            fields,
            {
                "fixtures:search": (["f1"], []),
                "fixtures:held_out": ([], ["f9"]),
            },
        )

    def test_absent_diffs_on_empty_stages(self) -> None:
        """Missing-side fixtures appear as "absent" diffs on both stages."""
        diff = diffreports.diff_reports(
            self._search_evidence_only(), self._held_out_evidence_only()
        )
        cells = {(d["stage"], d["fixture"]): (d["old"], d["new"]) for d in diff["fixture_diffs"]}
        self.assertEqual(cells[("search", "f1")], ("pass", "absent"))
        self.assertEqual(cells[("held_out", "f9")], ("absent", "pass"))


if __name__ == "__main__":
    unittest.main()
