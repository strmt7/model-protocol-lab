"""Cycle 99: DEVELOPMENT_PLAN.md currency regression test.

The plan was written when the lab was a proposal; its opening framed the
project as unimplemented. A 2026-10-16 status note now records that it has
been substantially implemented (v0.1.0). Cycle 287 strengthened the
note into an explicit historical-record banner with a pointer to current
state. This test pins the banner so future edits cannot silently drop it
and reintroduce the stale framing.

The plan is a pinned historical snapshot: the November 30 - December 5
movement rewrote it (886 -> 192 lines) and rewrote this test to pin the
rewrite; the movement review restored the snapshot bytes and these pins.
The routing assertions keep the live status plan's deep links into the
snapshot's numbered sections resolvable.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


class DevelopmentPlanCurrencyTests(unittest.TestCase):
    """Development plan currency tests."""

    def test_status_note_present(self):
        """Test status note present."""
        text = (REPO_ROOT / "DEVELOPMENT_PLAN.md").read_text(encoding="utf-8")
        self.assertIn("Historical design record (status note updated 2026-12-24, cycle 287)", text)

    def test_status_note_records_implementation(self):
        """Test status note records implementation."""
        text = (REPO_ROOT / "DEVELOPMENT_PLAN.md").read_text(encoding="utf-8")
        # The banner must state the proposal phase is over and route
        # current-state readers to the live status plan.
        self.assertIn("not as a description of", text)
        self.assertIn("docs/STATUS_AND_IMPLEMENTATION_PLAN.md", text)
        self.assertIn("RELEASE_READINESS_0.1.0.md", text)

    def test_no_bare_proposed_framing_in_first_paragraph(self):
        """The first content paragraph must not present the tool as
        merely proposed without the status-note qualification above it.
        """
        text = (REPO_ROOT / "DEVELOPMENT_PLAN.md").read_text(encoding="utf-8")
        # Status note must come before the historical "proposed" paragraph.
        note_pos = text.find("Historical design record (status note updated 2026-12-24, cycle 287)")
        proposed_pos = text.find("is a proposed local tool")
        self.assertGreaterEqual(note_pos, 0)
        self.assertGreaterEqual(proposed_pos, 0)
        self.assertLess(note_pos, proposed_pos)

    def test_status_plan_deep_links_resolve(self):
        """Every DEVELOPMENT_PLAN.md anchor the live status plan
        links to names a heading that exists in the snapshot."""
        plan = (REPO_ROOT / "DEVELOPMENT_PLAN.md").read_text(encoding="utf-8")
        status = (REPO_ROOT / "docs" / "STATUS_AND_IMPLEMENTATION_PLAN.md").read_text(
            encoding="utf-8"
        )
        anchors = set(re.findall(r"DEVELOPMENT_PLAN\.md#([a-z0-9-]+)", status))
        self.assertTrue(anchors, "status plan links no plan sections")
        headings = {
            re.sub(r"[^a-z0-9]+", "-", line.lstrip("# ").lower()).strip("-")
            for line in plan.splitlines()
            if line.startswith("#")
        }
        for anchor in anchors:
            self.assertIn(anchor, headings, f"status plan anchor #{anchor} has no heading")


if __name__ == "__main__":
    unittest.main()
