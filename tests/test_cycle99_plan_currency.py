"""Require the development plan to route readers to live and historical evidence."""

from __future__ import annotations

import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


class DevelopmentPlanCurrencyTests(unittest.TestCase):
    """Development plan currency tests."""

    def test_current_and_historical_records_are_explicit(self) -> None:
        """Keep both the active status link and immutable archived proposal."""
        text = (REPO_ROOT / "DEVELOPMENT_PLAN.md").read_text(encoding="utf-8")
        self.assertIn("(docs/STATUS_AND_IMPLEMENTATION_PLAN.md)", text)
        self.assertRegex(text, r"blob/[0-9a-f]{40}/DEVELOPMENT_PLAN\.md\)")

    def test_readiness_evidence_has_a_release_home(self) -> None:
        """Keep links to the baseline and live release verification procedure."""
        text = (REPO_ROOT / "DEVELOPMENT_PLAN.md").read_text(encoding="utf-8")
        self.assertIn("(docs/RELEASE_READINESS_0.1.0.md)", text)
        self.assertIn("(docs/STABLE_RELEASE_LEDGER.md)", text)

    def test_opening_describes_the_implemented_workflow(self) -> None:
        """Introduce the current tool and keep proposal framing in the archive."""
        text = (REPO_ROOT / "DEVELOPMENT_PLAN.md").read_text(encoding="utf-8")
        first = text.split("\n\n", 2)[1]
        self.assertTrue(first.startswith("Model Protocol Lab is a local tool"))
        self.assertIn("held-out fixtures", first)


if __name__ == "__main__":
    unittest.main()
