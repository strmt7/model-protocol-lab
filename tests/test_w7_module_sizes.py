"""W7-2 module size pins.

Each split family module has a hard line budget derived from the
W7 re-census (lane A) cluster masses: budget = the family's
measured def-lines x 1.15 + 400 lines for imports, docstrings and
spacing. A module that outgrows its budget must split its largest
cluster out (the census's rule) instead of silently re-becoming a
monolith. Facades get a flat budget: they carry imports and
re-exports only, never implementation.

The diffreports families are the one measured exception to the
def-lines formula: their per-section static tables (const
segments) are 0.7-1.4k lines of the family's own mass, so their
budgets use the full segment mass (def-lines + const-lines) in
the same x 1.15 + 400 formula. The recorded "measured" figure for
a diffreports family is that segment mass.
"""

from __future__ import annotations

import unittest
from pathlib import Path

PKG = Path(__file__).parent.parent / "model_protocol_lab"

# module -> (def-lines measured at the W7 baseline, budget)
FAMILY_BUDGETS: dict[str, tuple[int, int]] = {
    "reporting_core": (2786, 3604),
    "reporting_text": (2748, 3560),
    "reporting_forms": (2136, 2856),
    "reporting_probes": (2778, 3595),
    "reporting_runlevel": (3833, 4808),
    "experiments_core": (2091, 2804),
    "experiments_text": (2549, 3331),
    "experiments_forms": (2840, 3665),
    "experiments_probes": (4365, 5419),
    "experiments_runlevel": (4260, 5299),
    # diffreports: measured = def-lines + const-lines (segment mass)
    "diffreports_core": (2214, 2946),
    "diffreports_text": (7878, 9459),
    "diffreports_forms": (7727, 9286),
    "diffreports_probes": (7623, 9166),
    "diffreports_runlevel": (5952, 7244),
    # A2 kernel (cycle 261): measured def-lines at landing; the
    # budget follows the same x 1.15 + 400 formula so the kernel
    # cannot silently become a monolith. Re-measured at cycles
    # 265 (formatters) and 266 (arm cells) as clusters joined.
    "instrumentkernel": (283, 725),
}
# Facade budgets: lines measured at split time + 300, rounded to the
# nearest 50 (reporting: 311 -> 600; experiments: 719 -> 1000;
# diffreports: 2304 -> 2600).
FACADE_BUDGETS: dict[str, int] = {
    "reporting": 600,
    "experiments": 1000,
    "diffreports": 2600,
}


def _lines(module: str) -> int:
    return len((PKG / f"{module}.py").read_text(encoding="utf-8").splitlines())


class ModuleSizeTests(unittest.TestCase):
    """Split modules stay within their census-derived budgets."""

    def test_family_budgets(self) -> None:
        for module, (_measured, budget) in FAMILY_BUDGETS.items():
            self.assertLessEqual(
                _lines(module),
                budget,
                f"{module} exceeds its budget of {budget} lines; "
                "split its largest cluster out instead of growing it",
            )

    def test_facade_budgets(self) -> None:
        for module, budget in FACADE_BUDGETS.items():
            self.assertLessEqual(
                _lines(module),
                budget,
                f"facade {module} exceeds {budget} lines; implementation "
                "belongs in a family module, not the facade",
            )


if __name__ == "__main__":
    unittest.main()
