"""Cycle 125 audit: token-budget frontier comparison in diff-reports.

``diff_frontiers`` compares two recorded ``budget_frontier`` payloads:
sweep-range drift, budget-robustness flips, and the exact budget spans
where the post-hoc decision, post-hoc winner, or per-budget leader
(from ``reporting.margin_trajectory``) differ. It is wired into
``diff_reports`` (output dict + summary flags + ``identical``) and
``render_summary``. Tests pin hand-derived spans, availability handling,
escaping, determinism, and the integration; a mutation gate proves the
tests are not vacuous.
"""

import json
import unittest
from pathlib import Path

from model_protocol_lab.diffreports import (
    _diff_spans,
    diff_frontiers,
    diff_reports,
    render_summary,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _frontier(
    steps: dict,
    decision_steps: list,
    max_tokens: int = 10,
) -> dict:
    """Frontier: producer-consistent (BH17-1..5).

    Flip spans, robustness, the safe floor, and full-pass budgets
    are derived from the recorded steps exactly as the producer
    derives them, so the payload passes the recomputing validator.
    """
    candidates = {}
    for name, pts in steps.items():
        full = next((b for b, c in pts if c == 2), None)
        candidates[name] = {
            "fixture_ids": ["f1", "f2"],
            "pass_steps": [[b, c] for b, c in pts],
            "full_pass_budget": full,
        }
    flips: list[list[int]] = []
    if type(decision_steps) is list and decision_steps:
        native = (decision_steps[-1][1], decision_steps[-1][2])
        current = (decision_steps[0][1], decision_steps[0][2])
        index = 0
        for budget in range(1, max_tokens + 1):
            while index + 1 < len(decision_steps) and decision_steps[index + 1][0] <= budget:
                index += 1
                current = (decision_steps[index][1], decision_steps[index][2])
            if current != native:
                if flips and flips[-1][1] == budget - 1:
                    flips[-1][1] = budget
                else:
                    flips.append([budget, budget])
    floor = 1 if not flips else (flips[-1][1] + 1 if flips[-1][1] < max_tokens else None)
    return {
        "max_new_tokens": max_tokens,
        "candidates": candidates,
        "decision_steps": decision_steps,
        "flip_ranges": flips,
        "budget_robust": not flips,
        "safe_budget_floor": floor,
        "native_decision": "compatible_on_fixture_set",
        "native_winner": decision_steps[-1][2]
        if type(decision_steps) is list and decision_steps
        else None,
    }


def _base(frontier: dict) -> dict:
    """Base: producer-consistent (BH17-13/14 bound), so the
    frontier axis alone decides identical."""
    summary = {
        "planned": 1,
        "attempted": 1,
        "exact_and_boundary_passes": 1,
        "aggregate_eligible": True,
        "rate": 1.0,
    }
    observation = [{"fixture": "f1", "exact_match": True, "boundary_found": True}]
    return {
        "decision": "compatible_on_fixture_set",
        "selected_candidate": "alpha",
        "search": [
            {
                "format": {"name": "alpha"},
                "summary": dict(summary),
                "observations": [dict(observation[0])],
            }
        ],
        "held_out": {"summary": dict(summary), "observations": [dict(observation[0])]},
        "budget_frontier": frontier,
    }


class TestDiffFrontiers(unittest.TestCase):
    """Test diff frontiers."""

    def test_identical_frontiers_no_changes(self) -> None:
        """Test identical frontiers no changes."""
        frontier = _frontier(
            {"alpha": [(1, 2)], "beta": [(1, 0), (5, 2)]},
            [[1, "selected", "alpha"]],
        )
        diff = diff_frontiers(frontier, frontier)
        self.assertEqual(diff["available"], "both")
        self.assertFalse(diff["changed"])
        self.assertEqual(diff["decision_flips"], [])
        self.assertEqual(diff["winner_flips"], [])
        self.assertEqual(diff["leader_flips"], [])
        self.assertFalse(diff["max_new_tokens"]["changed"])
        self.assertFalse(diff["budget_robust"]["changed"])

    def test_leader_flip_span_hand_derived(self) -> None:
        """Test leader flip span hand derived."""
        # old: alpha leads 2-0 until beta ties 2-2 at budget 5.
        # new: beta takes the lead 2-1 at budget 3, tie at 5.
        old = _frontier(
            {"alpha": [(1, 2)], "beta": [(1, 0), (5, 2)]},
            [[1, "selected", "alpha"]],
        )
        new = _frontier(
            {"alpha": [(1, 1), (5, 2)], "beta": [(1, 0), (3, 2)]},
            [[1, "selected", "alpha"]],
        )
        diff = diff_frontiers(old, new)
        self.assertTrue(diff["changed"])
        self.assertEqual(diff["leader_flips"], [[3, 4, "alpha", "beta"]])
        self.assertEqual(diff["decision_flips"], [])
        self.assertEqual(diff["winner_flips"], [])

    def test_decision_and_winner_flip_spans(self) -> None:
        """Test decision and winner flip spans."""
        old = _frontier(
            {"alpha": [(1, 2)]},
            [[1, "selected", "alpha"], [6, "ambiguous", None]],
        )
        new = _frontier(
            {"alpha": [(1, 2)]},
            [[1, "selected", "alpha"], [4, "no_candidate", None]],
        )
        diff = diff_frontiers(old, new)
        # Decisions agree on 1-3; differ on 4-10 (selected vs no_candidate
        # on 4-5, ambiguous vs no_candidate on 6-10).
        self.assertEqual(
            diff["decision_flips"],
            [[4, 5, "selected", "no_candidate"], [6, 10, "ambiguous", "no_candidate"]],
        )
        self.assertEqual(
            diff["winner_flips"],
            [[4, 5, "alpha", None]],
        )

    def test_adjacent_spans_merge(self) -> None:
        """Test adjacent spans merge.

        Mutation-gate pin: _diff_spans must merge adjacent differing
        spans whose (old, new) values agree. The `budget - 2` mutant
        breaks the adjacency check, leaving two spans [2, 2] and
        [3, 3] instead of the merged [2, 3].
        """

        def old_at(budget: int) -> str:
            """Old at."""
            return "a"

        def new_at(budget: int) -> str:
            """New at."""
            return "b" if budget in (2, 3) else "a"

        self.assertEqual(
            _diff_spans(old_at, new_at, [1, 2, 3, 4], 4),
            [[2, 3, "a", "b"]],
        )

    def test_sweep_range_drift_and_common_prefix(self) -> None:
        """Test sweep range drift and common prefix."""
        old = _frontier({"alpha": [(1, 2)]}, [[1, "selected", "alpha"]], max_tokens=10)
        new = _frontier({"alpha": [(1, 2)]}, [[1, "selected", "alpha"]], max_tokens=16)
        diff = diff_frontiers(old, new)
        self.assertTrue(diff["max_new_tokens"]["changed"])
        self.assertEqual(diff["max_new_tokens"]["old"], 10)
        self.assertEqual(diff["max_new_tokens"]["new"], 16)
        self.assertTrue(diff["changed"])

    def test_robustness_flip(self) -> None:
        """Test robustness flip (BH17-4: derived, not stored)."""
        old = _frontier({"alpha": [(1, 2)]}, [[1, "selected", "alpha"]])
        new = _frontier(
            {"alpha": [(1, 2)]},
            [[1, "no_candidate", None], [5, "selected", "alpha"]],
        )
        diff = diff_frontiers(old, new)
        self.assertTrue(diff["budget_robust"]["changed"])
        self.assertTrue(diff["changed"])

    def test_availability_variants(self) -> None:
        """Test availability variants."""
        good = _frontier({"alpha": [(1, 2)]}, [[1, "selected", "alpha"]])
        for old, new, expected in [
            (good, good, "both"),
            (good, None, "old"),
            (None, good, "new"),
            (None, None, "neither"),
            (good, {"candidates": {}}, "old"),
            ({"junk": True}, {"junk": True}, "neither"),
        ]:
            diff = diff_frontiers(old, new)
            self.assertEqual(diff["available"], expected, f"old={old} new={new}")
            self.assertFalse(diff["changed"])

    def test_malformed_decision_steps_unavailable(self) -> None:
        """Test malformed decision steps unavailable (BH17-5)."""
        old = _frontier({"alpha": [(1, 2)], "beta": [(1, 0)]}, "not-a-list")
        new = _frontier({"alpha": [(1, 2)], "beta": [(1, 0)]}, [[1, "selected", "alpha"]])
        diff = diff_frontiers(old, new)
        # A present-but-malformed decision_steps is not a producer
        # payload: the side is unavailable, not comparable with the
        # decision axis silently skipped.
        self.assertEqual(diff["available"], "new")
        self.assertFalse(diff["changed"])

    def test_deterministic_json(self) -> None:
        """Test deterministic json."""
        old = _frontier(
            {"alpha": [(1, 2)], "beta": [(1, 0), (5, 2)]},
            [[1, "selected", "alpha"]],
        )
        new = _frontier(
            {"alpha": [(1, 1), (5, 2)], "beta": [(1, 0), (3, 2)]},
            [[1, "selected", "alpha"]],
        )
        first = json.dumps(diff_frontiers(old, new), sort_keys=True)
        second = json.dumps(diff_frontiers(old=new, new=old), sort_keys=True)
        self.assertEqual(json.dumps(diff_frontiers(old, new), sort_keys=True), first)
        self.assertNotEqual(first, second)  # direction matters


class TestDiffReportsIntegration(unittest.TestCase):
    """Test diff reports integration."""

    def test_frontier_change_breaks_identical(self) -> None:
        """Test frontier change breaks identical."""
        old = _frontier(
            {"alpha": [(1, 2)], "beta": [(1, 0), (5, 2)]},
            [[1, "selected", "alpha"]],
        )
        new = _frontier(
            {"alpha": [(1, 1), (5, 2)], "beta": [(1, 0), (3, 2)]},
            [[1, "selected", "alpha"]],
        )
        diff = diff_reports(_base(old), _base(new), old_label="a", new_label="b")
        self.assertTrue(diff["summary"]["frontier_changed"])
        self.assertFalse(diff["summary"]["identical"])
        self.assertIn("frontier", diff)
        self.assertEqual(diff["frontier"]["leader_flips"], [[3, 4, "alpha", "beta"]])

    def test_frontier_asymmetry_breaks_identical(self) -> None:
        """Test frontier asymmetry breaks identical."""
        old = _frontier({"alpha": [(1, 2)]}, [[1, "selected", "alpha"]])
        diff = diff_reports(_base(old), _base(None), old_label="a", new_label="b")
        self.assertTrue(diff["summary"]["frontier_asymmetric"])
        self.assertFalse(diff["summary"]["identical"])

    def test_neither_frontier_stays_identical(self) -> None:
        """Test neither frontier stays identical."""
        diff = diff_reports(_base(None), _base(None), old_label="a", new_label="b")
        self.assertFalse(diff["summary"]["frontier_changed"])
        self.assertFalse(diff["summary"]["frontier_asymmetric"])
        self.assertTrue(diff["summary"]["identical"])

    def test_identical_frontiers_keep_identical(self) -> None:
        """Test identical frontiers keep identical."""
        frontier = _frontier({"alpha": [(1, 2)]}, [[1, "selected", "alpha"]])
        diff = diff_reports(_base(frontier), _base(frontier), old_label="a", new_label="b")
        self.assertTrue(diff["summary"]["identical"])
        self.assertIn("token-budget frontier", render_summary(diff))


class TestRenderSummary(unittest.TestCase):
    """Test render summary."""

    def test_flip_spans_rendered(self) -> None:
        """Test flip spans rendered."""
        steps = [[1, "no_candidate", None], [5, "selected", "alpha"]]
        old = _frontier(
            {"alpha": [(1, 2)], "beta": [(1, 0), (5, 2)]},
            steps,
        )
        new = _frontier(
            {"alpha": [(1, 1), (5, 2)], "beta": [(1, 0), (3, 2)]},
            steps,
        )
        text = render_summary(diff_reports(_base(old), _base(new), old_label="a", new_label="b"))
        self.assertIn("Per-budget leader differs (1 span(s)):", text)
        self.assertIn("budgets 3\u20134: alpha -> beta", text)
        self.assertIn("Budget-robust: no -> no", text)
        self.assertIn("frontier CHANGED", text)

    def test_unavailable_variants_rendered(self) -> None:
        """Test unavailable variants rendered."""
        good = _frontier({"alpha": [(1, 2)]}, [[1, "selected", "alpha"]])
        text = render_summary(diff_reports(_base(good), _base(None), old_label="a", new_label="b"))
        self.assertIn("did not record one", text)
        text = render_summary(diff_reports(_base(None), _base(None), old_label="a", new_label="b"))
        self.assertIn("not recorded by either run", text)

    def test_hostile_names_sanitized(self) -> None:
        """Test hostile names sanitized."""
        # render_summary writes to stderr (a terminal): the invariant is
        # that control characters and bidi spoofing are stripped, matching
        # _display_id's contract for every other operator-visible name.
        hostile = "evil\x1b[2J\u202ename"
        old = _frontier(
            {hostile: [(1, 2)], "beta": [(1, 0), (5, 2)]},
            [[1, "selected", hostile]],
        )
        new = _frontier(
            {hostile: [(1, 0)], "beta": [(1, 0), (3, 2)]},
            [[1, "selected", "beta"]],
        )
        text = render_summary(diff_reports(_base(old), _base(new), old_label="a", new_label="b"))
        self.assertNotIn("\x1b", text)
        self.assertNotIn("\u202e", text)
        # ESC and the bidi control are gone; the printable remainder is
        # inert on a terminal without its introducer.
        self.assertIn("evil[2Jname", text)


class TestMutationGate(unittest.TestCase):
    """Test mutation gate."""

    SOURCE = _REPO_ROOT / "model_protocol_lab" / "diffreports.py"

    # W7-2c: diffreports.py is a facade over five family modules;
    # each mutant's anchor lives in the family file named by the
    # parallel MUTANT_FILES entry (the span helper _diff_spans is
    # core infrastructure; the frontier differ is runlevel).
    MUTANT_FILES = (
        "diffreports_runlevel.py",
        "diffreports_runlevel.py",
        "diffreports_core.py",
        "diffreports_runlevel.py",
    )

    MUTANTS = [
        # Winner flips silently dropped from the comparison.
        (
            "        winner_flips = _diff_spans(old_win_at, new_win_at, breakpoints, hi)",
            "        winner_flips = []",
        ),
        # Robustness change ignored.
        (
            '        "changed": old_robust != new_robust,',
            '        "changed": False,',
        ),
        # Span merge condition broken: adjacent spans never merge.
        (
            "            and spans[-1][1] == budget - 1",
            "            and spans[-1][1] == budget - 2",
        ),
        # Availability misreported: one-sided frontier claims "both".
        # Anchor the frontier call site. Change only the reported value
        # so the control still returns normally for a one-sided frontier.
        (
            "    new_ok = _valid_frontier(new)\n"
            "    available = _section_availability(old_ok, new_ok)\n"
            '    result: dict[str, Any] = {"available": available, "changed": False}',
            "    new_ok = _valid_frontier(new)\n"
            "    available = _section_availability(old_ok, new_ok)\n"
            '    reported = "both" if available == "old" else available\n'
            '    result: dict[str, Any] = {"available": reported, "changed": False}',
        ),
    ]

    # W7-4 (RR-15): each mutant's registered audit set — the named
    # tests execution proved kill it (derivation in the W7 work
    # area, audit_sets.json).
    AUDIT_TESTS = {
        "m1": ("TestDiffFrontiers::test_decision_and_winner_flip_spans",),
        "m2": ("TestDiffFrontiers::test_robustness_flip",),
        "m3": ("TestDiffFrontiers::test_adjacent_spans_merge",),
        "m4": (
            "TestDiffFrontiers::test_availability_variants",
            "TestDiffReportsIntegration::test_frontier_asymmetry_breaks_identical",
            "TestRenderSummary::test_unavailable_variants_rendered",
        ),
    }

    def test_mutants_are_killed(self) -> None:
        """Test mutants are killed."""
        import tempfile

        from tests._mutation_gate import MutantSpec, file_child_argv, run_mutation_gate

        specs = [
            MutantSpec(
                name=f"m{i + 1}",
                source=_REPO_ROOT / "model_protocol_lab" / fname,
                anchor=original,
                replacement=mutant,
                audit_tests=self.AUDIT_TESTS[f"m{i + 1}"],
            )
            for i, ((original, mutant), fname) in enumerate(
                zip(self.MUTANTS, self.MUTANT_FILES, strict=True)
            )
        ]
        # The child excludes the gate itself via -k (never
        # --deselect with an absolute path: this gate's history is
        # the 184-process self-recursion incident — see
        # tests/_mutation_gate.py).
        argv = file_child_argv(__file__, "TestMutationGate")
        with tempfile.TemporaryDirectory(prefix="mpl_gate125_") as tmp:
            result = run_mutation_gate(
                specs,
                argv_for=lambda spec: argv,
                timeout=900,
                cwd=_REPO_ROOT,
                junit_dir=Path(tmp),
            )
        self.assertTrue(result.passed, result.summary())
