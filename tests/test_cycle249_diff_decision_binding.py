"""Cycle 249: wave-17 evidence-integrity core (BH17-13/14/15/16).

Spec: docs/USAGE.md diff-reports gate contract (R4 adjudication) plus the
wave-16 denominator rule (every ok/identical verdict proves its
denominator was exercised; stored derived values are recomputed, never
trusted). The diff gate must re-derive the decision/winner from the
recorded evidence exactly as ``verify`` does; a forged
``compatible_on_fixture_set`` over failing observations must not gate as
an improvement, and a comparison with no evaluable candidate verdicts
must not read identical/no_change.

Regression-first: every test here fails against the pre-fix tree
(BH17-13/14/15/16 executed shapes from the wave-17 report).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from model_protocol_lab import diffreports, verify
from model_protocol_lab.diffreports_core import (
    _classify_gate,
    _decision_bound,
    _diff_junit_suites,
    _render_junit,
    _replay_decision,
)
from model_protocol_lab.diffreports_dispatch import run_diff_reports


def _obs(fixture: str, passed: bool) -> dict:
    return {"fixture": fixture, "exact_match": passed, "boundary_found": passed}


def _entry(name: str, outcomes: list[bool], *, status: str | None = None) -> dict:
    """Producer-consistent search entry: summary computed from observations."""
    planned = len(outcomes)
    passes = sum(outcomes)
    entry = {
        "format": {"name": name},
        "summary": {
            "planned": planned,
            "attempted": planned,
            "exact_and_boundary_passes": passes,
            "aggregate_eligible": True,
            "rate": passes / planned if planned else None,
        },
        "observations": [_obs(f"f{i}", ok) for i, ok in enumerate(outcomes)],
    }
    if status is not None:
        entry["summary"]["status"] = status
    return entry


def _report(
    entries: list[dict],
    *,
    decision: str,
    winner: str | None,
    held_outcomes: list[bool] | None = None,
) -> dict:
    report: dict = {
        "decision": decision,
        "selected_candidate": winner,
        "search": entries,
        "held_out": None,
    }
    if held_outcomes is not None:
        planned = len(held_outcomes)
        passes = sum(held_outcomes)
        report["held_out"] = {
            "summary": {
                "planned": planned,
                "attempted": planned,
                "exact_and_boundary_passes": passes,
                "aggregate_eligible": True,
                "rate": passes / planned if planned else None,
            },
            "observations": [_obs(f"h{i}", ok) for i, ok in enumerate(held_outcomes)],
        }
    return report


def _compatible() -> dict:
    return _report(
        [_entry("alpha", [True, True]), _entry("beta", [True, False])],
        decision="compatible_on_fixture_set",
        winner="alpha",
        held_outcomes=[True],
    )


def _gate(old: dict, new: dict) -> dict:
    return _classify_gate(diffreports.diff_reports(old, new), 0, "default")


class DecisionBindingTests(unittest.TestCase):
    """BH17-13: the gate recomputes the decision from evidence."""

    def test_forged_compatible_over_failing_candidates_is_unavailable(self):
        """Every candidate fails, stored decision claims compatible."""
        forged = _report(
            [_entry("alpha", [False, False]), _entry("beta", [False, False])],
            decision="compatible_on_fixture_set",
            winner="alpha",
            held_outcomes=[False],
        )
        diff = diffreports.diff_reports(_compatible(), forged)
        self.assertTrue(diff["summary"]["decision_unbound"])
        self.assertFalse(diff["summary"]["identical"])
        self.assertEqual(_gate(_compatible(), forged)["verdict"], "unavailable")

    def test_forged_compatible_self_diff_is_not_identical(self):
        forged = _report(
            [_entry("alpha", [False, False])],
            decision="compatible_on_fixture_set",
            winner="alpha",
            held_outcomes=[False],
        )
        diff = diffreports.diff_reports(forged, forged)
        self.assertFalse(diff["summary"]["identical"])
        self.assertEqual(_gate(forged, forged)["verdict"], "unavailable")

    def test_ghost_winner_is_unbound(self):
        forged = _compatible()
        forged["selected_candidate"] = "ghost"
        diff = diffreports.diff_reports(_compatible(), forged)
        self.assertTrue(diff["summary"]["decision_unbound"])

    def test_winner_is_failing_candidate_is_unbound(self):
        forged = _compatible()
        forged["selected_candidate"] = "beta"
        diff = diffreports.diff_reports(_compatible(), forged)
        self.assertTrue(diff["summary"]["decision_unbound"])

    def test_unknown_decision_vocabulary_is_unbound(self):
        forged = _compatible()
        forged["decision"] = "banana"
        diff = diffreports.diff_reports(forged, forged)
        self.assertTrue(diff["summary"]["decision_unbound"])
        self.assertFalse(diff["summary"]["identical"])

    def test_genuine_compatible_pair_stays_identical_and_no_change(self):
        diff = diffreports.diff_reports(_compatible(), _compatible())
        self.assertFalse(diff["summary"]["decision_unbound"])
        self.assertTrue(diff["summary"]["verdicts_evaluable"])
        self.assertTrue(diff["summary"]["identical"])
        self.assertEqual(_gate(_compatible(), _compatible())["verdict"], "no_change")

    def test_genuine_no_candidate_pair_is_bound(self):
        report = _report(
            [_entry("alpha", [False, True]), _entry("beta", [False, False])],
            decision="no_candidate",
            winner=None,
        )
        diff = diffreports.diff_reports(report, report)
        self.assertFalse(diff["summary"]["decision_unbound"])
        self.assertTrue(diff["summary"]["identical"])

    def test_held_out_failed_is_bound(self):
        report = _report(
            [_entry("alpha", [True, True])],
            decision="held_out_failed",
            winner="alpha",
            held_outcomes=[True, False],
        )
        diff = diffreports.diff_reports(report, report)
        self.assertFalse(diff["summary"]["decision_unbound"])
        self.assertTrue(diff["summary"]["identical"])

    def test_summary_forged_against_observations_is_unknown_verdict(self):
        """BH17-16: summary 2/2 over failing observations is not a pass."""
        forged = _compatible()
        forged["search"][0]["observations"] = [_obs("f0", False), _obs("f1", False)]
        diff = diffreports.diff_reports(_compatible(), forged)
        self.assertTrue(diff["summary"]["decision_unbound"])
        changes = {
            (c["candidate"], c["stage"]): (c["old"], c["new"]) for c in diff["candidate_verdicts"]
        }
        self.assertEqual(changes[("alpha", "search")], ("pass", "unknown"))


class ZeroEvaluableTests(unittest.TestCase):
    """BH17-14: identical/no_change requires an exercised denominator."""

    def test_zero_candidates_both_sides_not_identical(self):
        empty = _report([], decision="no_candidate", winner=None)
        diff = diffreports.diff_reports(empty, empty)
        self.assertFalse(diff["summary"]["verdicts_evaluable"])
        self.assertFalse(diff["summary"]["identical"])
        self.assertEqual(_gate(empty, empty)["verdict"], "unavailable")

    def test_zero_candidates_junit_is_not_zero_tests_green(self):
        empty = _report([], decision="no_candidate", winner=None)
        diff = diffreports.diff_reports(empty, empty)
        gate = _classify_gate(diff, 0, "default")
        xml = _render_junit(_diff_junit_suites(diff, gate))
        self.assertNotIn('tests="0"', xml)
        self.assertIn("skipped", xml)

    def test_absent_to_unknown_is_not_an_improvement(self):
        old = _report(
            [_entry("alpha", [True])],
            decision="compatible_on_fixture_set",
            winner="alpha",
            held_outcomes=[True],
        )
        new = _report(
            [
                _entry("alpha", [True]),
                {"format": {"name": "beta"}, "summary": {"planned": "x"}},
            ],
            decision="compatible_on_fixture_set",
            winner="alpha",
            held_outcomes=[True],
        )
        gate = _gate(old, new)
        self.assertEqual(gate["improvements"], 0)
        self.assertEqual(gate["verdict"], "unavailable")


class DroppedEntryTests(unittest.TestCase):
    """BH17-15/16: malformed and duplicated entries are accounted, not dropped silently."""

    def test_malformed_entry_present_vs_absent_is_not_identical(self):
        old = _compatible()
        new = _compatible()
        new["search"].append("junk")
        diff = diffreports.diff_reports(old, new)
        self.assertEqual(diff["evidence"]["dropped_entries"], {"old": 0, "new": 1})
        self.assertFalse(diff["summary"]["identical"])
        self.assertEqual(_gate(old, new)["verdict"], "unavailable")

    def test_duplicate_candidate_name_is_unknown_and_counted(self):
        dup = _compatible()
        dup["search"].append(_entry("alpha", [False, False]))
        diff = diffreports.diff_reports(_compatible(), dup)
        self.assertEqual(diff["evidence"]["dropped_entries"]["new"], 1)
        changes = {
            (c["candidate"], c["stage"]): (c["old"], c["new"]) for c in diff["candidate_verdicts"]
        }
        self.assertEqual(changes[("alpha", "search")], ("pass", "unknown"))
        self.assertTrue(diff["summary"]["decision_unbound"])

    def test_render_summary_names_unbound_axis(self):
        forged = _compatible()
        forged["decision"] = "banana"
        text = diffreports.render_summary(diffreports.diff_reports(_compatible(), forged))
        self.assertIn("does not recompute", text)


class CliGateTests(unittest.TestCase):
    """BH17-13 at the CLI surface: forged improvement exits 2, not 0."""

    def _run(self, old: dict, new: dict) -> tuple[int, str, str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "old.json").write_text(json.dumps(old), encoding="utf-8")
            (root / "new.json").write_text(json.dumps(new), encoding="utf-8")
            args = argparse.Namespace(
                old_results=str(root / "old.json"),
                new_results=str(root / "new.json"),
                all=False,
                gate=True,
                max_regressions=None,
                junit=None,
            )
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = run_diff_reports(args, None)
            return code, stdout.getvalue(), stderr.getvalue()

    def test_forged_improvement_exits_two(self):
        old = _report([_entry("alpha", [False, False])], decision="no_candidate", winner=None)
        forged = _report(
            [_entry("alpha", [False, False])],
            decision="compatible_on_fixture_set",
            winner="alpha",
            held_outcomes=[False],
        )
        code, out, _err = self._run(old, forged)
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(out)["gate"]["verdict"], "unavailable")

    def test_genuine_improvement_exits_zero(self):
        old = _report([_entry("alpha", [False, False])], decision="no_candidate", winner=None)
        code, out, _err = self._run(old, _compatible())
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["gate"]["verdict"], "improvement")


class ReplayMirrorTests(unittest.TestCase):
    """The diff replay agrees with verify's replay on producer-consistent
    artifacts (N-version mirror cross-pin). Forged-rate artifacts are
    excluded by construction: summaries here recompute from their
    observations, so the two instruments' semantics coincide."""

    def _assert_agrees(self, report: dict) -> None:
        expected_decision, expected_winner, note = verify._replay_selection(report)
        self.assertNotEqual(note, "cancel_unverifiable")
        self.assertEqual(_replay_decision(report), (expected_decision, expected_winner))
        report["decision"] = expected_decision
        report["selected_candidate"] = expected_winner
        self.assertTrue(_decision_bound(report))

    def test_selection_matrix_agrees(self):
        cases = [
            _report([_entry("alpha", [False])], decision="x", winner=None),
            _report(
                [_entry("alpha", [True]), _entry("beta", [True])],
                decision="x",
                winner=None,
            ),
            _report(
                [_entry("alpha", [True]), _entry("beta", [False])],
                decision="x",
                winner=None,
                held_outcomes=[True],
            ),
            _report(
                [_entry("alpha", [True]), _entry("beta", [False])],
                decision="x",
                winner=None,
                held_outcomes=[False],
            ),
        ]
        for report in cases:
            self._assert_agrees(report)

    def test_abort_paths_agree(self):
        aborted = _entry("alpha", [True, False])
        aborted["summary"]["aggregate_eligible"] = False
        aborted["summary"]["rate"] = None
        aborted["summary"]["status"] = "cancelled"
        self._assert_agrees(_report([aborted], decision="x", winner=None))
        failed = _entry("beta", [False])
        failed["summary"]["aggregate_eligible"] = False
        failed["summary"]["rate"] = None
        failed["summary"]["status"] = "failed"
        self._assert_agrees(_report([_entry("alpha", [True]), failed], decision="x", winner=None))

    def test_post_search_cancel_is_unbound(self):
        report = _compatible()
        report["decision"] = "cancelled"
        report["selected_candidate"] = None
        self.assertFalse(_decision_bound(report))


class MarkerIsolationDenominatorTests(unittest.TestCase):
    """BH17-22: marker_isolation ok requires a measured denominator."""

    def test_zero_ok_probes_is_unavailable(self):
        from model_protocol_lab.control_tokens import summarize_probes

        probes = [
            {"format": "chatml", "fixture": "f1", "marker": "m", "status": "unavailable"},
            {"format": "llama3", "fixture": "f1", "marker": "m", "status": "unavailable"},
        ]
        out = summarize_probes(probes, 4)
        self.assertEqual(out["status"], "unavailable")
        self.assertEqual(out["detail"], "no_probes_measured")
        self.assertEqual(out["n_probes"], 0)
        self.assertEqual(out["n_unavailable"], 2)
        self.assertIsNone(out["overall_isolation_rate"])

    def test_unmeasured_family_stays_in_scores(self):
        from model_protocol_lab.control_tokens import summarize_probes

        probes = [
            {
                "format": "chatml",
                "fixture": "f1",
                "marker": "m",
                "status": "ok",
                "isolated": True,
            },
            {"format": "llama3", "fixture": "f1", "marker": "m", "status": "unavailable"},
        ]
        out = summarize_probes(probes, 4)
        self.assertEqual(out["status"], "ok")
        self.assertEqual(out["detail"], "")
        self.assertEqual(
            out["family_scores"]["llama3"],
            {
                "n_probes": 0,
                "n_unavailable": 1,
                "n_isolated": 0,
                "isolation_rate": None,
            },
        )
        self.assertEqual(out["family_scores"]["chatml"]["isolation_rate"], 1.0)

    def test_unmeasured_family_renders_matrix_row(self):
        from model_protocol_lab.reporting_core import _marker_isolation_section

        result = {
            "marker_isolation": {
                "status": "ok",
                "overall_isolation_rate": 1.0,
                "family_scores": {
                    "chatml": {"n_probes": 1, "n_isolated": 1, "isolation_rate": 1.0},
                    "llama3": {"n_probes": 0, "n_isolated": 0, "isolation_rate": None},
                },
                "probes": [
                    {
                        "format": "chatml",
                        "marker": "<|im_start|>",
                        "status": "ok",
                        "isolated": True,
                        "delta": 0,
                    }
                ],
            }
        }
        html = _marker_isolation_section(result)
        self.assertIn("llama3", html)
        self.assertIn("n/a", html)


class ProbeAggregationTests(unittest.TestCase):
    """BH17-23: probe_inconclusive covers both denominators."""

    def _counts(self, **kw: int) -> dict:
        from model_protocol_lab import templateprobe as tp

        counts = dict.fromkeys(tp.PAIR_OUTCOMES, 0)
        counts.update(kw)
        return counts

    def test_four_of_eight_render_error_is_inconclusive(self):
        from model_protocol_lab import templateprobe as tp

        counts = self._counts(clean=4, render_error=4)
        self.assertFalse(tp.probe_inconclusive(counts, [["unchanged"]]))
        blind = [["role_render_error"], ["role_render_error"]]
        self.assertTrue(tp.probe_inconclusive(counts, blind))

    def test_all_transform_unverifiable_is_inconclusive(self):
        from model_protocol_lab import templateprobe as tp

        self.assertTrue(
            tp.probe_inconclusive(self._counts(transform_unverifiable=8), [["unchanged"]])
        )

    def test_content_dropped_majority_is_inconclusive(self):
        from model_protocol_lab import templateprobe as tp

        counts = self._counts(content_dropped=5, unexercised=3)
        self.assertTrue(tp.probe_inconclusive(counts, [["unchanged"]]))

    def test_one_render_error_of_eight_stays_conclusive(self):
        from model_protocol_lab import templateprobe as tp

        counts = self._counts(clean=7, render_error=1)
        self.assertFalse(tp.probe_inconclusive(counts, [["unchanged"], ["unchanged"]]))

    def test_one_blind_arm_of_two_stays_conclusive(self):
        from model_protocol_lab import templateprobe as tp

        counts = self._counts(clean=8)
        arms = [["role_render_error"], ["unchanged"]]
        self.assertFalse(tp.probe_inconclusive(counts, arms))


if __name__ == "__main__":
    unittest.main()
