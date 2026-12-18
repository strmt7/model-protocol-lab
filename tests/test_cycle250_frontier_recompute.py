"""Cycle 250: wave-17 frontier/reporting recomputation (BH17-1..12).

Spec: experiments.budget_frontier / held_out_budget_floor producer
contracts and boundary_audit.audit_search_observations conservation
identities. Stored derived values (safe_budget_floor, budget_robust,
boundary rates) are recomputed from their recorded inputs, never
trusted; a verdict over zero evaluable inputs is unavailable, never a
pass badge.

Regression-first: every test fails against the pre-fix tree (executed
shapes from the wave-17 report).
"""

from __future__ import annotations

import time
import unittest

from model_protocol_lab.diffreports import (
    _compact,
    diff_boundary_audit,
    diff_frontiers,
    diff_held_out_floor,
)
from model_protocol_lab.frontiermath import (
    budget_floor_state,
    frontier_robust,
    safe_budget_floor,
)
from model_protocol_lab.reporting import (
    _boundary_audit_section,
    _frontier_chart_svg,
    _frontier_section,
    _frontier_spark_table,
    _held_out_floor_callout,
    _margin_chart_svg,
    token_overhead,
)


def _frontier(flip_ranges, *, max_tokens=10, stored_floor="absent", stored_robust="absent"):
    frontier = {
        "max_new_tokens": max_tokens,
        "candidates": {
            "alpha": {
                "fixture_ids": ["f1", "f2"],
                "pass_steps": [[1, 1], [5, 2]],
                "full_pass_budget": 5,
                "min_budget_per_fixture": [1, 5],
            }
        },
        "decision_steps": [[1, "no_candidate", None], [5, "selected", "alpha"]],
        "flip_ranges": flip_ranges,
        "native_winner": "alpha",
        "native_decision": "compatible_on_fixture_set",
    }
    if stored_floor != "absent":
        frontier["safe_budget_floor"] = stored_floor
    if stored_robust != "absent":
        frontier["budget_robust"] = stored_robust
    return frontier


class FloorDerivationTests(unittest.TestCase):
    """BH17-1/3/4: derivation wins; zero-evaluable spans earn no floor."""

    def test_stored_floor_above_max_is_not_rendered(self):
        frontier = _frontier([[2, 5]], stored_floor=10**9)
        self.assertEqual(safe_budget_floor(frontier), 6)

    def test_stored_floor_one_with_flips_is_not_rendered(self):
        # [[90, 100]] at max 100 reaches the sweep maximum: no floor.
        frontier = _frontier([[90, 100]], max_tokens=100, stored_floor=1)
        self.assertIsNone(safe_budget_floor(frontier))
        self.assertEqual(budget_floor_state(frontier), ("no_floor", None))

    def test_absent_flip_ranges_floor_unavailable(self):
        frontier = _frontier([])
        del frontier["flip_ranges"]
        self.assertIsNone(safe_budget_floor(frontier))
        self.assertEqual(budget_floor_state(frontier), ("unavailable", None))

    def test_all_malformed_spans_floor_unavailable(self):
        frontier = _frontier([[2, "x"], ["a"], [5], [8, 3], None, "nope"])
        self.assertIsNone(safe_budget_floor(frontier))

    def test_out_of_range_spans_are_not_clipped(self):
        self.assertIsNone(safe_budget_floor(_frontier([[-5, 3]])))
        self.assertIsNone(safe_budget_floor(_frontier([[0, 15]])))

    def test_empty_spans_floor_one(self):
        self.assertEqual(safe_budget_floor(_frontier([])), 1)
        self.assertEqual(budget_floor_state(_frontier([])), ("floor", 1))

    def test_bounded_stored_floor_fallback_when_derivation_unavailable(self):
        frontier = _frontier([[2, "x"]], stored_floor=7)
        self.assertEqual(safe_budget_floor(frontier), 7)
        frontier = _frontier([[2, "x"]], stored_floor=10**9)
        self.assertIsNone(safe_budget_floor(frontier))

    def test_robust_derived_not_stored(self):
        frontier = _frontier([[2, 5]], stored_robust=True)
        self.assertIs(frontier_robust(frontier), False)
        html = _frontier_section({"budget_frontier": frontier})
        self.assertNotIn('badge pass">stable', html)

    def test_robust_unavailable_when_spans_malformed(self):
        self.assertIsNone(frontier_robust(_frontier([[2, "x"]])))

    def test_section_renders_nothing_without_series(self):
        self.assertEqual(_frontier_section({"budget_frontier": {"candidates": {}}}), "")
        self.assertEqual(
            _frontier_section({"budget_frontier": {"candidates": {"a": {}}, "max_new_tokens": 5}}),
            "",
        )

    def test_unavailable_floor_text_does_not_claim_decision_differs(self):
        frontier = _frontier([[2, "x"]])
        html = _frontier_section({"budget_frontier": frontier})
        self.assertIn("unavailable", html)
        self.assertNotIn("still differs from native", html)

    def test_no_floor_text_claims_decision_differs_at_maximum(self):
        frontier = _frontier([[2, 10]])
        html = _frontier_section({"budget_frontier": frontier})
        self.assertIn("still differs from native", html)

    def test_huge_max_tokens_section_does_not_raise(self):
        frontier = _frontier([])
        frontier["max_new_tokens"] = 10**5000
        self.assertEqual(_frontier_section({"budget_frontier": frontier}), "")


class FrontierDiffTests(unittest.TestCase):
    """BH17-5: phantom candidates and stored flags do not diff as unchanged."""

    def test_stored_floor_forgery_is_one_sided(self):
        old = _frontier([[2, 5]], stored_floor=6, stored_robust=False)
        new = _frontier([[2, 5]], stored_floor=1, stored_robust=True)
        diff = diff_frontiers(old, new)
        self.assertEqual(diff["available"], "old")

    def test_bound_stored_values_compare_both(self):
        old = _frontier([[2, 5]], stored_floor=6, stored_robust=False)
        diff = diff_frontiers(old, old)
        self.assertEqual(diff["available"], "both")
        self.assertFalse(diff["changed"])
        self.assertIs(diff["budget_robust"]["old"], False)

    def test_derived_robust_reported_when_stored_absent(self):
        diff = diff_frontiers(_frontier([]), _frontier([[2, 5]]))
        self.assertEqual(diff["available"], "both")
        self.assertIs(diff["budget_robust"]["old"], True)
        self.assertIs(diff["budget_robust"]["new"], False)
        self.assertTrue(diff["budget_robust"]["changed"])

    def test_foreign_sweep_maximum_still_diffs(self):
        # The validity bound is digit-safety, not the producer cap:
        # a foreign frontier above 4096 diffs exactly (cycle131).
        old = _frontier([], max_tokens=10**9)
        new = _frontier([[2, 5]], max_tokens=10**9)
        diff = diff_frontiers(old, new)
        self.assertEqual(diff["available"], "both")
        self.assertEqual(diff["safe_budget_floor"], {"old": 1, "new": 6, "changed": True})

    def test_duplicate_decision_budgets_first_wins(self):
        # Decision duplicates keep the documented first-wins diff
        # semantics (cycle131); entries stay validated.
        old = _frontier([])
        old["decision_steps"] = [[1, "selected", "alpha"], [1, "ambiguous", None]]
        new = _frontier([])
        new["decision_steps"] = [[1, "selected", "alpha"]]
        diff = diff_frontiers(old, new)
        self.assertEqual(diff["available"], "both")
        self.assertEqual(diff["decision_flips"], [])

    def test_count_invalid_points_do_not_inflate_series(self):
        frontier = _frontier([])
        frontier["candidates"]["alpha"]["pass_steps"] = [[1, 99], [2, -3]]
        diff = diff_frontiers(frontier, frontier)
        self.assertEqual(diff["available"], "neither")

    def test_phantom_candidate_invalidates_frontier(self):
        frontier = _frontier([])
        frontier["candidates"]["ghost"] = {
            "fixture_ids": ["f1", "f2"],
            "pass_steps": [[1, 99]],
            "full_pass_budget": None,
            "min_budget_per_fixture": [None, None],
        }
        diff = diff_frontiers(_frontier([]), frontier)
        self.assertEqual(diff["available"], "old")

    def test_duplicate_point_budgets_rejected(self):
        frontier = _frontier([])
        frontier["candidates"]["alpha"]["pass_steps"] = [[1, 1], [1, 2]]
        diff = diff_frontiers(frontier, frontier)
        self.assertEqual(diff["available"], "neither")

    def test_duplicate_decision_budgets_first_wins_self_diff(self):
        # Decision duplicates diff first-wins (cycle131 semantics);
        # a self-diff stays available and flip-free.
        frontier = _frontier([])
        frontier["decision_steps"] = [[1, "selected", "alpha"], [1, "no_candidate", None]]
        diff = diff_frontiers(frontier, frontier)
        self.assertEqual(diff["available"], "both")
        self.assertEqual(diff["decision_flips"], [])

    def test_absent_flip_ranges_rejected(self):
        frontier = _frontier([])
        del frontier["flip_ranges"]
        diff = diff_frontiers(frontier, frontier)
        self.assertEqual(diff["available"], "neither")

    def test_huge_attribution_min_budget_rejected(self):
        frontier = _frontier([[2, 5]])
        frontier["flip_attribution"] = [
            {
                "span": [2, 5],
                "crossings": [{"candidate": "alpha", "fixture": "f1", "min_budget": 10**5000}],
            }
        ]
        diff = diff_frontiers(frontier, frontier)
        self.assertEqual(diff["available"], "neither")

    def test_winner_table_never_renders_over_100_percent(self):
        frontier = _frontier([])
        frontier["candidates"]["alpha"]["pass_steps"] = [[1, 99]]
        html = _frontier_section({"budget_frontier": frontier})
        self.assertNotIn("4950%", html)
        self.assertNotIn("99/2", html)

    def test_winner_pass_steps_scalar_does_not_raise(self):
        frontier = _frontier([])
        frontier["candidates"]["alpha"]["pass_steps"] = 5
        html = _frontier_section({"budget_frontier": frontier})
        self.assertIsInstance(html, str)


class BoundaryAuditTests(unittest.TestCase):
    """BH17-6: rates recompute; zero-usable is unavailable, not unchanged."""

    def _audit(self, *, n_usable=10, n_problem=5, rate=0.5):
        return {
            "available": True,
            "n_observations": 12,
            "n_usable": n_usable,
            "n_unusable": 12 - n_usable,
            "n_problem": n_problem,
            "overall_rate": rate,
            "per_candidate": {
                "alpha": {
                    "n_observations": 12,
                    "n_usable": n_usable,
                    "n_problem": n_problem,
                    "rate": rate,
                }
            },
            "per_family": {"alpha": {"n_usable": n_usable, "n_problem": n_problem, "rate": rate}},
        }

    def test_forged_zero_rate_is_one_sided(self):
        old = self._audit()
        new = self._audit(rate=0.0)
        diff = diff_boundary_audit(old, new)
        self.assertEqual(diff["available"], "old")

    def test_zero_usable_is_unavailable(self):
        zero = self._audit(n_usable=0, n_problem=0, rate=None)
        diff = diff_boundary_audit(zero, zero)
        self.assertEqual(diff["available"], "neither")

    def test_rate_above_one_rejected(self):
        bad = self._audit(rate=7.5)
        diff = diff_boundary_audit(bad, bad)
        self.assertEqual(diff["available"], "neither")

    def test_nan_rate_rejected(self):
        bad = self._audit(rate=float("nan"))
        diff = diff_boundary_audit(bad, bad)
        self.assertEqual(diff["available"], "neither")

    def test_family_sum_mismatch_rejected(self):
        bad = self._audit()
        bad["per_family"]["alpha"]["n_usable"] = 9
        bad["per_family"]["alpha"]["rate"] = 5 / 9
        diff = diff_boundary_audit(bad, bad)
        self.assertEqual(diff["available"], "neither")

    def test_genuine_pair_compares(self):
        diff = diff_boundary_audit(self._audit(), self._audit(n_problem=2, rate=0.2))
        self.assertEqual(diff["available"], "both")
        self.assertTrue(diff["changed"])

    def test_section_recomputes_rate_and_withholds_certificate(self):
        forged = self._audit(rate=0.0)
        html = _boundary_audit_section({"boundary_audit": forged})
        self.assertNotIn("certificate", html)
        self.assertIn("50.0%", html)

    def test_section_certificate_only_on_recomputed_zero(self):
        genuine = self._audit(n_problem=0, rate=0.0)
        html = _boundary_audit_section({"boundary_audit": genuine})
        self.assertIn("certificate", html)


class HeldOutFloorTests(unittest.TestCase):
    """BH17-7: the floor recomputes from per-fixture minima."""

    def _floor(self, **overrides):
        floor = {
            "max_new_tokens": 16,
            "native_verdict": "compatible_on_fixture_set",
            "fixture_ids": ["h1", "h2"],
            "min_budget_per_fixture": [8, 9],
            "safe_budget_floor": 9,
            "budget_robust": False,
        }
        floor.update(overrides)
        return floor

    def test_forged_floor_one_rejected(self):
        bad = self._floor(safe_budget_floor=1, budget_robust=True)
        diff = diff_held_out_floor(bad, bad)
        self.assertEqual(diff["available"], "neither")

    def test_zero_fixtures_rejected(self):
        bad = self._floor(
            fixture_ids=[], min_budget_per_fixture=[], safe_budget_floor=1, budget_robust=True
        )
        diff = diff_held_out_floor(bad, bad)
        self.assertEqual(diff["available"], "neither")

    def test_negative_floor_rejected(self):
        bad = self._floor(safe_budget_floor=-5)
        diff = diff_held_out_floor(bad, bad)
        self.assertEqual(diff["available"], "neither")

    def test_failed_verdict_requires_a_missing_minimum(self):
        bad = self._floor(
            native_verdict="held_out_failed", safe_budget_floor=None, budget_robust=True
        )
        diff = diff_held_out_floor(bad, bad)
        self.assertEqual(diff["available"], "neither")

    def test_genuine_pair_compares(self):
        diff = diff_held_out_floor(
            self._floor(),
            self._floor(min_budget_per_fixture=[1, 1], safe_budget_floor=1, budget_robust=True),
        )
        self.assertEqual(diff["available"], "both")
        self.assertTrue(diff["changed"])

    def test_callout_robust_claim_requires_floor_one(self):
        forged = self._floor(budget_robust=True)
        html = _held_out_floor_callout(forged)
        self.assertNotIn("passes at every token budget", html)

    def test_callout_huge_floor_renders_nothing(self):
        self.assertEqual(_held_out_floor_callout(self._floor(safe_budget_floor=10**5000)), "")

    def test_callout_failed_with_floor_renders_nothing(self):
        forged = self._floor(native_verdict="held_out_failed")
        self.assertEqual(_held_out_floor_callout(forged), "")


class ChartTests(unittest.TestCase):
    """BH17-10/11/12: bounded magnitudes, bidi-stripped names, honest axes."""

    def test_huge_max_tokens_chart_empty(self):
        frontier = _frontier([])
        frontier["max_new_tokens"] = 10**5000
        self.assertEqual(_frontier_chart_svg(frontier), "")

    def test_foreign_max_tokens_charts_but_digit_unsafe_max_empty(self):
        # The chart bound is digit-safety (BH17-10), not the
        # producer cap: a foreign sweep maximum charts exactly.
        frontier = _frontier([], max_tokens=10**9)
        self.assertIn("<svg", _frontier_chart_svg(frontier))
        frontier = _frontier([], max_tokens=10**5000)
        self.assertEqual(_frontier_chart_svg(frontier), "")

    def test_huge_full_pass_budget_not_rendered(self):
        frontier = _frontier([])
        frontier["candidates"]["alpha"]["full_pass_budget"] = 10**5000
        svg = _frontier_chart_svg(frontier)
        self.assertIn("never fully passes", svg)

    def test_bidi_controls_stripped_from_names(self):
        frontier = _frontier([])
        frontier["candidates"] = {"al\u202epha": frontier["candidates"]["alpha"]}
        svg = _frontier_chart_svg(frontier)
        self.assertNotIn("\u202e", svg)

    def test_bidi_controls_stripped_from_spark_table(self):
        frontier = _frontier([])
        frontier["candidates"] = {"al\u202epha": frontier["candidates"]["alpha"]}
        html = _frontier_spark_table(frontier)
        self.assertNotIn("\u202e", html)

    def test_aria_names_first_step_budget(self):
        frontier = _frontier([])
        frontier["candidates"]["alpha"]["pass_steps"] = [[5, 2]]
        svg = _frontier_chart_svg(frontier)
        self.assertIn("2 passing at budget 5", svg)
        self.assertNotIn("passing at budget 1", svg)

    def test_margin_chart_names_leading_tie_segment(self):
        frontier = _frontier([])
        frontier["candidates"]["alpha"]["pass_steps"] = [[5, 2]]
        frontier["candidates"]["beta"] = {
            "fixture_ids": ["f1", "f2"],
            "pass_steps": [[5, 1]],
            "full_pass_budget": None,
            "min_budget_per_fixture": [5, None],
        }
        svg = _margin_chart_svg(frontier)
        self.assertIn("budgets 1\u20135: leader tied, margin 0", svg)

    def test_spark_counts_bounded_by_fixture_total(self):
        frontier = _frontier([])
        frontier["candidates"]["alpha"]["min_budget_per_fixture"] = [1, 1, 1]
        html = _frontier_spark_table(frontier)
        # Malformed minima degrade to a zeroed row (cycle132
        # degradation); the count never exceeds the total.
        self.assertIn("pass count 0 to 0 of 2", html)

    def test_spark_huge_full_pass_budget_dashed(self):
        frontier = _frontier([])
        frontier["candidates"]["alpha"]["full_pass_budget"] = 10**5000
        html = _frontier_spark_table(frontier)
        self.assertIn("\u2014", html)

    def test_out_of_range_decision_point_skipped_not_clamped(self):
        frontier = _frontier([])
        frontier["decision_steps"] = [[50, "selected", "alpha"]]
        svg = _frontier_chart_svg(frontier)
        self.assertNotIn("decision selected at budgets", svg)


class RobustnessTests(unittest.TestCase):
    """BH17-8/9/10: shape-before-consumption and bounded rendering work."""

    def test_token_overhead_scalar_search_does_not_raise(self):
        result = token_overhead({"search": 5})
        self.assertEqual(result["per_candidate"], {})

    def test_token_overhead_scalar_observations_does_not_raise(self):
        result = token_overhead({"search": [{"format": {"name": "a"}, "observations": 5}]})
        self.assertIn("a", result["per_candidate"])

    def test_compact_huge_int_placeholder(self):
        text = _compact({"n": 10**5000})
        self.assertIn("bits", text)

    def test_flip_attribution_scales_subquadratically(self):
        # 6000 raw spans (2048 merged) x 40000 raw decision points
        # inside the producer sweep bound: the pre-fix per-span
        # scan measured ~11 s at 8000x8000 (wave-17 report) and a
        # per-span raw scan here costs ~10^8 iterations; the
        # merged-span bisect lookup renders in well under the
        # bound.
        n = 6000
        frontier = _frontier(
            [[2 * (i % 2048) + 1, 2 * (i % 2048) + 1] for i in range(n)],
            max_tokens=4096,
        )
        frontier["decision_steps"] = [
            [2 * (i % 2048) + 1, "no_candidate", None] for i in range(40000)
        ]
        start = time.monotonic()
        html = _frontier_section({"budget_frontier": frontier})
        elapsed = time.monotonic() - start
        self.assertLess(elapsed, 2.0)
        self.assertIn("budgets 1&ndash;1", html)


class ValidatorBranchTests(unittest.TestCase):
    """BH17-1..7 reject branches: every malformed recorded field
    makes its side unavailable, never comparable."""

    def _held(self, **overrides):
        payload = {
            "native_verdict": "compatible_on_fixture_set",
            "max_new_tokens": 10,
            "fixture_ids": ["h1", "h2"],
            "min_budget_per_fixture": [1, 5],
            "safe_budget_floor": 5,
            "budget_robust": False,
        }
        payload.update(overrides)
        return payload

    def test_frontier_reject_branches(self):
        cases = {}

        def case(name, mutate):
            frontier = _frontier([])
            mutate(frontier)
            cases[name] = frontier

        case("digit_unsafe_max", lambda f: f.update(max_new_tokens=10**5000))
        case("native_decision_type", lambda f: f.update(native_decision=5))
        case("native_winner_type", lambda f: f.update(native_winner=5))
        case("candidate_not_dict", lambda f: f["candidates"].update(alpha=5))
        case(
            "full_pass_out_of_range",
            lambda f: f["candidates"]["alpha"].update(full_pass_budget=99),
        )
        case(
            "mins_length_mismatch",
            lambda f: f["candidates"]["alpha"].update(min_budget_per_fixture=[1]),
        )
        case("decision_steps_not_list", lambda f: f.update(decision_steps=5))
        case(
            "decision_entry_malformed",
            lambda f: f.update(decision_steps=[[1, "selected"]]),
        )
        case("attribution_not_list", lambda f: f.update(flip_attribution=5))
        case(
            "attribution_span_malformed",
            lambda f: f.update(flip_attribution=[{"span": [3, 2], "crossings": []}]),
        )
        case(
            "crossings_not_list",
            lambda f: f.update(flip_attribution=[{"span": [1, 2], "crossings": 5}]),
        )
        case(
            "crossing_not_dict",
            lambda f: f.update(flip_attribution=[{"span": [1, 2], "crossings": [5]}]),
        )
        for name, frontier in cases.items():
            with self.subTest(case=name):
                diff = diff_frontiers(frontier, _frontier([]))
                self.assertEqual(diff["available"], "new")

    def test_frontier_point_cap_rejected(self):
        frontier = _frontier([], max_tokens=200_000)
        frontier["candidates"]["alpha"]["pass_steps"] = [[i, 0] for i in range(1, 100_002)]
        diff = diff_frontiers(frontier, _frontier([]))
        self.assertEqual(diff["available"], "new")

    def test_held_floor_reject_branches(self):
        cases = {
            "digit_unsafe_max": self._held(max_new_tokens=10**5000),
            "min_out_of_range": self._held(min_budget_per_fixture=[1, 99]),
            "robust_not_bool": self._held(budget_robust="yes"),
            "compatible_with_missing_min": self._held(
                min_budget_per_fixture=[1, None], safe_budget_floor=1, budget_robust=True
            ),
        }
        missing_floor = self._held()
        del missing_floor["safe_budget_floor"]
        cases["floor_absent"] = missing_floor
        for name, payload in cases.items():
            with self.subTest(case=name):
                diff = diff_held_out_floor(self._held(), payload)
                self.assertEqual(diff["available"], "old")

    def test_boundary_reject_branches(self):
        def audit():
            return {
                "available": True,
                "n_observations": 12,
                "n_usable": 10,
                "n_unusable": 2,
                "n_problem": 5,
                "overall_rate": 0.5,
                "per_candidate": {
                    "alpha": {
                        "n_observations": 12,
                        "n_usable": 10,
                        "n_problem": 5,
                        "rate": 0.5,
                    }
                },
                "per_family": {"alpha": {"n_usable": 10, "n_problem": 5, "rate": 0.5}},
            }

        def mutated(name, mutate):
            payload = audit()
            mutate(payload)
            return name, payload

        cases = dict(
            [
                mutated("count_not_int", lambda p: p.update(n_usable="10")),
                mutated("problem_above_usable", lambda p: p.update(n_problem=11)),
                mutated("unusable_mismatch", lambda p: p.update(n_unusable=3)),
                mutated("per_candidate_not_dict", lambda p: p.update(per_candidate=5)),
                mutated(
                    "candidate_entry_not_dict",
                    lambda p: p["per_candidate"].update(alpha=5),
                ),
                mutated(
                    "candidate_count_not_int",
                    lambda p: p["per_candidate"]["alpha"].update(n_usable="10"),
                ),
                mutated(
                    "candidate_ordering",
                    lambda p: p["per_candidate"]["alpha"].update(n_problem=11),
                ),
                mutated(
                    "candidate_rate_forged",
                    lambda p: p["per_candidate"]["alpha"].update(rate=0.0),
                ),
                mutated(
                    "candidate_totals_mismatch",
                    lambda p: p["per_candidate"]["alpha"].update(n_observations=11),
                ),
                mutated("family_entry_not_dict", lambda p: p["per_family"].update(alpha=5)),
                mutated(
                    "family_count_not_int",
                    lambda p: p["per_family"]["alpha"].update(n_usable="10"),
                ),
                mutated(
                    "family_ordering",
                    lambda p: p["per_family"]["alpha"].update(n_problem=11),
                ),
            ]
        )
        for name, payload in cases.items():
            with self.subTest(case=name):
                diff = diff_boundary_audit(audit(), payload)
                self.assertEqual(diff["available"], "old")

    def test_recorded_none_floor_fallback(self):
        frontier = _frontier([], stored_floor=None)
        del frontier["flip_ranges"]
        self.assertIsNone(safe_budget_floor(frontier))

    def test_render_summary_names_dropped_entries(self):
        from model_protocol_lab.diffreports import diff_reports, render_summary

        def result(search):
            return {
                "decision": "no_candidate",
                "selected_candidate": None,
                "search": search,
            }

        valid = {
            "format": {"name": "a"},
            "summary": {
                "planned": 1,
                "attempted": 1,
                "exact_and_boundary_passes": 0,
                "rate": 0.0,
                "aggregate_eligible": True,
                "status": "completed",
            },
            "observations": [
                {
                    "fixture": "f1",
                    "status": "completed",
                    "exact_match": False,
                    "boundary_found": False,
                }
            ],
        }
        diff = diff_reports(result([valid, "junk"]), result([valid]))
        self.assertIn("Dropped search entries", render_summary(diff))

    def test_chart_wrappers_degrade_on_unusable_frontier(self):
        from model_protocol_lab.reporting import (
            _frontier_candidate_colors,
            _frontier_chart_svg_block,
            _margin_chart_svg_block,
        )

        empty = {"max_new_tokens": 10, "candidates": {}}
        self.assertEqual(_margin_chart_svg_block(empty), "")
        self.assertEqual(_frontier_chart_svg_block(empty), "")
        self.assertEqual(_frontier_candidate_colors(empty), {})

    def test_chart_skips_non_dict_candidate(self):
        frontier = _frontier([])
        frontier["candidates"]["junk"] = 5
        self.assertIn("<svg", _frontier_chart_svg(frontier))

    def test_section_skips_non_dict_crossing(self):
        frontier = _frontier([[2, 5]])
        frontier["flip_attribution"] = [
            {
                "span": [2, 5],
                "crossings": [
                    "junk",
                    {"candidate": "alpha", "fixture": "f2", "min_budget": 5},
                ],
            }
        ]
        html = _frontier_section({"budget_frontier": frontier})
        self.assertIn("f2", html)

    def test_cli_result_search_shape_gate(self):
        from model_protocol_lab.cli import _result_search

        self.assertEqual(_result_search({"search": [1]}), [1])
        self.assertEqual(_result_search({"search": 5}), [])
        self.assertEqual(_result_search({}), [])


if __name__ == "__main__":
    unittest.main()
