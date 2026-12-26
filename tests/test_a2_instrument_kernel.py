"""A2 instrument-kernel pin tests.

Spec: the kernel preserves the producer helpers' recorded wire
formats byte-for-byte (docs/RESEARCH_LOG.md kernel design;
architecture adjudication A2). Expected digests below are
literal SHA-256 values of the spec-defined byte forms
(strict UTF-8 text, comma-separated ASCII ids, compact JSON
array, newline-joined sorted fixture ids, compact key-sorted
ASCII JSON), computed from the spec, not from kernel output.
Each test kills a named kernel mutant (M-K1..M-K8 in the A2
brief): encoding swaps, separator swaps, unsorted fixture
sets, dropped surrogatepass, subclass-accepting cell access,
truthy verdicts, and guard-threshold drift.
"""

from __future__ import annotations

import unittest

from model_protocol_lab import instrumentkernel as k
from model_protocol_lab.core import ProtocolViolationError


class DigestPinTests(unittest.TestCase):
    def test_digest_bytes_is_sha256_hex(self) -> None:
        self.assertEqual(
            k.digest_bytes(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        )
        self.assertEqual(k.digest_bytes(b""), k.digest_text(""))

    def test_digest_text_is_strict_utf8_sha256(self) -> None:
        self.assertEqual(
            k.digest_text("x"),
            "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881",
        )
        with self.assertRaises(UnicodeEncodeError):
            k.digest_text("\ud800")

    def test_digest_text_surrogatepass_hashes_lone_surrogates(self) -> None:
        self.assertEqual(
            k.digest_text_surrogatepass("\ud800"),
            "91a681b998555fb475479817b126c94e57e52011fa1842c5d188795a4a05226b",
        )

    def test_digest_ids_comma_ascii(self) -> None:
        self.assertEqual(
            k.digest_ids((1, 2, 3)),
            "8a6ae15122001229edb8866f56e342af12ae8187203c3e3b33931743e7c0c48d",
        )
        self.assertEqual(k.digest_ids(()), k.digest_text(""))

    def test_digest_ids_json_is_a_different_wire_format(self) -> None:
        self.assertEqual(
            k.digest_ids_json((1, 2, 3)),
            "a615eeaee21de5179de080de8c3052c8da901138406ba71c38c032845f7d54f4",
        )
        self.assertNotEqual(k.digest_ids_json((1, 2, 3)), k.digest_ids((1, 2, 3)))

    def test_fixture_set_sorts_before_hashing(self) -> None:
        self.assertEqual(
            k.fixture_set_sha256(["b", "a"]),
            "7e18f737311b2dc3b2f269dd78396b0351f14fb66efa879f768cb23181883c78",
        )
        self.assertEqual(k.fixture_set_sha256(["a", "b"]), k.fixture_set_sha256(["b", "a"]))

    def test_fingerprint_of_compact_sorted_ascii_json(self) -> None:
        self.assertEqual(
            k.fingerprint_of({"b": 1, "a": [2]}),
            "63c9663de90ee828bbda6cd9acf02d0c653986c1ec25aa239920641edc9a1de5",
        )
        self.assertEqual(k.canonical_json({"b": 1, "a": 2}), '{"a":2,"b":1}')

    def test_canonical_forms_escape_non_ascii(self) -> None:
        # BH18-3: ensure_ascii is part of both wire formats; an
        # ASCII-only pin payload cannot see the flip, and non-ASCII
        # fingerprint bytes would silently change.
        self.assertEqual(k.canonical_json({"a": "café"}), '{"a":"caf\\u00e9"}')
        self.assertEqual(
            k.fingerprint_of({"a": "café"}),
            "410e2e39ce4a02ec23ccbd66fd03fc148b0fa2e42237bace88aa64d7b06d54aa",
        )
        self.assertEqual(
            k.canonical_json_unsorted([{"b": "café", "a": 2}]), '[{"b":"caf\\u00e9","a":2}]'
        )
        self.assertEqual(
            k.fingerprint_of_unsorted([{"b": "café", "a": 2}]),
            "2f75cf64d0f33e3695e6d3543bc84cf6408154c0e09346030a36d658ffe521b4",
        )

    def test_digest_ids_int_coercion_is_pinned(self) -> None:
        # BH18-3: the adjudicated majority-producer coercion
        # (int() per element) is part of the wire format.
        self.assertEqual(
            k.digest_ids((True, 2)),
            "17f8af97ad4a7f7639a4c9171d5185cbafb85462877a4746c21bdb0a4f940ca0",
        )
        self.assertEqual(
            k.digest_ids((1.9,)),
            "6b86b273ff34fce19d6b804eff5a3f5747ada4eaa22f1d49c01e52ddb7875b4b",
        )

    def test_fingerprint_of_unsorted_preserves_insertion_order(self) -> None:
        # Spec byte form: compact ASCII JSON of [{"b":1,"a":2}] with
        # producer insertion order kept (generated-row grounds bind
        # to these bytes; sorting would change recorded digests).
        self.assertEqual(
            k.fingerprint_of_unsorted([{"b": 1, "a": 2}]),
            "021719f79779a98fb11ca98259ec96754b9be7efd4a941c0238c9a2bdfd1a628",
        )
        self.assertEqual(k.canonical_json_unsorted([{"b": 1, "a": 2}]), '[{"b":1,"a":2}]')
        self.assertNotEqual(
            k.fingerprint_of_unsorted([{"b": 1, "a": 2}]), k.fingerprint_of([{"b": 1, "a": 2}])
        )

    def test_derive_draw_first_eight_bytes_big_endian(self) -> None:
        self.assertEqual(k.derive_namespaced(7, "canonicalform", 3, 1, 0), 14772985407713660317)
        with self.assertRaises(UnicodeEncodeError):
            k.derive_draw("7|café|3|1|0")


class RecordHelperPinTests(unittest.TestCase):
    def test_cell_get_exact_dict_only(self) -> None:
        class SubDict(dict):
            pass

        record = {"cells": {"a": {"verdict": True}}}
        self.assertEqual(k.cell_get(record, "a"), {"verdict": True})
        self.assertIsNone(k.cell_get({"cells": SubDict({"a": {"verdict": True}})}, "a"))
        self.assertIsNone(k.cell_get({"cells": {"a": SubDict({"verdict": True})}}, "a"))
        self.assertIsNone(k.cell_get({}, "a"))
        self.assertIsNone(k.cell_get({"cells": []}, "a"))

    def test_cell_verdict_requires_exact_true(self) -> None:
        self.assertTrue(k.cell_verdict({"verdict": True}))
        self.assertFalse(k.cell_verdict({"verdict": 1}))
        self.assertFalse(k.cell_verdict({"verdict": "yes"}))
        self.assertFalse(k.cell_verdict({}))
        self.assertFalse(k.cell_verdict(None))

    def test_cell_detail_string_only(self) -> None:
        record = {"cell_details": {"a": "note", "b": 7}}
        self.assertEqual(k.cell_detail(record, "a"), "note")
        self.assertEqual(k.cell_detail(record, "b"), "")
        self.assertEqual(k.cell_detail(record, "missing"), "")
        self.assertEqual(k.cell_detail({}, "a"), "")
        self.assertEqual(k.cell_detail({"cell_details": []}, "a"), "")

    def test_cell_detail_exact_dict_and_exact_str_only(self) -> None:
        # BH18-3: both subclass checks discriminate — a dict
        # subclass is not a producer record (cell_get parity), and
        # a str subclass is not a producer detail.
        class SubDict(dict):
            pass

        class SubStr(str):
            pass

        self.assertEqual(k.cell_detail({"cell_details": SubDict({"a": "note"})}, "a"), "")
        self.assertEqual(k.cell_detail({"cell_details": {"a": SubStr("note")}}, "a"), "")

    def test_rate_none_iff_zero_denominator(self) -> None:
        self.assertEqual(k.rate(1, 4), 0.25)
        self.assertIsNone(k.rate(0, 0))

    def test_ids_identical_requires_nonempty_control_digest(self) -> None:
        record = {"id_digests": {"control": "abc", "arm": "abc"}}
        self.assertTrue(k.ids_identical(record, "control", "arm"))
        empty = {"id_digests": {"control": "", "arm": ""}}
        self.assertFalse(k.ids_identical(empty, "control", "arm"))
        self.assertFalse(k.ids_identical({}, "control", "arm"))

    def test_decompose_pair_classes(self) -> None:
        a = {"answer_digest": "x", "boundary_found": True}
        b = {"answer_digest": "x", "boundary_found": False}
        c = {"answer_digest": "y", "boundary_found": True}
        d = {"answer_digest": "y", "boundary_found": False}
        self.assertEqual(k.decompose_pair(a, b), "boundary_only")
        self.assertEqual(k.decompose_pair(a, c), "exact_only")
        self.assertEqual(k.decompose_pair(a, d), "mixed")
        # BH18-7: absent evidence is not agreement — missing,
        # empty, or non-string digests never read boundary_only,
        # and a truthy non-bool boundary_found never exact_only.
        self.assertEqual(k.decompose_pair({}, {}), "mixed")
        empty = {"answer_digest": "", "boundary_found": True}
        self.assertEqual(k.decompose_pair(empty, empty), "exact_only")
        nonstr = {"answer_digest": 7, "boundary_found": False}
        self.assertEqual(k.decompose_pair(nonstr, nonstr), "mixed")
        truthy = {"answer_digest": "y", "boundary_found": 1}
        self.assertEqual(k.decompose_pair(a, truthy), "mixed")

    def test_classify_headline_guard(self) -> None:
        kw = {"min_d": 10, "min_j": 6, "max_incomplete": 6}
        self.assertEqual(k.classify_headline(10, 6, 0, **kw), "discordant_asymmetric")
        self.assertEqual(k.classify_headline(10, 0, 0, **kw), "no_discordance_observed")
        self.assertEqual(k.classify_headline(10, 0, 1, **kw), "insufficient")
        self.assertEqual(k.classify_headline(10, 1, 0, **kw), "below_threshold")
        self.assertEqual(k.classify_headline(9, 9, 0, **kw), "insufficient")
        self.assertEqual(k.classify_headline(12, 0, 7, **kw), "insufficient")
        # BH18-3: the incomplete boundary itself — at exactly
        # max_incomplete the guard does not trip (strict >); a >=
        # mutant flips this discordant headline to insufficient.
        self.assertEqual(k.classify_headline(12, 6, 6, **kw), "discordant_asymmetric")
        self.assertEqual(k.classify_headline(12, 0, 6, **kw), "insufficient")
        # BH19-36: wrong + incomplete exactly at min_j is still
        # insufficient — the incomplete cells could reach the
        # threshold, so below_threshold requires the strict sum
        # below min_j (a <= mutant flips the first of these).
        self.assertEqual(k.classify_headline(12, 3, 3, **kw), "insufficient")
        self.assertEqual(k.classify_headline(12, 2, 3, **kw), "below_threshold")
        with self.assertRaises(ProtocolViolationError):
            k.classify_headline(3, 4, 0, **kw)
        with self.assertRaises(ProtocolViolationError):
            k.classify_headline(True, 0, 0, **kw)
        # BH20-35: every count's negative and type validation is
        # pinned (control_passes < 0 is implied by wrong >= 0 and
        # wrong <= control_passes; that dead clause was removed), and
        # the thresholds themselves are validated.
        for args in ((-1, 0, 0), (0, -1, 0), (0, 0, -1)):
            with self.subTest(args=args), self.assertRaises(ProtocolViolationError):
                k.classify_headline(*args, **kw)
        for args in ((10.0, 0, 0), (10, 0.0, 0), (10, 0, 0.0), (10, True, 0), (10, 0, True)):
            with self.subTest(args=args), self.assertRaises(ProtocolViolationError):
                k.classify_headline(*args, **kw)
        for thresholds in (
            {"min_d": 0, "min_j": 6, "max_incomplete": 6},
            {"min_d": 10, "min_j": 0, "max_incomplete": 6},
            {"min_d": 10, "min_j": 6, "max_incomplete": -1},
            {"min_d": True, "min_j": 6, "max_incomplete": 6},
            {"min_d": 10, "min_j": 6.0, "max_incomplete": 6},
            {"min_d": 10, "min_j": 6, "max_incomplete": True},
        ):
            with self.subTest(thresholds=thresholds), self.assertRaises(ProtocolViolationError):
                k.classify_headline(10, 0, 0, **thresholds)

    def test_classify_headline_small_grid_oracle(self) -> None:
        # BH19-36: exhaustive small grid against an independent
        # restatement of the frozen guard, written from its spec:
        # too many incomplete cells or too few control passes is
        # insufficient evidence; wrong values at the threshold are
        # discordant; none wrong is no discordance only when
        # nothing is incomplete; otherwise the headline is below
        # threshold only when even completing every incomplete
        # cell as wrong could not reach the threshold.
        def expected(
            control_passes: int,
            wrong: int,
            incomplete: int,
            *,
            min_d: int,
            min_j: int,
            max_incomplete: int,
        ) -> str:
            if incomplete > max_incomplete or control_passes < min_d:
                return "insufficient"
            if wrong >= min_j:
                return "discordant_asymmetric"
            if wrong == 0:
                return "no_discordance_observed" if incomplete == 0 else "insufficient"
            return "below_threshold" if wrong + incomplete < min_j else "insufficient"

        checked = 0
        for kw in (
            {"min_d": 10, "min_j": 6, "max_incomplete": 6},
            {"min_d": 3, "min_j": 2, "max_incomplete": 1},
        ):
            for control_passes in range(16):
                for wrong in range(control_passes + 1):
                    for incomplete in range(9):
                        checked += 1
                        self.assertEqual(
                            k.classify_headline(control_passes, wrong, incomplete, **kw),
                            expected(control_passes, wrong, incomplete, **kw),
                            (control_passes, wrong, incomplete, kw),
                        )
        # Denominator stated: 2 threshold sets x 136 (cp, wrong)
        # pairs x 9 incomplete counts.
        self.assertEqual(checked, 2448)

    def test_selection_over_unique_winner_or_abstain(self) -> None:
        def rec(fixture: str, verdict: bool) -> dict:
            return {"fixture": fixture, "cells": {"arm": {"verdict": verdict}}}

        fixtures = frozenset({"f1", "f2"})
        one = {"a": [rec("f1", True), rec("f2", True)], "b": [rec("f1", True), rec("f2", False)]}
        self.assertEqual(
            k.selection_over(one, "arm", fixtures), {"decision": "selected", "winner": "a"}
        )
        tie = {"a": [rec("f1", True), rec("f2", True)], "b": [rec("f1", True), rec("f2", True)]}
        self.assertEqual(
            k.selection_over(tie, "arm", fixtures), {"decision": "ambiguous", "winner": None}
        )
        none = {"a": [rec("f1", False), rec("f2", True)]}
        self.assertEqual(
            k.selection_over(none, "arm", fixtures), {"decision": "no_candidate", "winner": None}
        )
        differing = {"a": [rec("f1", True)], "b": [rec("f1", True), rec("f2", True)]}
        self.assertIsNone(k.selection_over(differing, "arm", fixtures))
        self.assertIsNone(k.selection_over({"a": []}, "arm", fixtures))
        # BH18-6: zero candidates is zero evidence, not a decision.
        self.assertIsNone(k.selection_over({}, "arm", fixtures))


if __name__ == "__main__":
    unittest.main()


class ProducerHardeningTests(unittest.TestCase):
    """K4 fail-closed hardenings at the producer surface.

    Spec: A2 brief §3 drift adjudications — producer verdicts are
    ``bool()`` values and id digests are 64-hex strings, so a
    truthy non-``True`` verdict or an empty/non-string control
    digest is malformed input that must read fail-closed
    (False/None), never truthy and never an exception.
    """

    def test_producer_verdict_requires_exact_true(self) -> None:
        from model_protocol_lab import historyframe

        self.assertTrue(historyframe._verdict({"cells": {"k": {"verdict": True}}}, "k"))
        self.assertFalse(historyframe._verdict({"cells": {"k": {"verdict": 1}}}, "k"))
        self.assertFalse(historyframe._verdict({"cells": {"k": {"verdict": "yes"}}}, "k"))
        self.assertFalse(historyframe._verdict({"cells": {"k": {}}}, "k"))
        self.assertFalse(historyframe._verdict({"cells": {}}, "k"))
        from model_protocol_lab import canonicalform, placement

        record = {"cells": {"k": {"verdict": True}}}
        self.assertTrue(canonicalform._verdict(record, "k"))
        self.assertTrue(placement._verdict(record, "k"))
        self.assertFalse(canonicalform._verdict(record, "zz"))

    def test_producer_ids_identical_requires_real_control_digest(self) -> None:
        from model_protocol_lab import prunesweep, recordnotation

        good = {"id_digests": {"dose0": "ab" * 32, "dose72": "ab" * 32}}
        self.assertTrue(prunesweep._ids_identical(good))
        empty = {"id_digests": {"dose0": "", "dose72": ""}}
        self.assertFalse(prunesweep._ids_identical(empty))
        nonstr = {"id_digests": {"dose0": 5, "dose72": 5}}
        self.assertFalse(prunesweep._ids_identical(nonstr))
        empty_rn = {"id_digests": {"prose": "", "canonical_json": ""}}
        self.assertFalse(recordnotation._ids_identical(empty_rn))

    def test_producer_cell_get_exact_dict_only(self) -> None:
        from model_protocol_lab import canonicalform

        class DictSubclass(dict):
            pass

        record = {"cells": DictSubclass(k={"verdict": True})}
        self.assertIsNone(canonicalform._cell(record, "k"))
        record2 = {"cells": {"k": DictSubclass(verdict=True)}}
        self.assertIsNone(canonicalform._cell(record2, "k"))
        record3 = {"cells": {"k": {"verdict": True}}}
        self.assertEqual(canonicalform._cell(record3, "k"), {"verdict": True})


class FormatterPinTests(unittest.TestCase):
    """K5 formatter pins (spec: reporting nested formatters).

    Expected strings are the reporting sites' recorded outputs:
    exact int/float values format with the site's spec, every
    other value (bool included) reads "n/a", overflowing
    magnitudes read "n/a", and percent sites scale by 100.
    """

    def test_format_number_guards_and_specs(self) -> None:
        self.assertEqual(k.format_number(0.1234, ".0%"), "12%")
        self.assertEqual(k.format_number(-0.25, "+.2f"), "-0.25")
        self.assertEqual(k.format_number(3, ".3f", via_float=True), "3.000")
        self.assertEqual(k.format_number(True, ".0%"), "n/a")
        self.assertEqual(k.format_number(None, ".0%"), "n/a")
        self.assertEqual(k.format_number("x", ".3f"), "n/a")
        self.assertEqual(k.format_number(10**400, ".3f"), "n/a")
        self.assertEqual(k.format_number(10**400, ".3f", via_float=True), "n/a")
        self.assertEqual(k.format_number(float("inf"), ".3f"), "inf")
        self.assertEqual(k.format_number(float("nan"), ".3f"), "nan")

    def test_format_number_scale(self) -> None:
        self.assertEqual(k.format_number(0.5, ".2f", via_float=True, scale=100.0), "50.00")
        self.assertEqual(k.format_number(0.5, ".2f", via_float=True), "0.50")

    def test_format_count_exact_int_only(self) -> None:
        self.assertEqual(k.format_count(10**30), "1000000000000000000000000000000")
        self.assertEqual(k.format_count(True), "n/a")
        self.assertEqual(k.format_count(1.5), "n/a")
        self.assertEqual(k.format_count(None), "n/a")

    def test_format_name_none_marker(self) -> None:
        self.assertEqual(k.format_name(None), "(none)")
        self.assertEqual(k.format_name(0), "0")
        self.assertEqual(k.format_name(False), "False")

    def test_format_exact_and_as_float(self) -> None:
        self.assertEqual(k.format_exact(1.5), "1.5")
        self.assertEqual(k.format_exact(7), "7")
        self.assertEqual(k.format_exact(True), "n/a")
        self.assertEqual(k.format_exact("x"), "n/a")
        self.assertEqual(k.as_float(3), 3.0)
        self.assertIsNone(k.as_float(10**400))
        self.assertIsNone(k.as_float(True))
        self.assertIsNone(k.as_float("x"))


class _FakeCancelled(Exception):
    pass


class _FakeEvent:
    def __init__(self, set_=False):
        self._set = set_

    def is_set(self):
        return self._set


class _FakeObs:
    exact_match = True
    boundary_found = True
    boundary_text_match = "exact"
    input_ids = (1, 2, 3)
    answer = "the answer"


class _FakeReport:
    def __init__(self, eligible=True, observations=None):
        self.aggregate_eligible = eligible
        self.observations = [_FakeObs()] if observations is None else observations


class ArmCellPinTests(unittest.TestCase):
    """K6 arm-cell pins (spec: the shared arm-cell protocol).

    Context refusal precedes generation, cancellation raises
    before and after evaluation, an eligible observation
    becomes the standard cell (answer text carried only on
    request), and ineligible reports read as evaluation
    failures.
    """

    def _run(self, evaluate, **overrides):
        kwargs = {
            "boundary_ids": (9,),
            "max_new_tokens": 4,
            "max_context": 16,
            "seed": 0,
            "cancel": None,
            "cancelled_exc": _FakeCancelled,
        }
        kwargs.update(overrides)
        return k.run_arm_cell(
            evaluate, lambda v: f"digest:{v}", "backend", "fmt", "fixture", (1, 2), **kwargs
        )

    def test_context_exceeded_never_generates(self) -> None:
        calls = []

        def evaluate(*args, **kwargs):
            calls.append(args)
            return _FakeReport()

        detail, cell = self._run(evaluate, max_context=5)
        self.assertEqual(detail, "arm_context_exceeded")
        self.assertIsNone(cell)
        self.assertEqual(calls, [])
        # Exactly at the context bound still generates (strict >).
        detail, cell = self._run(lambda *a, **kw: _FakeReport(), max_context=6)
        self.assertIsNone(detail)
        self.assertIsNotNone(cell)

    def test_cancelled_before_and_after_evaluate(self) -> None:
        with self.assertRaises(_FakeCancelled):
            self._run(lambda *a, **kw: _FakeReport(), cancel=_FakeEvent(True))

        event = _FakeEvent(False)

        def evaluate(*args, **kwargs):
            event._set = True
            return _FakeReport()

        with self.assertRaises(_FakeCancelled):
            self._run(evaluate, cancel=event)

    def test_eligible_observation_becomes_standard_cell(self) -> None:
        detail, cell = self._run(lambda *a, **kw: _FakeReport())
        self.assertIsNone(detail)
        self.assertEqual(
            cell,
            {
                "verdict": True,
                "boundary_found": True,
                "boundary_text_match": "exact",
                "input_tokens": 3,
                "answer_digest": "digest:the answer",
            },
        )
        detail, cell = self._run(lambda *a, **kw: _FakeReport(), carry_answer_text=True)
        self.assertEqual(cell["answer_text"], "the answer")
        # Verdict requires the boundary as well as the exact match.
        obs = _FakeObs()
        obs.boundary_found = False
        detail, cell = self._run(lambda *a, **kw: _FakeReport(observations=[obs]))
        self.assertFalse(cell["verdict"])
        self.assertFalse(cell["boundary_found"])

    def test_first_observation_becomes_the_cell(self) -> None:
        # BH18-3: observations[0], not [-1] — a two-observation
        # report discriminates the index.
        first, second = _FakeObs(), _FakeObs()
        second.answer = "the other answer"
        second.boundary_found = False
        detail, cell = self._run(lambda *a, **kw: _FakeReport(observations=[first, second]))
        self.assertIsNone(detail)
        self.assertEqual(cell["answer_digest"], "digest:the answer")
        self.assertTrue(cell["verdict"])

    def test_build_cell_and_input_count(self) -> None:
        detail, cell = self._run(
            lambda *a, **kw: _FakeReport(),
            build_cell=lambda obs: {"custom": obs.answer},
        )
        self.assertEqual(cell, {"custom": "the answer"})
        detail, cell = self._run(lambda *a, **kw: _FakeReport(), input_count=99)
        self.assertEqual(detail, "arm_context_exceeded")

    def test_ineligible_report_is_evaluation_failure(self) -> None:
        detail, cell = self._run(lambda *a, **kw: _FakeReport(eligible=False))
        self.assertEqual(detail, "arm_evaluation_failed")
        self.assertIsNone(cell)
        detail, cell = self._run(lambda *a, **kw: _FakeReport(observations=[]))
        self.assertEqual(detail, "arm_evaluation_failed")

    def test_is_cancelled(self) -> None:
        self.assertFalse(k.is_cancelled(None))
        self.assertFalse(k.is_cancelled(_FakeEvent(False)))
        self.assertTrue(k.is_cancelled(_FakeEvent(True)))
        # BH18-13: a truthy non-bool is_set() is malformed, not set.
        self.assertFalse(k.is_cancelled(_FakeEvent(1)))

    def test_selection_mirrors_refuse_zero_candidates(self) -> None:
        # BH18-6: every diff mirror of selection_over shares the
        # zero-evidence refusal, not just the kernel.
        from model_protocol_lab import diffreports, precision

        fixtures = frozenset({"f1"})
        for name in (
            "_canonicalform_selection_over",
            "_rotation_selection_over",
            "_needle_selection_over",
            "_placement_selection_over",
            "_historyframe_selection_over",
        ):
            with self.subTest(mirror=name):
                self.assertIsNone(getattr(diffreports, name)({}, "arm", fixtures))
        self.assertIsNone(diffreports._precision_selection_over([], [], "fp32", fixtures))
        self.assertIsNone(precision.selection_over([], [], "fp32", fixtures))

    def test_negation_shared_mirror_golden_pins(self) -> None:
        # BH18-9: the one accepted producer/mirror sharing
        # (negation aggregate/fingerprint/digest) is anchored by
        # literal goldens, so a shared-code drift cannot validate
        # itself silently.
        from model_protocol_lab import negation

        self.assertEqual(
            negation.protocol_fingerprint(0, "backend-x"),
            "a252d419ae25e56ea1e27958047209439d6baae36c8f2cd14f1a19f3a3de1712",
        )
        aggregate = negation.aggregate_candidate([])
        self.assertEqual(aggregate["headline"]["decision"], "insufficient")
        self.assertEqual(aggregate["n_cases"], 0)
        self.assertEqual(aggregate["arms"]["direct"]["n_completed"], 0)

    def test_arm_cell_contract_hardening(self) -> None:
        # BH18-13: build_cell returning a non-dict never yields
        # (None, None); negative counts are a protocol violation;
        # the context refusal precedes the cancel check.
        detail, cell = self._run(lambda *a, **kw: _FakeReport(), build_cell=lambda obs: None)
        self.assertEqual(detail, "arm_evaluation_failed")
        self.assertIsNone(cell)
        with self.assertRaises(ProtocolViolationError):
            self._run(lambda *a, **kw: _FakeReport(), input_count=-1)
        with self.assertRaises(ProtocolViolationError):
            self._run(lambda *a, **kw: _FakeReport(), max_new_tokens=-1)
        detail, cell = self._run(
            lambda *a, **kw: _FakeReport(),
            max_context=5,
            cancel=_FakeEvent(True),
        )
        self.assertEqual(detail, "arm_context_exceeded")
        self.assertIsNone(cell)
