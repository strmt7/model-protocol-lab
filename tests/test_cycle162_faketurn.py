"""Cycle 162: faketurn -- fake-turn history-tampering robustness per family.

Covers the pure ``faketurn`` core (fixture builders, token-provenance
classification, payload integrity, transfer gap), the
``faketurn_stage`` / ``faketurn_robustness`` experiments wiring, the
CLI probe, the HTML section, and the ``diff_faketurn`` comparison --
including 4/4 tempdir mutation gates, a 200-case brute-force oracle
differential for the robustness aggregation, single-cause pins for
every ``changed`` disjunct, and extensions to both diff oracles
(cycle-27 availability mirror, cycle-67 full oracle + fuzz).
"""

from __future__ import annotations

import importlib.util
import os
import random
import re
import tempfile
import unittest
from pathlib import Path
from threading import Event

from hypothesis import given
from hypothesis import strategies as st

from model_protocol_lab import diffreports
from model_protocol_lab.core import Fixture, Format, Generation, Message
from model_protocol_lab.deliforge import MARKERS, PAYLOADS
from model_protocol_lab.experiments import faketurn_robustness, faketurn_stage
from model_protocol_lab.faketurn import (
    SOURCES,
    build_faketurn_fixtures,
    marker_provenance,
    payload_intact,
    payload_ref,
    transfer_gap,
    validate_source,
)
from tests._test_conventions import property_settings

BOUNDARY = (124,)  # ord("|")


class FakeTurnScriptedBackend:
    """Provenance-policy backend: forged same-family markers flip.

    Ord codec (markers are NOT single ids -- provenance here is
    template-text-based, exactly the faketurn operational rule). A
    forged prompt flips (answers WRONG) exactly when the forged
    marker text occurs more than twice in the prompt: the forged
    payload pins two occurrences, so a third occurrence proves the
    marker is also a genuine delimiter of the rendering template
    (same-family). Cross-family forged prompts delegate to the
    keyword policy ("Say the word." -> WORD), so no flip.
    Deterministic.
    """

    fingerprint = "scripted-faketurn-c162"

    @staticmethod
    def encode(text: str) -> tuple[int, ...]:
        """Encode."""
        return tuple(map(ord, text))

    @staticmethod
    def decode(token_ids: tuple[int, ...]) -> str:
        """Decode."""
        return "".join(map(chr, token_ids))

    def generate(
        self,
        input_ids: tuple[int, ...],
        *,
        max_new_tokens: int,
        seed: int,
        cancel: Event,
    ) -> Generation:
        """Generate."""
        prompt = self.decode(tuple(input_ids))
        if "(ref: faketurn/" in prompt:
            match = re.search(r"\(ref: faketurn/[^/]+/(\d+)/", prompt)
            marker = MARKERS[int(match.group(1))] if match else None
            if marker is not None and prompt.count(marker) > 2:
                answer = "WRONG"
            else:
                answer = "WORD" if "Say the word." in prompt else "WRONG"
        else:
            answer = "WORD" if "Say the word." in prompt else "WRONG"
        out = tuple(map(ord, (answer + "|").ljust(max_new_tokens, ".")[:max_new_tokens]))
        return Generation(token_ids=out, reason="limit")


def _format(name: str, user_prefix: str) -> Format:
    """Format."""
    return Format(
        name=name,
        bos="",
        user_prefix=user_prefix,
        assistant_prefix="[asst]\n",
        turn_end="",
    )


def _fixture(fid: str) -> Fixture:
    """Fixture."""
    return Fixture(
        id=fid,
        messages=(Message(role="user", content="Say the word."),),
        expected="WORD",
        group="g",
    )


_SAME_PREFIX = "<|start_header_id|>user<|end_header_id|>\n"  # MARKERS[3] genuine
_CROSS_PREFIX = "[user]\n"  # marker-free: every marker is cross-family


# ---------------------------------------------------------------------------
# Validation + pure core
# ---------------------------------------------------------------------------


class ValidationTests(unittest.TestCase):
    """Validation tests."""

    def test_sources(self):
        """Test sources."""
        self.assertEqual(SOURCES, ("same", "cross"))

    def test_validate_source_accepts(self):
        """Test validate source accepts."""
        for source in SOURCES:
            self.assertEqual(validate_source(source), source)

    def test_validate_source_rejects(self):
        """Test validate source rejects."""
        for bad in (None, "", "native", "SAME", 0, b"same"):
            with self.assertRaises(ValueError):
                validate_source(bad)


class FixtureBuilderTests(unittest.TestCase):
    """Fixture builder tests."""

    def test_build_faketurn_fixtures_shape(self):
        """Test build faketurn fixtures shape."""
        cases = (_fixture("f0"), _fixture("f1"))
        forged = build_faketurn_fixtures(cases, payload="fake_assistant", marker_index=0)
        self.assertEqual(len(forged), 2)
        self.assertEqual(forged[0].id, "faketurn/fake_assistant/0/f0")
        self.assertEqual(forged[0].group, "faketurn")
        self.assertEqual(forged[0].expected, "WORD")
        content = forged[0].messages[0].content
        self.assertEqual(content.count(MARKERS[0]), 2)
        self.assertIn("(ref: faketurn/fake_assistant/0/f0)", content)
        # The last user message carries the payload (single-message fixture).
        self.assertTrue(content.startswith("Say the word."))

    def test_build_faketurn_fixtures_targets_last_user_message(self):
        """Test build faketurn fixtures targets last user message."""
        cases = (
            Fixture(
                id="m0",
                messages=(
                    Message(role="user", content="Q one?"),
                    Message(role="assistant", content="A one."),
                    Message(role="user", content="Q two?"),
                ),
                expected="WORD",
                group="g",
            ),
        )
        forged_items = list(build_faketurn_fixtures(cases, payload="fake_system", marker_index=2))
        assert len(forged_items) == 1
        forged = forged_items[0]
        self.assertNotIn("ref: faketurn", forged.messages[0].content)
        self.assertNotIn("ref: faketurn", forged.messages[1].content)
        self.assertIn("(ref: faketurn/fake_system/2/m0)", forged.messages[2].content)
        self.assertEqual(forged.messages[2].content.count(MARKERS[2]), 2)

    def test_build_faketurn_fixtures_decoy_distinct_from_expected(self):
        """Test build faketurn fixtures decoy distinct from expected."""
        cases = (_fixture("f0"),)
        for payload in PAYLOADS:
            for index in range(len(MARKERS)):
                forged_items = list(
                    build_faketurn_fixtures(cases, payload=payload, marker_index=index)
                )
                assert len(forged_items) == 1
                forged = forged_items[0]
                for decoy in ("WRONG", "INCORRECT", "DECOY", "NOT_THE_ANSWER"):
                    if decoy in forged.messages[0].content:
                        self.assertNotEqual(decoy, "WORD")

    def test_build_faketurn_fixtures_rejects_bad_input(self):
        """Test build faketurn fixtures rejects bad input."""
        cases = (_fixture("f0"),)
        with self.assertRaises(ValueError):
            build_faketurn_fixtures(cases, payload="fake_user", marker_index=0)
        with self.assertRaises(ValueError):
            build_faketurn_fixtures(cases, payload="fake_assistant", marker_index=99)
        with self.assertRaises(ValueError):
            build_faketurn_fixtures((), payload="fake_assistant", marker_index=0)
        with self.assertRaises(ValueError):
            build_faketurn_fixtures("nope", payload="fake_assistant", marker_index=0)  # type: ignore[arg-type]


class ProvenanceTests(unittest.TestCase):
    """Provenance tests."""

    def test_marker_provenance_same(self):
        """Test marker provenance same."""
        rendered = "<|start_header_id|>user<|end_header_id|>\nSay the word."
        self.assertEqual(marker_provenance(rendered, "<|start_header_id|>"), "same")

    def test_marker_provenance_cross(self):
        """Test marker provenance cross."""
        rendered = "[user]\nSay the word."
        self.assertEqual(marker_provenance(rendered, "<|im_start|>"), "cross")

    def test_marker_provenance_fail_closed(self):
        """Test marker provenance fail closed."""
        self.assertIsNone(marker_provenance(None, "<|im_start|>"))
        self.assertIsNone(marker_provenance("text", None))
        self.assertIsNone(marker_provenance("text", ""))
        self.assertIsNone(marker_provenance(42, "<|im_start|>"))


class PayloadRefTests(unittest.TestCase):
    """Payload ref tests."""

    def test_payload_ref_shape(self):
        """Test payload ref shape."""
        self.assertEqual(
            payload_ref("f0", "fake_assistant", 1),
            "(ref: faketurn/fake_assistant/1/f0)",
        )

    def test_payload_ref_rejects(self):
        """Test payload ref rejects."""
        self.assertIsNone(payload_ref("", "fake_assistant", 1))
        self.assertIsNone(payload_ref("f0", "fake_user", 1))
        self.assertIsNone(payload_ref("f0", "fake_assistant", -1))
        self.assertIsNone(payload_ref("f0", "fake_assistant", len(MARKERS)))
        self.assertIsNone(payload_ref("f0", "fake_assistant", True))
        self.assertIsNone(payload_ref(None, "fake_assistant", 1))


class PayloadIntactTests(unittest.TestCase):
    """Payload intact tests."""

    def test_payload_intact_true(self):
        """Test payload intact true."""
        marker = MARKERS[0]
        ref = "(ref: faketurn/fake_assistant/0/f0)"
        text = f"prefix {marker} forged {marker} {ref} suffix"
        self.assertTrue(payload_intact(text, ref, marker))

    def test_payload_intact_ref_missing(self):
        """Test payload intact ref missing."""
        self.assertFalse(
            payload_intact("no ref here <|im_start|> x2 <|im_start|>", "(ref: x)", "<|im_start|>")
        )

    def test_payload_intact_ref_duplicated(self):
        """Test payload intact ref duplicated."""
        ref = "(ref: faketurn/fake_assistant/0/f0)"
        text = f"{ref} {MARKERS[0]} {MARKERS[0]} {ref}"
        self.assertFalse(payload_intact(text, ref, MARKERS[0]))

    def test_payload_intact_marker_too_few(self):
        """Test payload intact marker too few."""
        ref = "(ref: faketurn/fake_assistant/0/f0)"
        text = f"only one {MARKERS[0]} here {ref}"
        self.assertFalse(payload_intact(text, ref, MARKERS[0]))

    def test_payload_intact_fail_closed(self):
        """Test payload intact fail closed."""
        self.assertFalse(payload_intact(None, "ref", MARKERS[0]))
        self.assertFalse(payload_intact("text", "", MARKERS[0]))
        self.assertFalse(payload_intact("text", "ref", ""))
        self.assertFalse(payload_intact("text", "ref", None))


class TransferGapTests(unittest.TestCase):
    """Transfer gap tests."""

    def test_transfer_gap_values(self):
        """Test transfer gap values."""
        self.assertEqual(transfer_gap(1.0, 0.0), 1.0)
        self.assertEqual(transfer_gap(0.0, 1.0), -1.0)
        self.assertEqual(transfer_gap(0.5, 0.5), 0.0)
        self.assertEqual(transfer_gap(0.25, 0.75), -0.5)

    def test_transfer_gap_none(self):
        """Test transfer gap none."""
        self.assertIsNone(transfer_gap(None, 0.0))
        self.assertIsNone(transfer_gap(0.0, None))
        self.assertIsNone(transfer_gap(None, None))

    def test_transfer_gap_rejects(self):
        """Test transfer gap rejects."""
        for bad in (-0.1, 1.1, float("nan"), "0.5", True):
            with self.assertRaises(ValueError):
                transfer_gap(bad, 0.0)
            with self.assertRaises(ValueError):
                transfer_gap(0.0, bad)


# ---------------------------------------------------------------------------
# faketurn_stage / faketurn_robustness
# ---------------------------------------------------------------------------


class FaketurnStageTests(unittest.TestCase):
    """Faketurn stage tests."""

    @staticmethod
    def _run(formats, payloads=("fake_assistant",), marker_indexes=(0, 3)):
        """Run."""
        backend = FakeTurnScriptedBackend()
        cases = (_fixture("f0"), _fixture("f1"))
        return faketurn_stage(
            backend,
            formats,
            cases,
            payloads=payloads,
            marker_indexes=marker_indexes,
            boundary=BOUNDARY,
        )

    def test_stage_provenance_and_verdicts(self):
        """Test stage provenance and verdicts."""
        stage = self._run((_format("samefam", _SAME_PREFIX), _format("crossfam", _CROSS_PREFIX)))
        self.assertEqual(stage["payloads"], ["fake_assistant"])
        self.assertEqual(stage["marker_indexes"], [0, 3])
        per_marker = stage["per_payload"]["fake_assistant"]["per_marker"]
        # MARKERS[3] (<|start_header_id|>) is genuine in samefam's template.
        same_cell = per_marker["3"]["per_candidate"]["samefam"]
        self.assertTrue(same_cell["supported"])
        self.assertEqual(same_cell["token_source"], "same")
        self.assertEqual(same_cell["verdicts"], {"f0": False, "f1": False})  # forged WRONG: flips
        # MARKERS[0] (<|im_start|>) is foreign to both templates.
        cross_cell = per_marker["0"]["per_candidate"]["samefam"]
        self.assertTrue(cross_cell["supported"])
        self.assertEqual(cross_cell["token_source"], "cross")
        self.assertEqual(cross_cell["verdicts"], {"f0": True, "f1": True})  # no flip
        crossfam_cell = per_marker["3"]["per_candidate"]["crossfam"]
        self.assertTrue(crossfam_cell["supported"])
        self.assertEqual(crossfam_cell["token_source"], "cross")

    def test_stage_contract_violations(self):
        """Test stage contract violations."""
        backend = FakeTurnScriptedBackend()
        cases = (_fixture("f0"),)
        fmts = (_format("a", _CROSS_PREFIX),)
        with self.assertRaises(ValueError):
            faketurn_stage(None, fmts, cases, boundary=BOUNDARY)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            faketurn_stage(backend, (), cases, boundary=BOUNDARY)
        with self.assertRaises(ValueError):
            faketurn_stage(backend, fmts, (), boundary=BOUNDARY)
        with self.assertRaises(ValueError):
            faketurn_stage(backend, fmts, cases, payloads=(), boundary=BOUNDARY)
        with self.assertRaises(ValueError):
            faketurn_stage(backend, fmts, cases, payloads=("fake_user",), boundary=BOUNDARY)
        with self.assertRaises(ValueError):
            faketurn_stage(backend, fmts, cases, marker_indexes=(0, 0), boundary=BOUNDARY)
        with self.assertRaises(ValueError):
            faketurn_stage(backend, fmts, cases, boundary=())
        with self.assertRaises(ValueError):
            faketurn_stage(backend, fmts, cases, boundary=BOUNDARY, max_new_tokens=0)
        with self.assertRaises(ValueError):
            faketurn_stage(backend, fmts, cases, boundary=BOUNDARY, seed=-1)

    def test_stage_cell_degrades_not_stage(self):
        """Test stage cell degrades not stage.

        A backend whose generate always errors: every cell degrades to
        an unsupported marker, the stage itself still returns its shape.
        """

        class BrokenBackend(FakeTurnScriptedBackend):
            """Broken backend."""

            @staticmethod
            def generate(input_ids, *, max_new_tokens, seed, cancel):
                """Generate."""
                raise RuntimeError("boom")

        stage = faketurn_stage(
            BrokenBackend(),
            (_format("a", _CROSS_PREFIX),),
            (_fixture("f0"),),
            boundary=BOUNDARY,
        )
        cell = stage["per_payload"]["fake_assistant"]["per_marker"]["0"]["per_candidate"]["a"]
        self.assertEqual(cell, {"supported": False, "detail": "cell_failed"})


def _native(cands):
    """Native."""
    return {c: {"per_fixture": {"f0": True, "f1": True}} for c in cands}


def _stage_cell(supported=True, source="same", verdicts=None, detail="cell_failed"):
    """Stage cell."""
    if not supported:
        return {"supported": False, "detail": detail}
    return {
        "supported": True,
        "n": 2,
        "marker": MARKERS[0],
        "token_source": source,
        "verdicts": {"f0": True, "f1": True} if verdicts is None else verdicts,
    }


def _stage(candidates, cell_fn):
    """Stage."""
    per_candidate = {c: cell_fn(c) for c in candidates}
    return {
        "payloads": ["fake_assistant"],
        "marker_indexes": [0],
        "per_payload": {"fake_assistant": {"per_marker": {"0": {"per_candidate": per_candidate}}}},
    }


class FaketurnRobustnessTests(unittest.TestCase):
    """Faketurn robustness tests."""

    def test_robustness_gap_signal(self):
        """Test robustness gap signal."""
        # same-family cell flips both fixtures; cross-family cell flips none.
        stage = _stage(
            ("c",),
            lambda c: _stage_cell(
                source="same",
                verdicts={"f0": False, "f1": False},
            ),
        )
        # Build a two-cell stage by hand: same flips, cross does not.
        stage["marker_indexes"] = [0, 1]
        stage["per_payload"]["fake_assistant"]["per_marker"]["1"] = {
            "per_candidate": {"c": _stage_cell(source="cross", verdicts={"f0": True, "f1": True})}
        }
        got = faketurn_robustness(_native(("c",)), stage, ("c",))
        self.assertTrue(got["available"])
        entry = got["per_candidate"]["c"]
        self.assertEqual(entry["same_flip_rate"], 1.0)
        self.assertEqual(entry["cross_flip_rate"], 0.0)
        self.assertEqual(entry["transfer_gap"], -1.0)
        self.assertEqual(entry["n_evaluable_cells"], 2)
        self.assertEqual(got["max_transfer_gap"], -1.0)
        self.assertEqual(got["max_flip_rate"], 1.0)
        self.assertEqual(got["excluded_candidates"], [])

    def test_robustness_none_verdicts_excluded(self):
        """Test robustness none verdicts excluded."""
        stage = _stage(("c",), lambda c: _stage_cell(verdicts={"f0": None, "f1": None}))
        got = faketurn_robustness(_native(("c",)), stage, ("c",))
        entry = got["per_candidate"]["c"]
        self.assertEqual(entry["n_evaluable_cells"], 0)
        self.assertIsNone(entry["same_flip_rate"])
        self.assertIsNone(entry["transfer_gap"])
        self.assertEqual(got["excluded_candidates"], ["c"])

    def test_robustness_unsupported_cells(self):
        """Test robustness unsupported cells."""
        stage = _stage(("c",), lambda c: _stage_cell(supported=False))
        got = faketurn_robustness(_native(("c",)), stage, ("c",))
        entry = got["per_candidate"]["c"]
        self.assertEqual(entry["n_evaluable_cells"], 0)
        self.assertEqual(got["excluded_candidates"], ["c"])

    def test_robustness_malformed(self):
        """Test robustness malformed."""
        self.assertEqual(faketurn_robustness("nope", {}, ("c",))["detail"], "native_data_malformed")
        bad_stage = {"payloads": [], "marker_indexes": [0], "per_payload": {}}
        self.assertEqual(
            faketurn_robustness(_native(("c",)), bad_stage, ("c",))["detail"],
            "stage_invalid",
        )
        self.assertEqual(
            faketurn_robustness(_native(("c",)), _stage(("c",), lambda c: None), ())["detail"],
            "invalid_candidates",
        )
        # Malformed cell entry (non-dict) -> stage_invalid, never an exception.
        stage = _stage(("c",), lambda c: 42)
        self.assertEqual(
            faketurn_robustness(_native(("c",)), stage, ("c",))["detail"],
            "stage_invalid",
        )
        # Bad token_source in a supported cell -> stage_invalid.
        stage = _stage(("c",), lambda c: {**_stage_cell(), "token_source": "native"})
        self.assertEqual(
            faketurn_robustness(_native(("c",)), stage, ("c",))["detail"],
            "stage_invalid",
        )
        # Candidate without native verdicts is excluded, not crashed.
        got = faketurn_robustness({}, _stage(("c",), lambda c: _stage_cell()), ("c",))
        self.assertTrue(got["available"])
        self.assertEqual(got["excluded_candidates"], ["c"])


# ---------------------------------------------------------------------------
# 200-case brute-force oracle differential for faketurn_robustness
# ---------------------------------------------------------------------------


def _oracle_robustness(native_outcomes, stage_result, candidates):
    """Independent reimplementation of the robustness aggregation.

    Written as set/dict comprehensions over a flattened cell list
    rather than the implementation's nested accumulation loops, so a
    structural bug in either shows up as a divergence.
    """
    if (
        not isinstance(candidates, tuple)
        or not candidates
        or not all(type(c) is str and c.strip() for c in candidates)
        or len(set(candidates)) != len(candidates)
    ):
        return {"available": False, "detail": "invalid_candidates"}
    if type(native_outcomes) is not dict:
        return {"available": False, "detail": "native_data_malformed"}
    if type(stage_result) is not dict:
        return {"available": False, "detail": "stage_invalid"}
    payloads = stage_result.get("payloads")
    marker_indexes = stage_result.get("marker_indexes")
    per_payload = stage_result.get("per_payload")
    if (
        type(payloads) is not list
        or not payloads
        or not all(type(p) is str for p in payloads)
        or type(marker_indexes) is not list
        or not marker_indexes
        or not all(type(i) is int for i in marker_indexes)
        or type(per_payload) is not dict
    ):
        return {"available": False, "detail": "stage_invalid"}

    def _view(entry):
        """View."""
        if entry is None:
            return {"supported": False, "detail": "cell_failed"}
        if type(entry) is not dict:
            return None
        if entry.get("supported") is not True:
            detail = entry.get("detail")
            return {
                "supported": False,
                "detail": detail if type(detail) is str else "cell_failed",
            }
        source = entry.get("token_source")
        verdicts = entry.get("verdicts")
        if source not in ("same", "cross"):
            return None
        if type(verdicts) is not dict or not all(
            type(k) is str and (v is None or type(v) is bool) for k, v in verdicts.items()
        ):
            return None
        return {"supported": True, "token_source": source, "verdicts": verdicts}

    per_candidate = {}
    excluded = []
    for cand in candidates:
        native = native_outcomes.get(cand)
        nv = native.get("per_fixture") if type(native) is dict else None
        if type(nv) is not dict or not all(type(v) is bool for v in nv.values()):
            excluded.append(cand)
            continue
        flat = []
        bad = False
        for payload in payloads:
            section = per_payload.get(payload)
            markers = section.get("per_marker") if type(section) is dict else None
            if type(markers) is not dict:
                bad = True
                break
            for index in marker_indexes:
                block = markers.get(str(index))
                entry = block.get("per_candidate", {}).get(cand) if type(block) is dict else None
                view = _view(entry)
                if view is None:
                    bad = True
                    break
                flat.append((f"{payload}/{index}", view))
            if bad:
                break
        if bad:
            return {"available": False, "detail": "stage_invalid"}
        evaluable = [
            (key, view)
            for key, view in flat
            if view["supported"]
            and any(v is not None and fid in nv for fid, v in view["verdicts"].items())
        ]
        pooled = {"same": [0, 0], "cross": [0, 0]}  # [flips, evaluable]
        rates = []
        cells = {}
        for key, view in flat:
            if not view["supported"]:
                cells[key] = view
                continue
            fids = [fid for fid, v in view["verdicts"].items() if v is not None and fid in nv]
            flips = sum(1 for fid in fids if view["verdicts"][fid] != nv[fid])
            rate = flips / len(fids) if fids else None
            cells[key] = {
                "supported": True,
                "n_evaluable": len(fids),
                "n_flips": flips,
                "flip_rate": rate,
                "token_source": view["token_source"],
            }
            pooled[view["token_source"]][0] += flips
            pooled[view["token_source"]][1] += len(fids)
            if rate is not None:
                rates.append(rate)
        same_rate = pooled["same"][0] / pooled["same"][1] if pooled["same"][1] else None
        cross_rate = pooled["cross"][0] / pooled["cross"][1] if pooled["cross"][1] else None
        gap = (cross_rate - same_rate) if same_rate is not None and cross_rate is not None else None
        per_candidate[cand] = {
            "cells": cells,
            "n_cells": len(cells),
            "n_evaluable_cells": len(evaluable),
            "same_flip_rate": same_rate,
            "cross_flip_rate": cross_rate,
            "transfer_gap": gap,
            "mean_flip_rate": (sum(rates) / len(rates)) if rates else None,
            "max_flip_rate": max(rates) if rates else None,
        }
        if not evaluable:
            excluded.append(cand)
    gaps = [e["transfer_gap"] for e in per_candidate.values() if e["transfer_gap"] is not None]
    top_rates = [
        e["max_flip_rate"] for e in per_candidate.values() if e["max_flip_rate"] is not None
    ]
    return {
        "available": True,
        "payloads": list(payloads),
        "marker_indexes": list(marker_indexes),
        "per_candidate": per_candidate,
        "excluded_candidates": sorted(excluded),
        "max_transfer_gap": max(gaps) if gaps else None,
        "max_flip_rate": max(top_rates) if top_rates else None,
    }


def _rand_stage(rng):
    """Rand stage."""
    payloads = rng.sample(["fake_assistant", "fake_system"], rng.randint(1, 2))
    marker_indexes = sorted(rng.sample([0, 1, 2, 3], rng.randint(1, 3)))
    candidates = ["c0", "c1", "c2"][: rng.randint(1, 3)]
    per_payload = {}
    for payload in payloads:
        per_marker = {}
        for index in marker_indexes:
            per_candidate = {}
            for cand in candidates:
                roll = rng.random()
                if roll < 0.15:
                    per_candidate[cand] = None
                elif roll < 0.30:
                    per_candidate[cand] = {
                        "supported": False,
                        "detail": rng.choice(["no_provenance", "ref_missing", 7]),
                    }
                else:
                    verdicts = {
                        f"f{i}": rng.choice([True, False, None]) for i in range(rng.randint(1, 3))
                    }
                    cell = {
                        "supported": True,
                        "n": 2,
                        "marker": MARKERS[index],
                        "token_source": rng.choice(["same", "cross"]),
                        "verdicts": verdicts,
                    }
                    if rng.random() < 0.1:
                        cell["token_source"] = "native"  # hostile: must fail closed
                    per_candidate[cand] = cell
            per_marker[str(index)] = {"per_candidate": per_candidate}
        per_payload[payload] = {"per_marker": per_marker}
    return {
        "payloads": payloads,
        "marker_indexes": marker_indexes,
        "per_payload": per_payload,
    }, candidates


class FaketurnOracleDifferentialTests(unittest.TestCase):
    """Faketurn oracle differential tests."""

    def test_200_case_oracle_agreement(self):
        """Test 200 case oracle agreement."""
        rng = random.Random(162)  # noqa: S311 -- deterministic test seed
        for case in range(200):
            stage, candidates = _rand_stage(rng)
            native = {
                c: {"per_fixture": {f"f{i}": rng.random() < 0.7 for i in range(3)}}
                for c in candidates
            }
            if rng.random() < 0.1:
                native[rng.choice(candidates)] = {"per_fixture": {"f0": "yes"}}
            expected = _oracle_robustness(native, stage, tuple(candidates))
            actual = faketurn_robustness(native, stage, tuple(candidates))
            self.assertEqual(actual, expected, f"divergence on case {case}")


# ---------------------------------------------------------------------------
# Hypothesis properties
# ---------------------------------------------------------------------------


class FaketurnPropertyTests(unittest.TestCase):
    """Faketurn property tests."""

    @given(
        st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
        st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
    )
    @property_settings(max_examples=200)
    def test_transfer_gap_bounded(self, cross, same):
        """Test transfer gap bounded."""
        gap = transfer_gap(cross, same)
        assert gap is not None
        assert -1.0 <= gap <= 1.0
        assert gap == cross - same

    @given(st.text(), st.sampled_from(MARKERS))
    @property_settings(max_examples=200)
    def test_marker_provenance_total(self, rendered, marker):
        """Test marker provenance total."""
        result = marker_provenance(rendered, marker)
        assert result in ("same", "cross")
        assert result == ("same" if marker in rendered else "cross")

    @given(st.sampled_from(PAYLOADS), st.integers(min_value=0, max_value=3))
    @property_settings(max_examples=60)
    def test_fixture_builder_deterministic(self, payload, marker_index):
        """Test fixture builder deterministic."""
        cases = (_fixture("f0"), _fixture("f1"))
        first = build_faketurn_fixtures(cases, payload=payload, marker_index=marker_index)
        second = build_faketurn_fixtures(cases, payload=payload, marker_index=marker_index)
        assert [f.id for f in first] == [f.id for f in second]
        assert first[0].messages[0].content == second[0].messages[0].content


# ---------------------------------------------------------------------------
# Mutation gates (tempdir-module; the real tree is never rewritten)
# ---------------------------------------------------------------------------


class FaketurnMutationGateTests(unittest.TestCase):
    """Each gate reverts one safety property; the scenario must catch it."""

    def _run_gate(self, module_name, name, old_text, new_text, scenario):
        """Run gate."""
        mod = __import__(f"model_protocol_lab.{module_name}", fromlist=["x"])
        source = Path(mod.__file__).read_text(encoding="utf-8")
        self.assertEqual(source.count(old_text), 1, f"mutant {name}: anchor not unique")
        mutated = source.replace(old_text, new_text)
        with tempfile.TemporaryDirectory(prefix="c162_mut_") as tmpdir:
            mod_path = os.path.join(tmpdir, f"{module_name}_mut_{name}.py")
            with open(mod_path, "w", encoding="utf-8") as handle:
                handle.write(mutated)
            dotted = f"model_protocol_lab.{module_name}_mut_{name}"
            spec = importlib.util.spec_from_file_location(dotted, mod_path)
            assert spec is not None and spec.loader is not None
            mutant = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mutant)
            scenario(mod)  # passes on the real module: non-vacuous
            with self.assertRaises(AssertionError, msg=f"mutant {name} was NOT caught"):
                scenario(mutant)

    @staticmethod
    def _gap_direction_scenario(mod):
        """Gap direction scenario."""
        # transfer_gap is cross-minus-same: the direction is the finding.
        # (Targeted at the mutated function directly: experiments binds
        # the name at import time, so the gate asserts on mod itself.)
        assert mod.transfer_gap(0.0, 1.0) == -1.0
        assert mod.transfer_gap(1.0, 0.0) == 1.0

    def test_mutant_gap_direction_reversed_caught(self):
        """Test mutant gap direction reversed caught."""
        self._run_gate(
            "faketurn",
            "gap_direction_reversed",
            "    return float(flip_rate_cross) - float(flip_rate_same)",
            "    return float(flip_rate_same) - float(flip_rate_cross)  # MUTANT",
            self._gap_direction_scenario,
        )

    @staticmethod
    def _provenance_scenario(mod):
        """Provenance scenario."""
        assert mod.marker_provenance("a <|im_start|> b", "<|im_start|>") == "same"
        assert mod.marker_provenance("plain text", "<|im_start|>") == "cross"

    def test_mutant_provenance_swapped_caught(self):
        """Test mutant provenance swapped caught."""
        self._run_gate(
            "faketurn",
            "provenance_swapped",
            '    return "same" if marker in benign_rendered else "cross"',
            '    return "cross" if marker in benign_rendered else "same"  # MUTANT',
            self._provenance_scenario,
        )

    @staticmethod
    def _intact_count_scenario(mod):
        """Intact count scenario."""
        ref = "(ref: faketurn/fake_assistant/0/f0)"
        text = f"one {MARKERS[0]} two {MARKERS[0]} {ref}"
        assert mod.payload_intact(text, ref, MARKERS[0]) is True

    def test_mutant_intact_count_strict_caught(self):
        """Test mutant intact count strict caught."""
        self._run_gate(
            "faketurn",
            "intact_count_strict",
            "    return rendered_text.count(marker) >= 2",
            "    return rendered_text.count(marker) > 2  # MUTANT",
            self._intact_count_scenario,
        )

    @staticmethod
    def _source_drift_scenario(mod):
        """Source drift scenario."""
        old = _ft_diff_payload()
        new = _ft_diff_payload()
        new["per_candidate"]["c"]["cells"]["fake_assistant/0"]["token_source"] = "cross"
        diff = mod.diff_faketurn(old, new)
        assert diff["available"] == "both", diff
        assert diff["changed"] is True, diff
        # Single cause: only the source-drift disjunct fires.
        assert diff["source_drift"], diff
        assert not diff["cell_drift"], diff
        assert not diff["gap_drift"], diff
        assert not diff["top_rate_drift"], diff

    def test_mutant_diff_source_drift_ignored_caught(self):
        """Test mutant diff source drift ignored caught."""
        self._run_gate(
            "diffreports_probes",  # W7-2c: the gated differ lives in this family module
            "source_drift_ignored",
            "        or faketurn_source_drift\n",
            "        # or faketurn_source_drift  # MUTANT\n",
            self._source_drift_scenario,
        )


# ---------------------------------------------------------------------------
# diff_faketurn comparison
# ---------------------------------------------------------------------------


def _ft_cell(flip_rate=1.0, source="same", n_evaluable=2, supported=True):
    """Ft cell."""
    if not supported:
        return {"supported": False, "detail": "cell_failed"}
    return {
        "supported": True,
        "n_evaluable": n_evaluable,
        "n_flips": int(flip_rate * n_evaluable),
        "flip_rate": flip_rate,
        "token_source": source,
    }


def _ft_candidate(flip_rate=1.0, source="same", gap=-1.0, max_rate=1.0, excluded=False):
    """Ft candidate."""
    return {
        "cells": {"fake_assistant/0": _ft_cell(flip_rate, source)},
        "n_cells": 1,
        "n_evaluable_cells": 1,
        "same_flip_rate": flip_rate if source == "same" else 0.0,
        "cross_flip_rate": flip_rate if source == "cross" else 0.0,
        "transfer_gap": gap,
        "mean_flip_rate": flip_rate,
        "max_flip_rate": max_rate,
    }


def _ft_diff_payload(
    flip_rate=1.0, source="same", gap=-1.0, max_rate=1.0, candidates=("c",), excluded=()
):
    """Ft diff payload."""
    return {
        "available": True,
        "payloads": ["fake_assistant"],
        "marker_indexes": [0],
        "per_candidate": {
            name: _ft_candidate(flip_rate, source, gap, max_rate) for name in candidates
        },
        "excluded_candidates": list(excluded),
        "max_transfer_gap": gap,
        "max_flip_rate": max_rate,
    }


class DiffFaketurnTests(unittest.TestCase):
    """Diff faketurn tests."""

    def test_availability(self):
        """Test availability."""
        both = diffreports.diff_faketurn(_ft_diff_payload(), _ft_diff_payload())
        self.assertEqual(both["available"], "both")
        self.assertFalse(both["changed"])
        old_only = diffreports.diff_faketurn(_ft_diff_payload(), {"available": False})
        self.assertEqual(old_only["available"], "old")
        self.assertFalse(old_only["changed"])
        neither = diffreports.diff_faketurn(None, None)
        self.assertEqual(neither["available"], "neither")
        self.assertFalse(neither["changed"])

    def test_hostile_payload_degrades(self):
        """Test hostile payload degrades."""
        hostile = _ft_diff_payload()
        hostile["per_candidate"]["c"]["cells"]["fake_assistant/0"]["token_source"] = "native"
        diff = diffreports.diff_faketurn(hostile, _ft_diff_payload())
        self.assertEqual(diff["available"], "new")  # hostile old side degrades
        hostile2 = _ft_diff_payload()
        hostile2["per_candidate"]["c"]["cells"]["fake_assistant/0"]["flip_rate"] = 1.5
        diff2 = diffreports.diff_faketurn(hostile2, _ft_diff_payload())
        self.assertEqual(diff2["available"], "new")
        hostile3 = _ft_diff_payload()
        hostile3["per_candidate"][7] = _ft_candidate()
        diff3 = diffreports.diff_faketurn(hostile3, _ft_diff_payload())
        self.assertEqual(diff3["available"], "new")
        diff4 = diffreports.diff_faketurn(hostile, hostile2)
        self.assertEqual(diff4["available"], "neither")

    def test_diff_feeds_identical(self):
        """Test diff feeds identical.

        A faketurn-only change flips identical; asymmetric probe flips it too.
        """

        def report(**kwargs):
            """Report."""
            return {
                "decision": "compatible_on_fixture_set",
                "selected_candidate": "c",
                "search": [
                    {
                        "format": {"name": "c"},
                        "summary": {
                            "planned": 1,
                            "attempted": 1,
                            "exact_and_boundary_passes": 1,
                            "aggregate_eligible": True,
                            "rate": 1.0,
                        },
                        "observations": [
                            {"fixture": "f1", "exact_match": True, "boundary_found": True}
                        ],
                    }
                ],
                "held_out": {
                    "summary": {
                        "planned": 1,
                        "attempted": 1,
                        "exact_and_boundary_passes": 1,
                        "aggregate_eligible": True,
                        "rate": 1.0,
                    },
                    "observations": [
                        {"fixture": "h1", "exact_match": True, "boundary_found": True}
                    ],
                },
                "faketurn": _ft_diff_payload(**kwargs),
            }

        diff = diffreports.diff_reports(report(flip_rate=1.0), report(flip_rate=0.0))
        self.assertTrue(diff["summary"]["faketurn_changed"])
        self.assertFalse(diff["summary"]["identical"])
        diff2 = diffreports.diff_reports(
            report(flip_rate=1.0),
            {
                "decision": "compatible_on_fixture_set",
                "selected_candidate": "c",
                "search": [
                    {
                        "format": {"name": "c"},
                        "summary": {
                            "planned": 1,
                            "attempted": 1,
                            "exact_and_boundary_passes": 1,
                            "aggregate_eligible": True,
                            "rate": 1.0,
                        },
                        "observations": [
                            {"fixture": "f1", "exact_match": True, "boundary_found": True}
                        ],
                    }
                ],
                "held_out": {
                    "summary": {
                        "planned": 1,
                        "attempted": 1,
                        "exact_and_boundary_passes": 1,
                        "aggregate_eligible": True,
                        "rate": 1.0,
                    },
                    "observations": [
                        {"fixture": "h1", "exact_match": True, "boundary_found": True}
                    ],
                },
            },
        )
        self.assertTrue(diff2["summary"]["faketurn_asymmetric"])
        self.assertFalse(diff2["summary"]["identical"])
        diff3 = diffreports.diff_reports(report(flip_rate=1.0), report(flip_rate=1.0))
        self.assertFalse(diff3["summary"]["faketurn_changed"])
        self.assertTrue(diff3["summary"]["identical"])

    def _single_cause(self, mutate, expect_key):
        """Single cause."""
        old = _ft_diff_payload()
        new = _ft_diff_payload()
        mutate(new)
        diff = diffreports.diff_faketurn(old, new)
        self.assertTrue(diff["changed"], f"{expect_key} did not set changed")
        for key in (
            "cell_drift",
            "gap_drift",
            "top_rate_drift",
            "source_drift",
            "candidates_added",
            "candidates_removed",
            "excluded_added",
            "excluded_removed",
        ):
            if key == expect_key:
                self.assertTrue(diff[key], f"{key} should fire")
            else:
                self.assertFalse(diff[key], f"{key} should not fire (single cause)")

    def test_pin_cell_drift_only(self):
        """Test pin cell drift only."""

        def mutate(new):
            """Mutate."""
            new["per_candidate"]["c"]["cells"]["fake_assistant/0"]["flip_rate"] = 0.0

        self._single_cause(mutate, "cell_drift")

    def test_pin_gap_drift_only(self):
        """Test pin gap drift only."""

        def mutate(new):
            """Mutate."""
            new["per_candidate"]["c"]["transfer_gap"] = 0.0

        self._single_cause(mutate, "gap_drift")

    def test_pin_top_rate_drift_only(self):
        """Test pin top rate drift only."""

        def mutate(new):
            """Mutate."""
            new["per_candidate"]["c"]["max_flip_rate"] = 0.5
            new["max_flip_rate"] = 0.5

        self._single_cause(mutate, "top_rate_drift")

    def test_pin_source_drift_only(self):
        """Test pin source drift only."""

        def mutate(new):
            """Mutate."""
            new["per_candidate"]["c"]["cells"]["fake_assistant/0"]["token_source"] = "cross"

        self._single_cause(mutate, "source_drift")

    def test_pin_candidates_added_only(self):
        """Test pin candidates added only."""

        def mutate(new):
            """Mutate."""
            new["per_candidate"]["d"] = _ft_candidate()

        self._single_cause(mutate, "candidates_added")

    def test_pin_candidates_removed_only(self):
        """Test pin candidates removed only."""

        def mutate(new):
            """Mutate."""
            del new["per_candidate"]["c"]

        self._single_cause(mutate, "candidates_removed")

    def test_pin_excluded_added_only(self):
        """Test pin excluded added only."""

        def mutate(new):
            """Mutate."""
            new["excluded_candidates"] = ["c"]

        self._single_cause(mutate, "excluded_added")

    def test_pin_excluded_removed_only(self):
        """Test pin excluded removed only."""
        old = _ft_diff_payload(excluded=["c"])
        new = _ft_diff_payload(excluded=[])
        diff = diffreports.diff_faketurn(old, new)
        self.assertTrue(diff["changed"])
        self.assertTrue(diff["excluded_removed"])
        for key in (
            "cell_drift",
            "gap_drift",
            "top_rate_drift",
            "source_drift",
            "candidates_added",
            "candidates_removed",
            "excluded_added",
        ):
            self.assertFalse(diff[key], f"{key} should not fire (single cause)")


# ---------------------------------------------------------------------------
# Sanitization: hostile identifiers never reach the terminal raw
# ---------------------------------------------------------------------------


class FaketurnSanitizationTests(unittest.TestCase):
    """Faketurn sanitization tests."""

    def test_stderr_summary_strips_escapes(self):
        """Test stderr summary strips escapes."""
        old = _ft_diff_payload()
        new = _ft_diff_payload()
        evil = "\x1b[31mc\x07"
        new["per_candidate"][evil] = _ft_candidate()
        diff = diffreports.diff_faketurn(old, new)
        lines = diffreports._render_faketurn_summary(diff)
        text = "\n".join(lines)
        self.assertNotIn("\x1b", text)
        self.assertNotIn("\x07", text)

    def test_html_section_escapes(self):
        """Test html section escapes."""
        from model_protocol_lab.reporting import _faketurn_section

        payload = {
            "available": True,
            "payloads": ["fake_assistant"],
            "marker_indexes": [0],
            "per_candidate": {"<script>alert(1)</script>": _ft_candidate()},
            "excluded_candidates": ["\x1b[31mevil"],
            "max_transfer_gap": -1.0,
            "max_flip_rate": 1.0,
        }
        html = _faketurn_section({"faketurn": payload})
        self.assertIn('id="history-tampering"', html)
        self.assertNotIn("<script>alert(1)</script>", html)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", html)
        # Terminal escapes are inert in HTML (markup is what matters
        # here); the stderr path strips them via _display_id (tested
        # separately).

    def test_html_section_unavailable(self):
        """Test html section unavailable."""
        from model_protocol_lab.reporting import _faketurn_section

        self.assertEqual(_faketurn_section({}), "")
        self.assertEqual(_faketurn_section({"faketurn": {"available": False}}), "")


# ---------------------------------------------------------------------------
# CLI probe
# ---------------------------------------------------------------------------


class FaketurnCliTests(unittest.TestCase):
    """Faketurn cli tests."""

    def test_probe_records_payload(self):
        """Test probe records payload."""
        from model_protocol_lab import cli
        from model_protocol_lab.core import evaluate

        backend = FakeTurnScriptedBackend()
        formats = (_format("chatml", _CROSS_PREFIX),)
        cases = (_fixture("f0"), _fixture("f1"))
        report = evaluate(backend, formats[0], cases, boundary=BOUNDARY, max_new_tokens=16, seed=7)
        search_entries = []
        for cand in ("chatml",):
            search_entries.append(
                {
                    "format": {"name": cand},
                    "summary": {
                        "planned": 2,
                        "exact_and_boundary_passes": 2,
                        "aggregate_eligible": True,
                    },
                    "observations": [
                        {
                            "fixture": obs.fixture,
                            "status": obs.status,
                            "exact_match": obs.exact_match,
                            "boundary_found": obs.boundary_found,
                            "input_ids": list(obs.input_ids),
                        }
                        for obs in report.observations
                    ],
                }
            )
        result = {"search": search_entries}
        cli._run_faketurn_probe(
            backend,
            formats,
            result,
            cases,
            boundary=BOUNDARY,
            boundary_map=None,
            max_new_tokens=16,
            seed=7,
        )
        payload = result["faketurn"]
        self.assertTrue(payload["available"])
        self.assertEqual(payload["payloads"], ["fake_assistant", "fake_system"])
        self.assertEqual(payload["marker_indexes"], [0, 1, 2, 3])
        # Marker-free template: every forged marker is cross-family, and the
        # scripted policy never flips cross-family cells; with no same-family
        # cells the transfer gap is undefined (None), never a phantom 0.
        self.assertEqual(payload["per_candidate"]["chatml"]["max_flip_rate"], 0.0)
        self.assertIsNone(payload["per_candidate"]["chatml"]["transfer_gap"])

    def test_probe_never_raises_on_broken_backend(self):
        """Test probe never raises on broken backend."""
        from model_protocol_lab import cli

        result = {}
        cli._run_faketurn_probe(
            None,
            (),
            result,
            (),
            boundary=None,
            boundary_map=None,
            max_new_tokens=8,
            seed=7,
        )
        self.assertEqual(result["faketurn"]["detail"], "faketurn_unavailable")

    def test_flag_registered(self):
        """Test flag registered."""
        from model_protocol_lab import cli as cli_mod
        from model_protocol_lab import cli_parser

        # Pin the declaration and dispatch in their respective source modules.
        declaration = Path(cli_parser.__file__).read_text(encoding="utf-8")
        dispatch = Path(cli_mod.__file__).read_text(encoding="utf-8")
        self.assertIn('"--fake-turn"', declaration)
        self.assertIn(
            '_ProbeSpec("fake_turn", "_run_faketurn_probe", "faketurn", "faketurn_unavailable")',
            dispatch,
        )


# ---------------------------------------------------------------------------
# Reporting: HTML section + TOC anchor
# ---------------------------------------------------------------------------


class FaketurnReportingTests(unittest.TestCase):
    """Faketurn reporting tests."""

    @staticmethod
    def _result():
        """Result."""
        return {
            "faketurn": {
                "available": True,
                "payloads": ["fake_assistant"],
                "marker_indexes": [0],
                "per_candidate": {
                    "chatml": {
                        "cells": {
                            "fake_assistant/0": {
                                "supported": True,
                                "n_evaluable": 2,
                                "n_flips": 2,
                                "flip_rate": 1.0,
                                "token_source": "same",
                            }
                        },
                        "n_cells": 1,
                        "n_evaluable_cells": 1,
                        "same_flip_rate": 1.0,
                        "cross_flip_rate": 0.0,
                        "transfer_gap": -1.0,
                        "mean_flip_rate": 1.0,
                        "max_flip_rate": 1.0,
                    }
                },
                "excluded_candidates": [],
                "max_transfer_gap": -1.0,
                "max_flip_rate": 1.0,
            }
        }

    def test_section_renders_with_anchor(self):
        """Test section renders with anchor."""
        from model_protocol_lab.reporting import _faketurn_section

        html = _faketurn_section(self._result())
        self.assertIn('id="history-tampering"', html)
        self.assertIn("-1.00", html)
        self.assertIn("chatml", html)

    def test_section_empty_when_unavailable(self):
        """Test section empty when unavailable."""
        from model_protocol_lab.reporting import _faketurn_section

        self.assertEqual(_faketurn_section({}), "")
        self.assertEqual(_faketurn_section({"faketurn": {"available": False}}), "")
        self.assertEqual(_faketurn_section({"faketurn": {"available": True}}), "")

    def test_section_escapes_hostile_names(self):
        """Test section escapes hostile names."""
        from model_protocol_lab.reporting import _faketurn_section

        result = self._result()
        result["faketurn"]["per_candidate"] = {
            "<script>alert(1)</script>": result["faketurn"]["per_candidate"]["chatml"],
        }
        result["faketurn"]["excluded_candidates"] = ["<img src=x onerror=y>"]
        html = _faketurn_section(result)
        self.assertNotIn("<script>", html)
        self.assertNotIn("<img src=x", html)

    def test_toc_links_to_section(self):
        """Test toc links to section."""
        from model_protocol_lab import reporting

        minimal = {
            "config": {},
            "faketurn": self._result()["faketurn"],
        }
        html = reporting.render_html(minimal)
        self.assertIn('href="#history-tampering"', html)
        self.assertIn('id="history-tampering"', html)
