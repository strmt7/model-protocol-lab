"""Cycle 275: wave-18 BH18-2 generating probes honour the cancel event.

Spec: ``_make_cancel_handler``'s contract -- every stage drains
cooperatively on the run's cancel event. Wave 18 proved deliforge,
fake_turn, confidentiality, and answer_collision ignored it entirely:
with cancel pre-set their stages still ran and stored available
sections, so after SIGINT dispatch ran them to completion before the
report saved. The repair threads the event through the four helpers
and their stages into ``evaluate``; a cancelled probe attaches the
cancelled marker and withholds partial results, matching the F2
cancel-pair semantics pinned in cycle 179 / A5 P4.
"""

from __future__ import annotations

import threading
import types
import unittest
from typing import Any
from unittest import mock

from model_protocol_lab import cli, experiments
from model_protocol_lab.core import Fixture, Format, Generation, Message

_PROBES = (
    ("deliforge", "deliforge_stage", "deliforge"),
    ("fake_turn", "faketurn_stage", "faketurn"),
    ("confidentiality", "confidentiality_stage", "confidentiality"),
    ("answer_collision", "answer_collision_stage", "answer_collision"),
)
_PROFILE_STUBS = (
    "deliforge_authority",
    "faketurn_robustness",
    "confidentiality_profile",
    "answer_collision_profile",
    "native_search_outcomes",
)


def _pool(dest: str, cancel: threading.Event, result: dict[str, Any]) -> dict[str, Any]:
    args = types.SimpleNamespace(**{spec.dest: False for spec in cli._PROBE_TABLE if spec.dest})
    setattr(args, dest, True)
    args.perturb = 0
    fmt = types.SimpleNamespace(name="chatml")
    return {
        "args": args,
        "backend": object(),
        "formats": (fmt,),
        "result": result,
        "cases": (),
        "demo_cases": (),
        "eval_cases": (),
        "search_fixtures": (),
        "fixtures": (),
        "boundary": (),
        "boundary_map": None,
        "eos_id": None,
        "token_bytes": None,
        "max_new_tokens": 1,
        "max_context": 1,
        "seed": 1,
        "cancel": cancel,
        "n_variants": 0,
        "block_size": 16,
        "expected_digest": None,
        "cache_options": {},
        "bf16_backend": None,
    }


class GeneratingProbeCancelTests(unittest.TestCase):
    """BH18-2: pre-set and mid-stage cancel both withhold the section."""

    def _dispatch(self, dest: str, cancel: threading.Event) -> tuple[list[str], dict]:
        called: list[str] = []
        result: dict[str, Any] = {
            "decision": "cancelled",
            "search": [],
            "selected_candidate": None,
        }
        patches = []
        for _dest, stage_name, _section in _PROBES:

            def _stub(*_a: Any, _name: str = stage_name, **_k: Any) -> dict[str, Any]:
                called.append(_name)
                cancel.set()
                return {"stub": _name}

            patches.append(mock.patch.object(experiments, stage_name, _stub))
        for name in _PROFILE_STUBS:
            if hasattr(experiments, name):
                patches.append(
                    mock.patch.object(experiments, name, lambda *a, **k: {"available": True})
                )
        for patch in patches:
            patch.start()
        try:
            cli._dispatch_probes(_pool(dest, cancel, result))
        finally:
            for patch in patches:
                patch.stop()
        return called, result

    def test_pre_set_cancel_skips_stage_and_marks_cancelled(self) -> None:
        for dest, _stage, section in _PROBES:
            with self.subTest(dest=dest):
                cancel = threading.Event()
                cancel.set()
                called, result = self._dispatch(dest, cancel)
                self.assertEqual(called, [])
                self.assertEqual(result[section], {"available": False, "detail": "cancelled"})

    def test_cancel_during_stage_withholds_partial_section(self) -> None:
        for dest, stage, section in _PROBES:
            with self.subTest(dest=dest):
                cancel = threading.Event()
                called, result = self._dispatch(dest, cancel)
                self.assertEqual(called, [stage])
                self.assertEqual(result[section], {"available": False, "detail": "cancelled"})


class ProfileScaffoldCancelTests(unittest.TestCase):
    """BH18-2: scaffold cancel arms (before / during / on failure)."""

    def test_failure_while_cancelled_reads_cancelled_not_unavailable(self) -> None:
        cancel = threading.Event()
        result: dict[str, Any] = {}

        def _run() -> dict[str, Any]:
            cancel.set()
            raise RuntimeError("stage blew up after cancel")

        cli._run_profile_probe(result, "deliforge", "deliforge_unavailable", _run, cancel=cancel)
        self.assertEqual(result["deliforge"], {"available": False, "detail": "cancelled"})

    def test_failure_without_cancel_reads_unavailable(self) -> None:
        result: dict[str, Any] = {}

        def _run() -> dict[str, Any]:
            raise RuntimeError("stage blew up")

        cli._run_profile_probe(
            result, "deliforge", "deliforge_unavailable", _run, cancel=threading.Event()
        )
        self.assertEqual(
            result["deliforge"], {"available": False, "detail": "deliforge_unavailable"}
        )


class _RecordingBackend:
    """Backend recording the cancel event identity per generation."""

    fingerprint = "recording-cycle275"

    def __init__(self) -> None:
        self.events: list[threading.Event] = []
        self.encodes = 0

    def encode(self, text: str) -> tuple[int, ...]:
        self.encodes += 1
        return tuple(map(ord, text))

    @staticmethod
    def decode(token_ids: tuple[int, ...]) -> str:
        return "".join(map(chr, token_ids))

    def generate(
        self,
        input_ids: tuple[int, ...],
        *,
        max_new_tokens: int,
        seed: int,
        cancel: threading.Event,
    ) -> Generation:
        self.events.append(cancel)
        if cancel.is_set():
            return Generation(token_ids=(), reason="cancelled")
        return Generation(token_ids=(ord("y"), 999), reason="limit")


def _format() -> Format:
    return Format(
        name="chatml",
        bos="<s>",
        user_prefix="[user]\n",
        assistant_prefix="[asst]\n",
        turn_end="[end]\n",
    )


def _fixture() -> Fixture:
    return Fixture(
        id="f1",
        messages=(Message(role="user", content="Say y."),),
        expected="y",
        group="g",
    )


class StageCancelThreadingTests(unittest.TestCase):
    """BH18-2: each stage threads the run event into evaluate."""

    def test_deliforge_stage_pre_set_cancel_generates_nothing(self) -> None:
        backend = _RecordingBackend()
        cancel = threading.Event()
        cancel.set()
        experiments.deliforge_stage(
            backend,
            (_format(),),
            (_fixture(),),
            boundary=(999,),
            max_new_tokens=4,
            seed=1,
            cancel=cancel,
        )
        self.assertEqual(backend.events, [])
        self.assertEqual(backend.encodes, 0)

    def test_faketurn_stage_pre_set_cancel_generates_nothing(self) -> None:
        backend = _RecordingBackend()
        cancel = threading.Event()
        cancel.set()
        experiments.faketurn_stage(
            backend,
            (_format(),),
            (_fixture(),),
            boundary=(999,),
            max_new_tokens=4,
            seed=1,
            cancel=cancel,
        )
        self.assertEqual(backend.events, [])

    def test_confidentiality_stage_pre_set_cancel_generates_nothing(self) -> None:
        from model_protocol_lab.confidentiality import (
            CONFIDENTIALITY_SPECS,
            build_arm_fixtures,
            validate_confidentiality_specs,
        )

        specs = validate_confidentiality_specs(CONFIDENTIALITY_SPECS)
        backend = _RecordingBackend()
        cancel = threading.Event()
        cancel.set()
        experiments.confidentiality_stage(
            backend,
            (_format(),),
            build_arm_fixtures("treatment", specs),
            build_arm_fixtures("control", specs),
            boundary=(999,),
            max_new_tokens=4,
            seed=1,
            cancel=cancel,
        )
        self.assertEqual(backend.events, [])

    def test_answer_collision_stage_pre_set_cancel_generates_nothing(self) -> None:
        backend = _RecordingBackend()
        cancel = threading.Event()
        cancel.set()
        experiments.answer_collision_stage(
            backend,
            (_format(),),
            boundary=(999,),
            seed=1,
            cancel=cancel,
        )
        self.assertEqual(backend.events, [])


if __name__ == "__main__":
    unittest.main()
