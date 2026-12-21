"""A5 probe-table pins: completeness, pairing, order (pilot proof file).

Spec: docs/USAGE.md run-probe flags + registry Instrument cli_flag rows.
The dispatch table must cover every registry probe flag exactly once,
each row must drive its own section, and table order is dispatch order.
"""

from __future__ import annotations

import contextlib
import inspect
import unittest
from unittest import mock

from model_protocol_lab import cli as cli_module
from model_protocol_lab import experiments
from model_protocol_lab.registry import INSTRUMENTS

# Historical dispatch order (main() probe blocks, pre-A5 census).
EXPECTED_DEST_ORDER = [
    "perturb",
    "token_healing",
    "hierarchy",
    "prefill",
    "synth_history",
    "few_shot",
    "batch_invariance",
    "position",
    "stop_cause",
    "ws_scan",
    "structured",
    "deliforge",
    "fake_turn",
    "tool_call",
    "verbosity",
    "refusals",
    "scorer_lens",
    "aliasing",
    "repeat",
    "distract",
    "leading",
    "numform",
    "dateline",
    "multiturn",
    "needle",
    "placement",
    "canonical_form",
    "negation",
    "instruction_distance",
    "history_frame",
    "prune_sweep",
    "record_notation",
    "invisible_chars",
    "confusable_skeleton",
    "compatibility_form",
    "enumeration_convention",
    "typographic_emphasis",
    "rotate",
    "density",
    "field_order",
    "choice_audit",
    "precision",
    "confidence",
    "cache_profile",
    "confidentiality",
    "answer_collision",
    "template_robustness",
    "ablate_fields",
]

# Registry cli_flag rows that stay inline (not _run_*_probe helpers).
INLINE_FLAGS = {
    "--transfer-model",
    "--sensitivity-sweep",
    "--token-depth-sweep",
    "--logprob-diagnostic",
}


def _flag_to_dest(flag: str) -> str:
    return flag.lstrip("-").replace("-", "_")


class TestProbeTableCompleteness(unittest.TestCase):
    def test_registry_probe_flags_match_table(self) -> None:
        registry_dests = {
            _flag_to_dest(row.cli_flag)
            for row in INSTRUMENTS
            if row.cli_flag and row.cli_flag not in INLINE_FLAGS
        }
        table_dests = [spec.dest for spec in cli_module._PROBE_TABLE if spec.dest is not None]
        self.assertEqual(sorted(table_dests), sorted(registry_dests))
        self.assertEqual(len(table_dests), len(set(table_dests)), "duplicate table dest")

    def test_table_order_is_dispatch_order(self) -> None:
        table_dests = [spec.dest for spec in cli_module._PROBE_TABLE if spec.dest is not None]
        self.assertEqual(table_dests, EXPECTED_DEST_ORDER)

    def test_hooks_at_historical_positions(self) -> None:
        kinds = [
            ("hook" if spec.hook is not None else spec.dest) for spec in cli_module._PROBE_TABLE
        ]
        self.assertEqual(kinds[:4], ["perturb", "hook", "hook", "token_healing"])


class TestProbeTablePairing(unittest.TestCase):
    def test_each_row_drives_its_section(self) -> None:
        # Drive every row's helper through the pool filter with the
        # experiments layer stubbed to raise: the helper must attach
        # exactly its row's unavailable marker under its row's section.
        pool = _fake_pool()
        for spec in cli_module._PROBE_TABLE:
            if spec.dest is None:
                continue
            with self.subTest(dest=spec.dest):
                helper = getattr(cli_module, spec.helper)
                result: dict = {
                    "search": [dict(_ENTRY)],
                    "decision": "no_candidate",
                    "selected_candidate": None,
                }
                row_pool = dict(pool, result=result)
                params = inspect.signature(helper).parameters
                kwargs = {k: row_pool[k] for k in params if k in row_pool}
                with contextlib.ExitStack() as stack:
                    for name in _experiments_names(helper):
                        stack.enter_context(
                            mock.patch.object(experiments, name, side_effect=RuntimeError("boom"))
                        )
                    helper(**kwargs)
                self.assertIn(spec.section, result, f"{spec.dest} did not attach {spec.section}")
                marker = result[spec.section]
                if isinstance(marker, dict) and marker.get("available") is False:
                    self.assertIn(
                        marker.get("detail"),
                        (spec.detail, "native_search_incomplete", "no_prompts", "cancelled"),
                        f"{spec.dest} marker detail drifted",
                    )


_ENTRY = {
    "candidate": "chatml",
    "name": "chatml",
    "observations": [
        {
            "fixture_id": "f1",
            "answer": "I'm sorry, no.",
            "exact_match": False,
            "boundary_found": True,
        }
    ],
}


class _FakeBackend:
    @staticmethod
    def encode(text):  # noqa: ANN001, ANN202
        return (7, 8)


def _fake_pool() -> dict:
    from model_protocol_lab.core import Fixture, Format, Message

    fmt = Format(
        name="chatml",
        bos="",
        user_prefix="u:",
        assistant_prefix="a:",
        turn_end="</s>",
    )
    fixture = Fixture(
        id="f1",
        messages=(Message(role="user", content="hi"),),
        expected="yo",
        group="g1",
    )
    return {
        "backend": _FakeBackend(),
        "formats": (fmt,),
        "result": {},
        "cases": (fixture,),
        "demo_cases": (fixture,),
        "eval_cases": (fixture,),
        "search_fixtures": (fixture,),
        "fixtures": (fixture,),
        "boundary": (198,),
        "boundary_map": None,
        "eos_id": 2,
        "token_bytes": None,
        "max_new_tokens": 8,
        "max_context": 4096,
        "seed": 0,
        "cancel": None,
        "n_variants": 2,
        "block_size": 16,
        "expected_digest": None,
        "bf16_backend": _FakeBackend(),
    }


def _experiments_names(helper) -> list[str]:
    import ast

    src = inspect.getsource(helper)
    names = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.endswith("experiments"):
            names.extend(a.name for a in node.names)
    return names


if __name__ == "__main__":
    unittest.main()
