"""Wave-26 specials repairs (BH26-11/16 + dropout re-guard lead).

Spec: lane C of bug-hunt wave 26 (``agents_out/bughunt26/
laneC_specials.md``), execute-verified against serving. BH26-11:
any duplicate key in ``tokenizer.json`` strict-failed
``_resolve_declared_specials`` into ``tokenizer_doc=None``, dropping
the BH23-12 padding/truncation direction inheritance on a shape
BH25-4 deliberately kept admitted (lab right/right vs serving
left/left). BH26-16: ``_read_declared_eos_ids`` strict-read and
skipped a duplicate-key ``generation_config.json``/``config.json``
that serving reads last-wins, silently shrinking the declared EOS
union (and the context-window resolution) the vLLM identity binds.
Lead: ``VllmOfflineBackend`` did not itself guard dropout in
``model_dir``; only the CLI's ``_load_hf_tokenizer`` call did, so a
library caller with a clean tokenizer object and a dropout
checkpoint directory reached a stochastic engine load unguarded.
Every defect shape below diverged (or constructed) pre-fix; every
control passed pre-fix and must keep passing.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from model_protocol_lab.core import StackUnavailableError
from model_protocol_lab.doctor import _build_primary_tokenizer
from model_protocol_lab.servingbackends import (
    VllmOfflineBackend,
    _read_declared_eos_ids,
    _resolve_max_model_len,
)
from tests.test_cycle314_wave23_specials import CBPE

_TEMPLATE = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
BASE: dict[str, Any] = {
    "bos_token": "<s>",
    "eos_token": "</s>",
    "unk_token": "<unk>",
    "chat_template": _TEMPLATE,
    "tokenizer_class": "PreTrainedTokenizerFast",
}


def _left_tok() -> dict[str, Any]:
    doc = copy.deepcopy(CBPE)
    doc["truncation"] = {
        "direction": "Left",
        "max_length": 2,
        "strategy": "LongestFirst",
        "stride": 0,
    }
    doc["padding"] = {
        "strategy": {"Fixed": 6},
        "direction": "Left",
        "pad_to_multiple_of": None,
        "pad_id": 0,
        "pad_type_id": 0,
        "pad_token": "<unk>",
    }
    return doc


def _write_tokenizer(root: Path, raw: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "tokenizer.json").write_text(raw, encoding="utf-8")
    (root / "tokenizer_config.json").write_text(json.dumps(BASE), encoding="utf-8")
    return root


class DuplicateKeyDirectionTests(unittest.TestCase):
    """BH26-11: duplicate keys must not drop direction inheritance.

    Kills the mutant that restores the strict read in
    ``_resolve_declared_specials`` (``_read_json`` swallowed into
    ``tokenizer_doc=None``): the duplicate-key shapes below then
    plumb right/right again while the control stays left/left.
    """

    def setUp(self) -> None:
        if importlib.util.find_spec("transformers") is None:
            self.skipTest("transformers not installed")

    def _sides(self, raw: str) -> tuple[str, str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_tokenizer(Path(tmp) / "ckpt", raw)
            tokenizer = _build_primary_tokenizer(root)
        return tokenizer.padding_side, tokenizer.truncation_side

    def test_left_direction_control(self) -> None:
        self.assertEqual(self._sides(json.dumps(_left_tok())), ("left", "left"))

    def test_duplicate_version_key_keeps_left_direction(self) -> None:
        raw = json.dumps(_left_tok()).replace(
            '"version": "1.0"', '"version": "1.0", "version": "1.0"', 1
        )
        self.assertEqual(self._sides(raw), ("left", "left"))

    def test_duplicate_padding_key_last_wins_left(self) -> None:
        # Serving's Rust loader reads the last duplicate: a null
        # padding section overwritten by the Left section keeps
        # left padding; the strict read dropped both sections.
        doc = _left_tok()
        padding = json.dumps(doc["padding"])
        raw = json.dumps(doc).replace(
            f'"padding": {padding}', f'"padding": null, "padding": {padding}', 1
        )
        self.assertIn('"padding": null, "padding":', raw)
        self.assertEqual(self._sides(raw), ("left", "left"))

    def test_duplicate_key_encode_unchanged(self) -> None:
        raw = json.dumps(_left_tok()).replace(
            '"version": "1.0"', '"version": "1.0", "version": "1.0"', 1
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_tokenizer(Path(tmp) / "ckpt", raw)
            tokenizer = _build_primary_tokenizer(root)
        self.assertEqual(tokenizer.encode("hello world", add_special_tokens=False), [262, 267])


class DuplicateKeyEosUnionTests(unittest.TestCase):
    """BH26-16: duplicate keys must not shrink the declared EOS union.

    Kills the mutant that restores strict-read-and-``continue`` in
    ``_read_declared_eos_ids`` / ``_resolve_max_model_len``: the
    duplicate-key files below then drop out of the union and the
    context-window resolution again.
    """

    def _root(self, tmp: str, files: dict[str, str]) -> Path:
        root = Path(tmp)
        for name, content in files.items():
            (root / name).write_text(content, encoding="utf-8")
        return root

    def test_duplicate_generation_eos_last_wins_in_union(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._root(
                tmp,
                {
                    "config.json": '{"eos_token_id": 2}',
                    "generation_config.json": '{"eos_token_id": 2, "eos_token_id": 1}',
                },
            )
            self.assertEqual(_read_declared_eos_ids(root), (1, 2))

    def test_duplicate_config_eos_last_wins_in_union(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._root(
                tmp,
                {
                    "config.json": '{"eos_token_id": 9, "eos_token_id": 2}',
                    "generation_config.json": '{"eos_token_id": 1}',
                },
            )
            self.assertEqual(_read_declared_eos_ids(root), (1, 2))

    def test_duplicate_max_position_embeddings_last_wins(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._root(
                tmp,
                {
                    "config.json": (
                        '{"eos_token_id": 2, "max_position_embeddings": 512,'
                        ' "max_position_embeddings": 256}'
                    )
                },
            )
            self.assertEqual(_resolve_max_model_len(root, None), 256)

    def test_absent_documents_still_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._root(tmp, {"generation_config.json": '{"eos_token_id": 1}'})
            self.assertEqual(_read_declared_eos_ids(root), (1,))
            with self.assertRaises(StackUnavailableError):
                _resolve_max_model_len(root, None)

    def test_present_unreadable_document_fails_closed(self) -> None:
        # Neither reading parses it; skipping would shrink the
        # union silently, so construction must refuse instead.
        with tempfile.TemporaryDirectory() as tmp:
            root = self._root(
                tmp,
                {
                    "config.json": '{"eos_token_id": 2}',
                    "generation_config.json": '{"eos_token_id": ',
                },
            )
            with self.assertRaises(StackUnavailableError) as caught:
                _read_declared_eos_ids(root)
        self.assertEqual(str(caught.exception), "stack_checkpoint_unavailable")

    def test_non_object_document_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._root(tmp, {"generation_config.json": "[1, 2]"})
            with self.assertRaises(StackUnavailableError):
                _read_declared_eos_ids(root)


class VllmBackendDropoutReguardTests(unittest.TestCase):
    """BH26 lead: the backend itself refuses a dropout ``model_dir``.

    Kills the mutant that drops the re-guard calls from
    ``VllmOfflineBackend.__init__``: construction then succeeds
    with a clean tokenizer object over a dropout checkpoint.
    """

    def _checkpoint(self, root: Path, tok: dict[str, Any]) -> Path:
        root.mkdir(parents=True, exist_ok=True)
        (root / "tokenizer.json").write_text(json.dumps(tok), encoding="utf-8")
        (root / "config.json").write_text(
            '{"eos_token_id": 2, "max_position_embeddings": 512}', encoding="utf-8"
        )
        (root / "generation_config.json").write_text('{"eos_token_id": 1}', encoding="utf-8")
        return root

    def test_dropout_model_dir_refused_at_construction(self) -> None:
        tok = copy.deepcopy(CBPE)
        tok["model"]["dropout"] = 0.5
        with tempfile.TemporaryDirectory() as tmp:
            root = self._checkpoint(Path(tmp) / "ckpt", tok)
            with self.assertRaises(StackUnavailableError) as caught:
                VllmOfflineBackend(root, tokenizer=object(), kv_cache_memory_bytes=1 << 20)
        self.assertEqual(str(caught.exception), "stochastic_tokenizer_not_supported")

    def test_duplicate_key_dropout_model_dir_refused(self) -> None:
        tok = copy.deepcopy(CBPE)
        tok["model"]["dropout"] = 0.5
        raw = json.dumps(tok).replace('"version": "1.0"', '"version": "1.0", "version": "1.0"', 1)
        with tempfile.TemporaryDirectory() as tmp:
            root = self._checkpoint(Path(tmp) / "ckpt", CBPE)
            (root / "tokenizer.json").write_text(raw, encoding="utf-8")
            with self.assertRaises(StackUnavailableError) as caught:
                VllmOfflineBackend(root, tokenizer=object(), kv_cache_memory_bytes=1 << 20)
        self.assertEqual(str(caught.exception), "stochastic_tokenizer_not_supported")

    def test_clean_model_dir_constructs_with_full_union(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._checkpoint(Path(tmp) / "ckpt", CBPE)
            # Duplicate-key generation EOS: the union the identity
            # binds must include the last-wins value (BH26-16).
            (root / "generation_config.json").write_text(
                '{"eos_token_id": 2, "eos_token_id": 1}', encoding="utf-8"
            )
            backend = VllmOfflineBackend(root, tokenizer=object(), kv_cache_memory_bytes=1 << 20)
        self.assertEqual(backend._declared_eos_ids, (1, 2))


if __name__ == "__main__":
    unittest.main()
