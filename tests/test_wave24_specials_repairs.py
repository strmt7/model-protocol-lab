"""Wave-24 specials repairs (BH24-1/7/14/22).

Spec: lane C of bug-hunt wave 24 (``agents_out/bughunt24/
laneC_specials.md``), execute-verified against serving
(transformers 5.27.1). Serving's GPT2 conversion rebuilds the
whole tokenizer.json pipeline as canonical ByteLevel while the
lab's bare load honours it, so GPT2 admission must condition on
that canonical pipeline, not just BPE + byte alphabet (BH24-1).
A hostile ``continuing_subword_prefix`` makes tokenizers raise
``PanicException`` (a ``BaseException``) through every
``except Exception`` loader guard (BH24-7). BPE dropout must be
refused by the shared loader itself so debug/diff-backends/
exec-backends inherit the guard doctor already had (BH24-14).
The tokenizer fingerprint must ignore the
``additional_chat_templates`` container forms doctor ignores
(BH24-22). Every refused shape below was admitted (or crashed)
pre-fix; every control passed pre-fix and must keep passing.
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

from model_protocol_lab.backends import _additional_chat_template_entries
from model_protocol_lab.core import StackUnavailableError
from model_protocol_lab.debug import attach_tokenizer
from model_protocol_lab.doctor import (
    _build_primary_tokenizer,
    _loader_failure_code,
    _refuse_stochastic_tokenizer,
)
from model_protocol_lab.render_worker import _gpt2_pipeline_canonical
from model_protocol_lab.servingbackends import _load_hf_tokenizer, _tokenizer_fingerprint
from tests.test_cycle314_wave23_specials import CBPE

BASE: dict[str, Any] = {"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>"}
BYTE_LEVEL = {
    "type": "ByteLevel",
    "add_prefix_space": False,
    "trim_offsets": True,
    "use_regex": True,
}


def _write(root: Path, tok: dict[str, Any], files: dict[str, Any] | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "tokenizer.json").write_text(json.dumps(tok), encoding="utf-8")
    for name, content in (files or {}).items():
        (root / name).write_text(json.dumps(content), encoding="utf-8")
    return root


class _Mixin(unittest.TestCase):
    def build(self, tok: dict[str, Any], files: dict[str, Any] | None = None) -> Any:
        if importlib.util.find_spec("transformers") is None:
            self.skipTest("transformers not installed")
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", tok, files)
            return _build_primary_tokenizer(root)

    def assert_refused(self, tok: dict[str, Any], files: dict[str, Any] | None, code: str) -> None:
        if importlib.util.find_spec("transformers") is None:
            self.skipTest("transformers not installed")
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", tok, files)
            with self.assertRaises(StackUnavailableError) as caught:
                _build_primary_tokenizer(root)
        self.assertEqual(str(caught.exception), code)


def _gpt2_files() -> dict[str, Any]:
    return {"tokenizer_config.json": {**BASE, "tokenizer_class": "GPT2TokenizerFast"}}


class Gpt2CanonicalPipelineTests(_Mixin):
    """BH24-1: GPT2 admission requires the canonical ByteLevel pipeline."""

    def test_noncanonical_pipeline_refused(self) -> None:
        variants: dict[str, Any] = {
            "pre_whitespace": {"pre_tokenizer": {"type": "Whitespace"}},
            "pre_metaspace": {"pre_tokenizer": {"type": "Metaspace"}},
            "pre_null": {"pre_tokenizer": None},
            "pre_split": {
                "pre_tokenizer": {
                    "type": "Split",
                    "pattern": {"String": " "},
                    "behavior": "Isolated",
                    "invert": False,
                }
            },
            "pre_sequence_mixed": {
                "pre_tokenizer": {
                    "type": "Sequence",
                    "pretokenizers": [{"type": "Whitespace"}, dict(BYTE_LEVEL)],
                }
            },
            "pre_sequence_double_bytelevel": {
                "pre_tokenizer": {
                    "type": "Sequence",
                    "pretokenizers": [dict(BYTE_LEVEL), dict(BYTE_LEVEL)],
                }
            },
            "pre_bytelevel_prefix_space": {
                "pre_tokenizer": {**BYTE_LEVEL, "add_prefix_space": True}
            },
            "normalizer_lowercase": {"normalizer": {"type": "Lowercase"}},
            "normalizer_bert": {
                "normalizer": {
                    "type": "BertNormalizer",
                    "clean_text": True,
                    "handle_chinese_chars": True,
                    "strip_accents": None,
                    "lowercase": True,
                }
            },
            "normalizer_nfkc": {"normalizer": {"type": "NFKC"}},
            "normalizer_strip": {
                "normalizer": {"type": "Strip", "content": " ", "start": 1, "stop": 0}
            },
            "normalizer_replace": {
                "normalizer": {
                    "type": "Replace",
                    "pattern": {"String": "hello"},
                    "content": "bye",
                }
            },
            "normalizer_prepend": {"normalizer": {"type": "Prepend", "prepend": "x"}},
            "decoder_null": {"decoder": None},
            "decoder_metaspace": {"decoder": {"type": "Metaspace"}},
            "decoder_wordpiece": {"decoder": {"type": "WordPiece", "prefix": "##"}},
            "decoder_bytelevel_no_prefix_space": {
                "decoder": {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": True,
                    "use_regex": True,
                }
            },
        }
        for label, patch in variants.items():
            with self.subTest(variant=label):
                tok = copy.deepcopy(CBPE)
                tok.update(patch)
                self.assert_refused(tok, _gpt2_files(), "special_tokens_unplumbable")

    def test_noncanonical_model_fields_refused(self) -> None:
        for label, patch in {
            "end_of_word_suffix": {"end_of_word_suffix": "</w>"},
            "continuing_subword_prefix": {"continuing_subword_prefix": "##"},
            "fuse_unk": {"fuse_unk": True},
            "byte_fallback": {"byte_fallback": True},
            "ignore_merges": {"ignore_merges": True},
        }.items():
            with self.subTest(variant=label):
                tok = copy.deepcopy(CBPE)
                tok["model"].update(patch)
                self.assert_refused(tok, _gpt2_files(), "special_tokens_unplumbable")

    def test_derived_gpt2_noncanonical_refused(self) -> None:
        tok = copy.deepcopy(CBPE)
        tok["pre_tokenizer"] = {"type": "Whitespace"}
        files = {
            "tokenizer_config.json": {**BASE, "tokenizer_class": None},
            "config.json": {"model_type": "gpt2"},
        }
        self.assert_refused(tok, files, "special_tokens_unplumbable")

    def test_canonical_pipeline_controls_pass(self) -> None:
        # Canonical CBPE, a lone-ByteLevel Sequence, ByteLevel flag
        # variants lane C measured MATCH, and absent optional
        # fields (loader defaults are the canonical values).
        controls: list[dict[str, Any]] = [copy.deepcopy(CBPE)]
        seq = copy.deepcopy(CBPE)
        seq["pre_tokenizer"] = {"type": "Sequence", "pretokenizers": [dict(BYTE_LEVEL)]}
        controls.append(seq)
        flags = copy.deepcopy(CBPE)
        flags["pre_tokenizer"] = {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        }
        controls.append(flags)
        absent = copy.deepcopy(CBPE)
        del absent["normalizer"]
        for key in (
            "dropout",
            "continuing_subword_prefix",
            "end_of_word_suffix",
            "fuse_unk",
            "byte_fallback",
            "ignore_merges",
        ):
            absent["model"].pop(key, None)
        controls.append(absent)
        for tok in controls:
            tokenizer = self.build(tok, _gpt2_files())
            self.assertTrue(tokenizer.encode("hello world"))


class PanicBoundaryTests(_Mixin):
    """BH24-7: tokenizers PanicException maps to the fixed code."""

    def _panic_tok(self) -> dict[str, Any]:
        tok = copy.deepcopy(CBPE)
        tok["model"]["continuing_subword_prefix"] = "##"
        return tok

    def test_primary_loader_panic_is_fixed_code(self) -> None:
        files = {"tokenizer_config.json": {**BASE, "tokenizer_class": "PreTrainedTokenizerFast"}}
        self.assert_refused(self._panic_tok(), files, "tokenizer_load_failed")

    def test_loader_failure_code_surfaces_panic_code(self) -> None:
        self.assertEqual(
            _loader_failure_code(StackUnavailableError("tokenizer_load_failed")),
            "tokenizer_load_failed",
        )

    def test_hf_tokenizer_loader_panic_is_fixed_code(self) -> None:
        if importlib.util.find_spec("transformers") is None:
            self.skipTest("transformers not installed")
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", self._panic_tok())
            with self.assertRaises(StackUnavailableError) as caught:
                _load_hf_tokenizer(root)
        self.assertEqual(str(caught.exception), "tokenizer_load_failed")

    def test_render_worker_init_panic_is_fixed_code(self) -> None:
        if importlib.util.find_spec("transformers") is None:
            self.skipTest("transformers not installed")
        from model_protocol_lab.render_worker import _init_worker

        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", self._panic_tok())
            tokenizer, reply = _init_worker(
                {"tokenizer_file": str(root / "tokenizer.json"), "template": "{{ messages }}"}
            )
        self.assertIsNone(tokenizer)
        self.assertEqual(reply, {"status": "init_error", "code": "tokenizer_load_failed"})

    def test_hf_backend_init_panic_fails_closed(self) -> None:
        if importlib.util.find_spec("transformers") is None:
            self.skipTest("transformers not installed")
        from model_protocol_lab.backends import LocalHFBackend

        with tempfile.TemporaryDirectory() as tmp:
            root = _write(
                Path(tmp) / "ckpt", self._panic_tok(), {"config.json": {"model_type": "gpt2"}}
            )
            (root / "model.safetensors").write_bytes(b"\x00" * 32)
            with self.assertRaises(RuntimeError) as caught:
                LocalHFBackend(root, max_context=512)
        self.assertEqual(str(caught.exception), "local_backend_initialization_failed")


class DropoutGuardTests(_Mixin):
    """BH24-14: the shared loader refuses stochastic BPE dropout."""

    def test_primary_loader_refuses_dropout(self) -> None:
        for dropout in (0.5, 0.1, 1, True):
            with self.subTest(dropout=dropout):
                tok = copy.deepcopy(CBPE)
                tok["model"]["dropout"] = dropout
                files = {
                    "tokenizer_config.json": {
                        **BASE,
                        "tokenizer_class": "PreTrainedTokenizerFast",
                    }
                }
                self.assert_refused(tok, files, "stochastic_tokenizer_not_supported")

    def test_debug_attach_refuses_dropout(self) -> None:
        if importlib.util.find_spec("transformers") is None:
            self.skipTest("transformers not installed")
        tok = copy.deepcopy(CBPE)
        tok["model"]["dropout"] = 0.5
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", tok)
            with self.assertRaises(StackUnavailableError) as caught:
                attach_tokenizer(root)
        self.assertEqual(str(caught.exception), "stochastic_tokenizer_not_supported")

    def test_hf_tokenizer_loader_refuses_dropout(self) -> None:
        if importlib.util.find_spec("transformers") is None:
            self.skipTest("transformers not installed")
        tok = copy.deepcopy(CBPE)
        tok["model"]["dropout"] = 0.5
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", tok)
            with self.assertRaises(StackUnavailableError) as caught:
                _load_hf_tokenizer(root)
        self.assertEqual(str(caught.exception), "stochastic_tokenizer_not_supported")

    def test_zero_dropout_controls_pass(self) -> None:
        for dropout in (None, 0, 0.0):
            with self.subTest(dropout=repr(dropout)):
                tok = copy.deepcopy(CBPE)
                tok["model"]["dropout"] = dropout
                tokenizer = self.build(tok, {"tokenizer_config.json": dict(BASE)})
                self.assertTrue(tokenizer.encode("hello world"))


class FingerprintContainerFormTests(unittest.TestCase):
    """BH24-22: fingerprint ignores doctor-ignored container forms."""

    def test_container_forms_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            base.mkdir()
            (base / "tokenizer.json").write_text("{}", encoding="utf-8")
            baseline = _tokenizer_fingerprint(base)

            as_file = Path(tmp) / "as_file"
            as_file.mkdir()
            (as_file / "tokenizer.json").write_text("{}", encoding="utf-8")
            (as_file / "additional_chat_templates").write_text("x", encoding="utf-8")
            self.assertEqual(list(_additional_chat_template_entries(as_file)), [])
            self.assertEqual(_tokenizer_fingerprint(as_file), baseline)

            as_dir = Path(tmp) / "as_dir"
            as_dir.mkdir()
            (as_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
            (as_dir / "additional_chat_templates" / "default.jinja").mkdir(parents=True)
            self.assertEqual(list(_additional_chat_template_entries(as_dir)), [])
            self.assertEqual(_tokenizer_fingerprint(as_dir), baseline)

            if hasattr(os, "mkfifo"):
                as_fifo = Path(tmp) / "as_fifo"
                as_fifo.mkdir()
                (as_fifo / "tokenizer.json").write_text("{}", encoding="utf-8")
                directory = as_fifo / "additional_chat_templates"
                directory.mkdir()
                os.mkfifo(directory / "default.jinja")
                self.assertEqual(list(_additional_chat_template_entries(as_fifo)), [])
                self.assertEqual(_tokenizer_fingerprint(as_fifo), baseline)

    def test_regular_and_symlink_forms_still_bound_or_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ckpt"
            root.mkdir()
            (root / "tokenizer.json").write_text("{}", encoding="utf-8")
            baseline = _tokenizer_fingerprint(root)
            directory = root / "additional_chat_templates"
            directory.mkdir()
            (directory / "default.jinja").write_text("TOOL", encoding="utf-8")
            self.assertNotEqual(_tokenizer_fingerprint(root), baseline)
            (directory / "default.jinja").unlink()
            target = Path(tmp) / "elsewhere.jinja"
            target.write_text("TOOL", encoding="utf-8")
            (directory / "default.jinja").symlink_to(target)
            with self.assertRaises(StackUnavailableError) as caught:
                _tokenizer_fingerprint(root)
            self.assertEqual(str(caught.exception), "missing_or_unsafe_asset")


class Gpt2CanonicalBranchTests(unittest.TestCase):
    """BH24-1: every canonical-pipeline branch, direct."""

    def _doc(self, **overrides: Any) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "normalizer": None,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False},
            "decoder": {"type": "ByteLevel", "add_prefix_space": True},
        }
        doc.update(overrides)
        return doc

    def test_canonical_branches(self) -> None:
        self.assertTrue(_gpt2_pipeline_canonical(self._doc(), {}))
        self.assertFalse(_gpt2_pipeline_canonical(None, {}))
        self.assertFalse(_gpt2_pipeline_canonical(self._doc(normalizer={"type": "Lowercase"}), {}))
        sequence = {
            "type": "Sequence",
            "pretokenizers": [{"type": "ByteLevel", "add_prefix_space": False}],
        }
        self.assertTrue(_gpt2_pipeline_canonical(self._doc(pre_tokenizer=sequence), {}))
        for pre in (
            None,
            {"type": "Whitespace"},
            {"type": "ByteLevel", "add_prefix_space": True},
            {"type": "Sequence", "pretokenizers": []},
            {"type": "Sequence", "pretokenizers": [{"type": "Whitespace"}]},
            {"type": "Sequence", "pretokenizers": "nope"},
        ):
            with self.subTest(pre=pre):
                self.assertFalse(_gpt2_pipeline_canonical(self._doc(pre_tokenizer=pre), {}))
        for decoder in (
            None,
            {"type": "WordPiece"},
            {"type": "ByteLevel", "add_prefix_space": False},
        ):
            with self.subTest(decoder=decoder):
                self.assertFalse(_gpt2_pipeline_canonical(self._doc(decoder=decoder), {}))
        for model in (
            {"end_of_word_suffix": "</w>"},
            {"continuing_subword_prefix": "##"},
            {"fuse_unk": True},
            {"byte_fallback": True},
            {"ignore_merges": True},
        ):
            with self.subTest(model=model):
                self.assertFalse(_gpt2_pipeline_canonical(self._doc(), model))
        self.assertTrue(
            _gpt2_pipeline_canonical(
                self._doc(),
                {"fuse_unk": False, "byte_fallback": None, "ignore_merges": False},
            )
        )


class RefuseStochasticBranchTests(unittest.TestCase):
    """BH24-14: absent/unreadable/zero dropout pass; positive refuses."""

    def test_branches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _refuse_stochastic_tokenizer(root)
            (root / "tokenizer.json").write_text("not json", encoding="utf-8")
            _refuse_stochastic_tokenizer(root)
            for dropout in (None, 0, 0.0):
                (root / "tokenizer.json").write_text(
                    json.dumps({"model": {"dropout": dropout}}), encoding="utf-8"
                )
                _refuse_stochastic_tokenizer(root)
            (root / "tokenizer.json").write_text(
                json.dumps({"model": {"dropout": 0.1}}), encoding="utf-8"
            )
            with self.assertRaises(StackUnavailableError):
                _refuse_stochastic_tokenizer(root)
            (root / "tokenizer.json").write_text(
                json.dumps({"model": "not-a-dict"}), encoding="utf-8"
            )
            _refuse_stochastic_tokenizer(root)


if __name__ == "__main__":
    unittest.main()


class EosStopUnavailableBranchTests(unittest.TestCase):
    """Missing/empty EOS declarations report unavailable, never fire."""

    def test_none_eos_is_unavailable(self) -> None:
        from model_protocol_lab.backends import emulate_eos_stop

        outcome = emulate_eos_stop((1, 2), None)
        self.assertFalse(outcome.available)
        self.assertFalse(outcome.fired)
        self.assertEqual(outcome.truncated_ids, (1, 2))
        self.assertEqual(outcome.detail, "eos_id_unavailable")

    def test_empty_eos_iterable_is_unavailable(self) -> None:
        from model_protocol_lab.backends import emulate_eos_stop

        outcome = emulate_eos_stop((1,), [])
        self.assertFalse(outcome.available)
        self.assertEqual(outcome.detail, "eos_id_unavailable")

    def test_eos_id_set_none_is_empty(self) -> None:
        from model_protocol_lab.backends import _eos_id_set

        self.assertEqual(_eos_id_set(None), frozenset())

    def test_request_cache_on_cuda_refused(self) -> None:
        from model_protocol_lab.backends import LocalHFBackend

        with self.assertRaises(RuntimeError):
            LocalHFBackend("/nonexistent", device="cuda", request_cache=True)
        bad_cache: Any = 1
        with self.assertRaises(RuntimeError):
            LocalHFBackend("/nonexistent", request_cache=bad_cache)


class ExtraEntriesBranchTests(unittest.TestCase):
    """Absent extra-specials declaration is an empty list, not a refusal."""

    def test_none_value_is_empty(self) -> None:
        from model_protocol_lab.render_worker import _extra_entries

        self.assertEqual(_extra_entries(None, map_form=False), [])
        self.assertEqual(_extra_entries(None, map_form=True), [])

    def test_string_entries_pass_through(self) -> None:
        from model_protocol_lab.render_worker import _extra_entries

        self.assertEqual(
            _extra_entries(["<a>", ""], map_form=False),
            [("<a>", None), ("", None)],
        )


class AdditionalTemplateContainerBranchTests(unittest.TestCase):
    """Symlinked template container refuses; plain file container is inert."""

    def test_symlinked_container_refuses(self) -> None:
        from model_protocol_lab.backends import (
            StackUnavailableError,
            _additional_chat_template_entries,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real = root / "real"
            real.mkdir()
            (root / "additional_chat_templates").symlink_to(real)
            with self.assertRaises(StackUnavailableError):
                list(_additional_chat_template_entries(root))

    def test_file_container_is_inert(self) -> None:
        from model_protocol_lab.backends import _additional_chat_template_entries

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "additional_chat_templates").write_text("x", encoding="utf-8")
            self.assertEqual(list(_additional_chat_template_entries(root)), [])
