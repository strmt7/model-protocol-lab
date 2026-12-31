"""Wave-25 specials repairs (BH25-4/7/17/18/19/21).

Spec: lane C of bug-hunt wave 25 (``agents_out/bughunt25/
laneC_specials.md``), execute-verified against serving
(transformers 5.27.1). A duplicate-key ``tokenizer.json`` made the
strict reader fail and the dropout guard swallow the failure, so
stochastic BPE measured silently (BH25-4); ``template_conformance``
and the render worker never consulted that guard at all (BH25-7);
GPT2 admission never inspected the ``padding`` section, so the lab
invented a ``pad_token`` serving does not have (BH25-17); an
encode-time ``PanicException`` (a ``BaseException``) escaped the vLLM
sentinel gates' ``except Exception`` (BH25-18); duplicate vocab ids
decode to different winners lab vs serving (BH25-19); and a
``tokenizer.json`` without ``added_tokens`` loads in the lab while
serving ``KeyError``s (BH25-21). Every refused shape below was
admitted (or crashed raw) pre-fix; every control passed pre-fix and
must keep passing.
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

from model_protocol_lab.core import Fixture, Format, Message, StackUnavailableError
from model_protocol_lab.doctor import _build_primary_tokenizer, template_conformance
from model_protocol_lab.render_worker import (
    _init_worker,
    declared_specials_from_docs,
    validate_tokenizer_class,
)
from model_protocol_lab.servingbackends import VllmOfflineBackend, _load_hf_tokenizer
from tests.test_cycle314_wave23_specials import CBPE

_TEMPLATE = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
BASE: dict[str, Any] = {
    "bos_token": "<s>",
    "eos_token": "</s>",
    "unk_token": "<unk>",
    "chat_template": _TEMPLATE,
}
PAD: dict[str, Any] = {
    "strategy": {"Fixed": 6},
    "direction": "Right",
    "pad_to_multiple_of": None,
    "pad_id": 0,
    "pad_type_id": 0,
    "pad_token": "<unk>",
}


def _write(
    root: Path,
    tok: dict[str, Any] | None = None,
    files: dict[str, Any] | None = None,
    raw: str | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "tokenizer.json").write_text(
        raw if raw is not None else json.dumps(CBPE if tok is None else tok),
        encoding="utf-8",
    )
    for name, content in (files or {}).items():
        (root / name).write_text(json.dumps(content), encoding="utf-8")
    return root


def _files(cls: str, **extra: Any) -> dict[str, Any]:
    return {"tokenizer_config.json": {**BASE, "tokenizer_class": cls, **extra}}


class _Mixin(unittest.TestCase):
    def setUp(self) -> None:
        if importlib.util.find_spec("transformers") is None:
            self.skipTest("transformers not installed")

    def assert_refused(
        self,
        tok: dict[str, Any] | None,
        files: dict[str, Any] | None,
        code: str,
        raw: str | None = None,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", tok, files, raw=raw)
            with self.assertRaises(StackUnavailableError) as caught:
                _build_primary_tokenizer(root)
        self.assertEqual(str(caught.exception), code)

    def build(
        self,
        tok: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
        raw: str | None = None,
    ) -> Any:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", tok, files, raw=raw)
            return _build_primary_tokenizer(root)


class DuplicateKeyDropoutTests(_Mixin):
    """BH25-4: duplicate keys must not bypass the dropout guard.

    Kills the mutant that restores the swallow-every-read-failure
    guard (``except Exception: return`` with no tolerant re-read).
    """

    def test_duplicate_version_key_with_dropout_refused(self) -> None:
        tok = copy.deepcopy(CBPE)
        tok["model"]["dropout"] = 0.5
        raw = json.dumps(tok).replace('"version": "1.0"', '"version": "1.0", "version": "1.0"', 1)
        self.assert_refused(
            None,
            _files("PreTrainedTokenizerFast"),
            "stochastic_tokenizer_not_supported",
            raw=raw,
        )

    def test_duplicate_dropout_key_last_wins_refused(self) -> None:
        raw = json.dumps(CBPE).replace('"dropout": null', '"dropout": 0.0, "dropout": 0.5', 1)
        self.assert_refused(
            None,
            _files("PreTrainedTokenizerFast"),
            "stochastic_tokenizer_not_supported",
            raw=raw,
        )

    def test_duplicate_key_dropout_refused_on_serving_loader(self) -> None:
        tok = copy.deepcopy(CBPE)
        tok["model"]["dropout"] = 0.5
        raw = json.dumps(tok).replace('"version": "1.0"', '"version": "1.0", "version": "1.0"', 1)
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", None, _files("PreTrainedTokenizerFast"), raw=raw)
            with self.assertRaises(StackUnavailableError) as caught:
                _load_hf_tokenizer(root)
        self.assertEqual(str(caught.exception), "stochastic_tokenizer_not_supported")

    def test_duplicate_key_without_dropout_control_passes(self) -> None:
        # Serving's Rust loader accepts duplicate keys last-wins; with
        # no dropout the lab load matches it and stays admitted.
        raw = json.dumps(CBPE).replace('"version": "1.0"', '"version": "1.0", "version": "1.0"', 1)
        tokenizer = self.build(None, _files("PreTrainedTokenizerFast"), raw=raw)
        self.assertEqual(tokenizer.encode("hello world", add_special_tokens=False), [262, 267])


class ConformanceDropoutTests(_Mixin):
    """BH25-7: template_conformance / render worker refuse dropout.

    Kills the mutant that drops the guard call before the render
    session (conformance outputs diverge run to run) and the mutant
    that drops the worker-side init guard.
    """

    _FMT = Format(
        name="chatml",
        bos="",
        user_prefix="u:",
        assistant_prefix="a:",
        turn_end="\n",
        repeat_bos=False,
        user_turn_end="\n",
        assistant_turn_end="\n",
        open_suffix="a:",
    )
    _CASE = Fixture(
        id="f1",
        messages=(Message(role="user", content="hello world"),),
        expected="",
        group="g",
    )

    def test_conformance_dropout_unavailable(self) -> None:
        tok = copy.deepcopy(CBPE)
        tok["model"]["dropout"] = 0.5
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", tok, {"tokenizer_config.json": BASE})
            result = template_conformance(root, (self._FMT,), (self._CASE,))
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["detail"], "stochastic_tokenizer_not_supported")
        self.assertEqual(result["diffs"], [])

    def test_conformance_control_ok(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", None, {"tokenizer_config.json": BASE})
            result = template_conformance(root, (self._FMT,), (self._CASE,))
        self.assertEqual(result["status"], "ok")

    def test_worker_init_dropout_refused(self) -> None:
        tok = copy.deepcopy(CBPE)
        tok["model"]["dropout"] = 0.5
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", tok)
            tokenizer, reply = _init_worker(
                {"tokenizer_file": str(root / "tokenizer.json"), "template": _TEMPLATE}
            )
        self.assertIsNone(tokenizer)
        self.assertEqual(
            reply, {"status": "init_error", "code": "stochastic_tokenizer_not_supported"}
        )


class Gpt2PaddingTests(_Mixin):
    """BH25-17: GPT2 padding without a declared pad is refused.

    Kills the mutant that removes the padding check from GPT2
    admission (the lab then invents ``pad_token`` from the padding
    section while serving GPT2 has none).
    """

    def _padded(self) -> dict[str, Any]:
        tok = copy.deepcopy(CBPE)
        tok["padding"] = copy.deepcopy(PAD)
        return tok

    def test_gpt2_padding_without_declared_pad_refused(self) -> None:
        self.assert_refused(
            self._padded(), _files("GPT2TokenizerFast"), "special_tokens_unplumbable"
        )

    def test_derived_gpt2_padding_without_declared_pad_refused(self) -> None:
        files = {
            "tokenizer_config.json": {**BASE, "tokenizer_class": None},
            "config.json": {"model_type": "gpt2"},
        }
        self.assert_refused(self._padded(), files, "special_tokens_unplumbable")

    def test_gpt2_padding_with_declared_pad_control_passes(self) -> None:
        # Declared pad (same or different from the padding section's)
        # measured MATCH against serving; it stays admitted.
        for declared in ("<unk>", "<s>"):
            with self.subTest(declared=declared):
                tokenizer = self.build(
                    self._padded(), _files("GPT2TokenizerFast", pad_token=declared)
                )
                self.assertEqual(tokenizer.pad_token, declared)

    def test_pretrained_padding_without_declared_pad_control_passes(self) -> None:
        # Serving derives the pad role there; the lab matches.
        tokenizer = self.build(self._padded(), _files("PreTrainedTokenizerFast"))
        self.assertEqual(tokenizer.pad_token, "<unk>")

    def test_validate_tokenizer_class_padding_branch(self) -> None:
        tok = self._padded()
        declared = declared_specials_from_docs(
            {**BASE, "tokenizer_class": "GPT2TokenizerFast"}, None, tokenizer_doc=tok
        )
        with self.assertRaises(StackUnavailableError):
            validate_tokenizer_class(
                {"tokenizer_class": "GPT2TokenizerFast"}, declared, None, tokenizer_doc=tok
            )


class SentinelPanicTests(_Mixin):
    """BH25-18: encode-time PanicException earns the fixed code.

    Kills the mutant that restores ``except Exception`` in either
    sentinel gate (the raw ``PanicException`` escapes again).
    """

    def _panicking_tokenizer(self) -> Any:
        tok = copy.deepcopy(CBPE)
        tok["post_processor"] = {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<missing>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
            ],
            "pair": [{"Sequence": {"id": "A", "type_id": 0}}],
            "special_tokens": {},
        }
        return self.build(tok, _files("PreTrainedTokenizerFast"))

    def _backend(self, tokenizer: Any) -> Any:
        backend = VllmOfflineBackend.__new__(VllmOfflineBackend)
        backend._tokenizer = tokenizer
        return backend

    def test_encode_sentinel_panic_is_fixed_code(self) -> None:
        backend = self._backend(self._panicking_tokenizer())
        with self.assertRaises(StackUnavailableError) as caught:
            backend._encode_sentinel()
        self.assertEqual(str(caught.exception), "stack_identity_unavailable")

    def test_gate_g4_panic_is_fixed_code(self) -> None:
        tokenizer = self._panicking_tokenizer()
        backend = self._backend(tokenizer)

        class _FakeLlm:
            def get_tokenizer(self) -> Any:
                return tokenizer

        with self.assertRaises(StackUnavailableError) as caught:
            backend._gate_g4_tokenizer(_FakeLlm(), (262, 267))
        self.assertEqual(str(caught.exception), "stack_identity_unavailable")

    def test_sentinel_interrupt_passes_through(self) -> None:
        class _Interrupting:
            def encode(self, _text: str) -> list[int]:
                raise KeyboardInterrupt

        backend = self._backend(_Interrupting())
        with self.assertRaises(KeyboardInterrupt):
            backend._encode_sentinel()


class DuplicateVocabIdTests(_Mixin):
    """BH25-19: duplicate vocab ids are refused at admission.

    Kills the mutant that drops the vocab-id uniqueness check (lab
    and serving then decode the shared id to different tokens).
    """

    def test_duplicate_vocab_id_refused(self) -> None:
        tok = copy.deepcopy(CBPE)
        tok["model"]["vocab"]["aaa"] = tok["model"]["vocab"]["hello"]
        self.assert_refused(tok, _files("PreTrainedTokenizerFast"), "special_tokens_unplumbable")

    def test_duplicate_key_and_vocab_id_refused(self) -> None:
        tok = copy.deepcopy(CBPE)
        tok["model"]["vocab"]["aaa"] = tok["model"]["vocab"]["hello"]
        raw = json.dumps(tok).replace('"version": "1.0"', '"version": "1.0", "version": "1.0"', 1)
        self.assert_refused(
            None, _files("PreTrainedTokenizerFast"), "special_tokens_unplumbable", raw=raw
        )

    def test_unique_vocab_control_passes(self) -> None:
        tokenizer = self.build(None, _files("PreTrainedTokenizerFast"))
        self.assertEqual(tokenizer.decode([262, 267]), "hello world")


class AbsentAddedTokensTests(_Mixin):
    """BH25-21: absent ``added_tokens`` key is refused.

    Kills the mutant that drops the key-presence check (the lab then
    measures a checkpoint serving cannot load at all).
    """

    def test_absent_added_tokens_refused(self) -> None:
        tok = copy.deepcopy(CBPE)
        del tok["added_tokens"]
        self.assert_refused(tok, _files("PreTrainedTokenizerFast"), "special_tokens_unplumbable")

    def test_absent_added_tokens_refused_on_serving_loader(self) -> None:
        tok = copy.deepcopy(CBPE)
        del tok["added_tokens"]
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", tok, _files("PreTrainedTokenizerFast"))
            with self.assertRaises(StackUnavailableError) as caught:
                _load_hf_tokenizer(root)
        self.assertEqual(str(caught.exception), "special_tokens_unplumbable")

    def test_duplicate_key_and_absent_added_tokens_refused(self) -> None:
        tok = copy.deepcopy(CBPE)
        del tok["added_tokens"]
        raw = json.dumps(tok).replace('"version": "1.0"', '"version": "1.0", "version": "1.0"', 1)
        self.assert_refused(
            None, _files("PreTrainedTokenizerFast"), "special_tokens_unplumbable", raw=raw
        )

    def test_empty_added_tokens_control_passes(self) -> None:
        tok = copy.deepcopy(CBPE)
        tok["added_tokens"] = []
        tokenizer = self.build(tok, _files("PreTrainedTokenizerFast"))
        self.assertEqual(tokenizer.encode("hello world", add_special_tokens=False), [262, 267])


class AdmissionBranchTests(unittest.TestCase):
    """Branch coverage for the BH25-7/15/19/21 admission guards.

    Kills mutants that drop the probe-section refusal, the hub
    env pin, or the document-shape branches.
    """

    def test_template_probe_refuses_dropout_and_unservable(self) -> None:
        from model_protocol_lab.doctor import template_probe_section

        for mutate, detail in (
            (
                lambda tok: tok["model"].__setitem__("dropout", 0.5),
                "stochastic_tokenizer_not_supported",
            ),
            (lambda tok: tok.pop("added_tokens"), "special_tokens_unplumbable"),
        ):
            tok = copy.deepcopy(CBPE)
            mutate(tok)
            with tempfile.TemporaryDirectory() as tmp:
                root = _write(Path(tmp) / "ckpt", tok, _files("PreTrainedTokenizerFast"))
                section = template_probe_section(root)
            self.assertEqual(section["detail"], detail)

    def test_pin_hub_offline_env_strips_and_forces(self) -> None:
        from unittest.mock import patch

        from model_protocol_lab.doctor import _pin_hub_offline_env

        ambient = {
            "HF_TOKEN": "secret",
            "hf_endpoint": "https://example.invalid",
            "HF_HUB_OFFLINE": "0",
            "KEEP_ME": "yes",
        }
        with patch.dict(os.environ, ambient, clear=False):
            _pin_hub_offline_env()
            self.assertNotIn("HF_TOKEN", os.environ)
            self.assertNotIn("hf_endpoint", os.environ)
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            self.assertEqual(os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"], "1")
            self.assertEqual(os.environ["KEEP_ME"], "yes")

    def test_validate_tokenizer_document_branches(self) -> None:
        from model_protocol_lab.render_worker import validate_tokenizer_document

        validate_tokenizer_document(None)
        validate_tokenizer_document({"added_tokens": [], "model": {"vocab": {"a": True}}})
        validate_tokenizer_document({"added_tokens": [], "model": "not-a-dict"})
        with self.assertRaises(StackUnavailableError):
            validate_tokenizer_document({"model": {"vocab": {"a": 1, "b": 1}}})

    def test_declared_specials_hostile_document_branches(self) -> None:
        for cfg in (
            {"extra_special_tokens": {1: "<x>"}},
            {"model_specific_special_tokens": "nope"},
            {"model_specific_special_tokens": {1: "<x>"}},
            {"extra_special_tokens": {"a": {"content": 5}}},
        ):
            with self.subTest(cfg=cfg), self.assertRaises(StackUnavailableError):
                declared_specials_from_docs(cfg, None, tokenizer_doc={"added_tokens": []})

    def test_portability_matrix_unreadable_tokenizer_json(self) -> None:
        from unittest.mock import patch

        from model_protocol_lab import doctor

        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", {"added_tokens": []})
            with patch.object(doctor, "_read_json", side_effect=OSError("denied")):
                section = doctor.portability_matrix(root)
        self.assertEqual(section["status"], "unavailable")
        self.assertEqual(section["detail"], "missing_or_unsafe_asset")

    def test_write_frame_partial_and_stalled_pipe(self) -> None:
        import io

        from model_protocol_lab.render_worker import _write_frame

        class Partial(io.BytesIO):
            def write(self, data: Any) -> int:
                return super().write(bytes(data[:2]))

        stream = Partial()
        _write_frame(stream, b"abcdef")
        self.assertEqual(stream.getvalue(), b"abcdef")

        class Stalled(io.BytesIO):
            def write(self, data: Any) -> int:
                return 0

        with self.assertRaises(OSError):
            _write_frame(Stalled(), b"x")

    def test_weight_header_truncated_and_skipped_names(self) -> None:
        import struct

        from model_protocol_lab.doctor import _check_weight_headers

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model.safetensors").write_bytes(struct.pack("<Q", 100) + b"{}")
            result = _check_weight_headers(root, ("notes.txt", "model.safetensors"))
            from unittest.mock import patch

            from model_protocol_lab import doctor

            with patch.object(doctor.os, "fdopen", side_effect=OSError("denied")):
                os_result = _check_weight_headers(root, ("model.safetensors",))
        self.assertEqual(result["status"], "failed")
        self.assertIn("invalid_safetensors_header", result["detail"])
        self.assertEqual(os_result["status"], "failed")

    def test_backends_pin_hub_offline_env_strips(self) -> None:
        from unittest.mock import patch

        from model_protocol_lab.backends import _pin_hub_offline_env

        with patch.dict(os.environ, {"HF_TOKEN": "x", "HF_ENDPOINT": "y"}, clear=False):
            _pin_hub_offline_env()
            self.assertNotIn("HF_TOKEN", os.environ)
            self.assertNotIn("HF_ENDPOINT", os.environ)
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")

    def test_scrubbed_child_env_offline_and_online_arms(self) -> None:
        from unittest.mock import patch

        from model_protocol_lab.render_worker import _scrubbed_child_env

        ambient = {"MY_SECRET_KEY": "x", "HF_TOKEN": "y", "KEEP": "z"}
        with patch.dict(os.environ, ambient, clear=False):
            offline = _scrubbed_child_env()
            online = _scrubbed_child_env(offline=False)
        self.assertNotIn("MY_SECRET_KEY", offline)
        self.assertNotIn("HF_TOKEN", offline)
        self.assertEqual(offline["KEEP"], "z")
        self.assertEqual(offline["HF_HUB_OFFLINE"], "1")
        self.assertNotIn("HF_HUB_OFFLINE", online)
        self.assertNotIn("TRANSFORMERS_OFFLINE", online)
        self.assertEqual(online["HF_HUB_DISABLE_TELEMETRY"], "1")

    def test_validate_tokenizer_class_gpt2_padding_direct(self) -> None:
        tok = copy.deepcopy(CBPE)
        tok["padding"] = copy.deepcopy(PAD)
        declared = declared_specials_from_docs(
            {**BASE, "tokenizer_class": "GPT2TokenizerFast"}, None, tokenizer_doc=tok
        )
        with self.assertRaises(StackUnavailableError):
            validate_tokenizer_class(
                {"tokenizer_class": "GPT2TokenizerFast"}, declared, None, tokenizer_doc=tok
            )

    def test_admission_document_fdopen_failure_closes_fd(self) -> None:
        from unittest.mock import patch

        from model_protocol_lab import doctor

        with tempfile.TemporaryDirectory() as tmp:
            root = _write(
                Path(tmp) / "ckpt",
                raw='{"added_tokens": [], "added_tokens": []}',
            )
            with patch.object(doctor.os, "fdopen", side_effect=OSError("denied")):
                self.assertIsNone(doctor._tokenizer_document_for_admission(root))

    def test_admission_document_unreadable_shapes(self) -> None:
        from model_protocol_lab.doctor import _tokenizer_document_for_admission

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(_tokenizer_document_for_admission(root))
            (root / "tokenizer.json").write_text("[1, 2]", encoding="utf-8")
            self.assertIsNone(_tokenizer_document_for_admission(root))
            (root / "tokenizer.json").write_text("{oops", encoding="utf-8")
            self.assertIsNone(_tokenizer_document_for_admission(root))


if __name__ == "__main__":
    unittest.main()
