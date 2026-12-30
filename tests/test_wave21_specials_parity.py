"""Wave-21 specials parity repairs (BH21-5/9/10/22, C21-4).

Spec: serving parity on transformers 5.27.1, execute-verified in
``~/workspace/agents_out/bughunt21/design_specials.md``. Declared
tokenizer attributes (split_special_tokens, map add_bos/add_eos,
padding/truncation sides, model_max_length, add_prefix_space) are
plumbed serving-exactly; a map ``tokenizer_file`` redirect and any
``tokenizer_class`` outside the execute-verified allowlist fail
closed with ``special_tokens_unplumbable``; the backend identity
binds ``added_tokens.json`` and ``additional_chat_templates/*.jinja``.
Every shape below diverged pre-fix.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from model_protocol_lab.backends import (
    _additional_chat_template_entries,
    _verify_manifest_fingerprints,
)
from model_protocol_lab.core import ResumeIdentityError, StackUnavailableError
from model_protocol_lab.doctor import _build_primary_tokenizer
from model_protocol_lab.render_worker import (
    DeclaredSpecials,
    _init_worker,
    declared_specials_from_docs,
    install_add_special_post_processor,
    plumb_declared_specials,
    validate_tokenizer_class,
)

TOK = {
    "version": "1.0",
    "truncation": None,
    "padding": None,
    "added_tokens": [
        {
            "id": idx,
            "content": content,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for idx, content in enumerate(("<unk>", "<s>", "</s>"))
    ],
    "normalizer": None,
    "pre_tokenizer": {"type": "Whitespace"},
    "model": {
        "type": "WordLevel",
        "unk_token": "<unk>",
        "vocab": {"<unk>": 0, "<s>": 1, "</s>": 2, "hello": 3, "world": 4},
    },
    "decoder": None,
    "post_processor": None,
}
BASE: dict[str, Any] = {
    "tokenizer_class": "PreTrainedTokenizerFast",
    "bos_token": "<s>",
    "eos_token": "</s>",
    "unk_token": "<unk>",
}


def _write(root: Path, files: dict[str, Any]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "tokenizer.json").write_text(json.dumps(TOK), encoding="utf-8")
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            content if isinstance(content, str) else json.dumps(content),
            encoding="utf-8",
        )
    return root


def _config(**kw: Any) -> dict[str, Any]:
    return {"tokenizer_config.json": {**BASE, **kw}}


def _map(doc: dict[str, Any], **cfg: Any) -> dict[str, Any]:
    return {"tokenizer_config.json": {**BASE, **cfg}, "special_tokens_map.json": doc}


class _Mixin(unittest.TestCase):
    def build(self, files: dict[str, Any]) -> Any:
        try:
            import transformers  # noqa: F401
        except ImportError:
            self.skipTest("transformers not installed")
        with tempfile.TemporaryDirectory() as tmp:
            return _build_primary_tokenizer(_write(Path(tmp) / "ckpt", files))

    def assert_refused(self, files: dict[str, Any]) -> None:
        try:
            import transformers  # noqa: F401
        except ImportError:
            self.skipTest("transformers not installed")
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", files)
            with self.assertRaises(StackUnavailableError) as caught:
                _build_primary_tokenizer(root)
        self.assertEqual(str(caught.exception), "special_tokens_unplumbable")


class SplitSpecialTokensTests(_Mixin):
    """BH21-5: split_special_tokens plumbed from config and map."""

    def test_config_split_plumbed(self) -> None:
        tok = self.build(_config(split_special_tokens=True))
        self.assertEqual(
            tok.encode("<s> hello </s>", add_special_tokens=False),
            [0, 0, 0, 3, 0, 0, 0],
        )

    def test_map_split_plumbed_and_map_wins(self) -> None:
        tok = self.build(_map({"split_special_tokens": True}))
        self.assertEqual(
            tok.encode("<s> hello </s>", add_special_tokens=False),
            [0, 0, 0, 3, 0, 0, 0],
        )
        tok = self.build(_map({"split_special_tokens": False}, split_special_tokens=True))
        self.assertEqual(tok.encode("<s> hello </s>", add_special_tokens=False), [1, 3, 2])

    def test_split_non_bool_refused(self) -> None:
        for value in ("true", 1, None):
            with self.subTest(value=value):
                self.assert_refused(_config(split_special_tokens=value))
                self.assert_refused(_map({"split_special_tokens": value}))


class TokenizerFileTests(_Mixin):
    """BH21-9: map tokenizer_file refused in every form."""

    def test_map_tokenizer_file_refused_all_forms(self) -> None:
        for value in ("/elsewhere/alt.json", "alt.json", "./tokenizer.json", None, "", 123):
            with self.subTest(value=value):
                self.assert_refused(_map({"tokenizer_file": value}))

    def test_config_tokenizer_file_ignored(self) -> None:
        tok = self.build(_config(tokenizer_file="/elsewhere/alt.json"))
        self.assertEqual(tok.encode("hello", add_special_tokens=False), [3])


class TokenizerClassTests(_Mixin):
    """BH21-10: tokenizer_class allowlist, GPT2 conditional."""

    def test_allowlisted_classes_pass(self) -> None:
        for name in (
            None,
            "",
            "PreTrainedTokenizer",
            "PreTrainedTokenizerFast",
            "MistralTokenizerFast",
        ):
            with self.subTest(name=name):
                tok = self.build(_config(tokenizer_class=name))
                self.assertEqual(tok.encode("hello", add_special_tokens=False), [3])
        # BH23-5: GPT2/Llama on this WordLevel fixture diverge in
        # serving (conversion destroys encode) and are refused;
        # their BPE controls live in test_cycle314_wave23_specials.
        for name in (
            "LlamaTokenizer",
            "LlamaTokenizerFast",
            "GPT2Tokenizer",
            "GPT2TokenizerFast",
        ):
            with self.subTest(name=name):
                self.assert_refused(_config(tokenizer_class=name))

    def test_unlisted_classes_refused(self) -> None:
        for name in (
            "BertTokenizer",
            "BertTokenizerFast",
            "RobertaTokenizerFast",
            "Qwen2TokenizerFast",
            "GemmaTokenizerFast",
            "CodeLlamaTokenizerFast",
            "T5TokenizerFast",
            "NoSuchTokenizer",
            123,
            True,
        ):
            with self.subTest(name=name):
                self.assert_refused(_config(tokenizer_class=name))

    def test_gpt2_conditional_on_split_and_prefix(self) -> None:
        self.assert_refused(_config(tokenizer_class="GPT2TokenizerFast", split_special_tokens=True))
        self.assert_refused(_config(tokenizer_class="GPT2Tokenizer", add_prefix_space=True))
        declared = declared_specials_from_docs({**BASE, "split_special_tokens": True}, None)
        with self.assertRaises(StackUnavailableError):
            validate_tokenizer_class({"tokenizer_class": "GPT2Tokenizer"}, declared, None)


class AddBosEosTests(_Mixin):
    """C21-4: map-only add_bos/add_eos via post-processor install."""

    def test_map_add_bos_eos_post_processor(self) -> None:
        tok = self.build(_map({"add_bos_token": True, "add_eos_token": True}))
        self.assertEqual(tok.encode("hello world"), [1, 3, 4, 2])
        self.assertEqual(tok.encode("hello", "world"), [1, 3, 2, 1, 4, 2])

    def test_config_add_bos_ignored(self) -> None:
        tok = self.build(_config(add_bos_token=True, add_eos_token=True))
        self.assertEqual(tok.encode("hello world"), [3, 4])

    def test_add_bos_non_bool_refused(self) -> None:
        self.assert_refused(_map({"add_bos_token": "true"}))
        self.assert_refused(_map({"add_eos_token": 1}))

    def test_add_bos_empty_or_space_content_refused(self) -> None:
        self.assert_refused(_map({"add_bos_token": True, "bos_token": " "}))
        self.assert_refused(_map({"add_bos_token": True, "bos_token": ""}))


class SnapshotAttrTests(_Mixin):
    """Snapshot leads: sides, model_max_length, add_prefix_space."""

    def test_sides_plumbed_and_bogus_refused(self) -> None:
        tok = self.build(_config(padding_side="left", truncation_side="left"))
        self.assertEqual(tok.padding_side, "left")
        self.assertEqual(tok.truncation_side, "left")
        self.assert_refused(_config(padding_side="bogus"))
        self.assert_refused(_map({"truncation_side": None}))

    def test_model_max_length_int_plumbed_string_refused(self) -> None:
        tok = self.build(_config(model_max_length=128))
        self.assertEqual(tok.model_max_length, 128)
        self.assert_refused(_config(model_max_length="4"))
        self.assert_refused(_config(model_max_length=4.5))

    def test_add_prefix_space_plumbed_and_non_bool_refused(self) -> None:
        tok = self.build(_config(add_prefix_space=True))
        self.assertTrue(tok.add_prefix_space)
        self.assert_refused(_config(add_prefix_space="yes"))


class BackendIdentityTests(unittest.TestCase):
    """BH21-22: identity binds added_tokens + additional templates."""

    def test_additional_template_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(
                Path(tmp) / "ckpt",
                {
                    "additional_chat_templates/tool.jinja": "{{ messages }}",
                    "additional_chat_templates/notes.txt": "ignored",
                },
            )
            entries = list(_additional_chat_template_entries(root))
        self.assertEqual(
            [record["name"] for record, _ in entries],
            ["additional_chat_templates/tool.jinja"],
        )
        self.assertEqual(entries[0][0]["bytes"], len("{{ messages }}"))

    def test_additional_template_absent_is_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", {})
            self.assertEqual(list(_additional_chat_template_entries(root)), [])

    def test_additional_template_symlink_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", {"real.jinja": "x"})
            (root / "additional_chat_templates").mkdir()
            (root / "additional_chat_templates" / "tool.jinja").symlink_to(root / "real.jinja")
            with self.assertRaises(StackUnavailableError) as caught:
                list(_additional_chat_template_entries(root))
        self.assertEqual(str(caught.exception), "missing_or_unsafe_asset")

    def test_additional_template_non_directory_ignored(self) -> None:
        # BH24-22: doctor and serving ignore a non-directory
        # container, so the fingerprint entries ignore it too.
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", {"additional_chat_templates": "x"})
            self.assertEqual(list(_additional_chat_template_entries(root)), [])


class BranchCoverageTests(_Mixin):
    """Genuine branches of the new plumbing (frame validation,
    readback post-conditions, identity verify)."""

    def test_worker_frame_attrs_validated(self) -> None:
        for frame in (
            {"split_special_tokens": "yes"},
            {"add_bos_token": 1},
            {"padding_side": "bogus"},
            {"truncation_side": None},
            {"model_max_length": "4"},
        ):
            with self.subTest(frame=frame):
                _tok, status = _init_worker(frame)
                self.assertEqual(status["code"], "tokenizer_load_failed")

    def test_worker_frame_valid_model_max_length_reaches_ctor(self) -> None:
        _tok, status = _init_worker({"model_max_length": 128})
        self.assertEqual(status["code"], "tokenizer_load_failed")

    def test_install_post_processor_content_absent_refused(self) -> None:
        tok = self.build(_config())
        declared = DeclaredSpecials(
            roles={"bos_token": "<missing>"},
            extra=[],
            model_specific={},
            added_tokens=[],
            add_bos_token=True,
        )
        with self.assertRaises(StackUnavailableError):
            install_add_special_post_processor(tok, declared)

    def test_plumb_readback_mismatch_refused(self) -> None:
        class _Fake:
            split_special_tokens = False
            add_bos_token = False
            add_eos_token = False
            padding_side = "right"
            truncation_side = "right"
            add_prefix_space = False
            model_max_length = 999
            all_special_tokens: list[str] = []

            def __setattr__(self, name: str, value: Any) -> None:
                if name != "model_max_length":
                    super().__setattr__(name, value)

            def get_vocab(self) -> dict[str, int]:
                return {}

        with self.assertRaises(StackUnavailableError):
            plumb_declared_specials(
                _Fake(),
                DeclaredSpecials(
                    roles={},
                    extra=[],
                    model_specific={},
                    added_tokens=[],
                    model_max_length=128,
                ),
            )

    def test_verify_additional_template_swap_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(
                Path(tmp) / "ckpt",
                {"additional_chat_templates/tool.jinja": "{{ messages }}"},
            )
            record, fingerprint = next(iter(_additional_chat_template_entries(root)))
            name = record["name"]
            _verify_manifest_fingerprints(root, (name,), {name: fingerprint})
            (root / name).write_text("{{ changed }}", encoding="utf-8")
            with self.assertRaises(ResumeIdentityError) as caught:
                _verify_manifest_fingerprints(root, (name,), {name: fingerprint})
            self.assertEqual(str(caught.exception), "assets_changed")
            (root / name).unlink()
            with self.assertRaises(ResumeIdentityError):
                _verify_manifest_fingerprints(root, (name,), {name: fingerprint})


if __name__ == "__main__":
    unittest.main()
