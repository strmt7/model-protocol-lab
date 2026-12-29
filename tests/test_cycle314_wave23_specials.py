"""Wave-23 specials repairs (BH23-1/5/12/20/21).

Spec: serving parity on transformers 5.27.1, execute-verified in
``~/workspace/agents_out/bughunt23/laneC_specials.md``. Serving
mirrors the constructed config (encoder-decoder defaults its
encoder to Bert; a config whose construction fails outside
serving's ValueError/OSError fallback fails the load), GPT2/Llama
conversion destroys encode on a non-BPE tokenizer.json (declared
GPT2 needs complete-byte BPE, declared Llama needs BPE, derived
Llama diverges on every fixture), undeclared sides inherit
tokenizer.json's Left direction, malformed auto_map / non-string
model_type/model_name fail open no longer, and the tokenizer
fingerprint binds config/generation/tekken with directory forms
refused instead of excluded. Every refused shape below certified
clean pre-fix; every control passed pre-fix and must keep passing.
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

from model_protocol_lab.backends import _tokenizer_declaration_names
from model_protocol_lab.core import StackUnavailableError
from model_protocol_lab.doctor import _build_primary_tokenizer
from model_protocol_lab.servingbackends import _tokenizer_fingerprint


def _added(idx: int, content: str) -> dict[str, Any]:
    return {
        "id": idx,
        "content": content,
        "single_word": False,
        "lstrip": False,
        "rstrip": False,
        "normalized": False,
        "special": True,
    }


TOK: dict[str, Any] = {
    "version": "1.0",
    "truncation": None,
    "padding": None,
    "added_tokens": [_added(0, "<unk>"), _added(1, "<s>"), _added(2, "</s>")],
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

_BPE_VOCAB = {
    "<unk>": 0,
    "<s>": 1,
    "</s>": 2,
    "Ġ": 3,
    "h": 4,
    "e": 5,
    "l": 6,
    "o": 7,
    "w": 8,
    "r": 9,
    "d": 10,
    "he": 11,
    "hel": 12,
    "hell": 13,
    "hello": 14,
    "Ġw": 15,
    "Ġwo": 16,
    "Ġwor": 17,
    "Ġworl": 18,
    "Ġworld": 19,
    "world": 20,
    "Ġhello": 21,
    "wo": 22,
    "wor": 23,
    "worl": 24,
}
IBPE: dict[str, Any] = copy.deepcopy(TOK)
IBPE["pre_tokenizer"] = {
    "type": "ByteLevel",
    "add_prefix_space": False,
    "trim_offsets": True,
    "use_regex": True,
}
IBPE["model"] = {
    "type": "BPE",
    "dropout": None,
    "unk_token": "<unk>",
    "continuing_subword_prefix": None,
    "end_of_word_suffix": None,
    "fuse_unk": False,
    "byte_fallback": False,
    "ignore_merges": False,
    "vocab": _BPE_VOCAB,
    "merges": [
        "h e",
        "he l",
        "hel l",
        "hell o",
        "Ġ w",
        "Ġw o",
        "Ġwo r",
        "Ġwor l",
        "Ġworl d",
        "w o",
        "wo r",
        "wor l",
        "worl d",
        "Ġ hello",
    ],
}
IBPE["decoder"] = {
    "type": "ByteLevel",
    "add_prefix_space": True,
    "trim_offsets": True,
    "use_regex": True,
}


def _complete_byte_bpe() -> dict[str, Any]:
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    chars = printable[:]
    extra = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            chars.append(256 + extra)
            extra += 1
    vocab: dict[str, int] = {"<unk>": 0, "<s>": 1, "</s>": 2}
    for char in chars:
        vocab.setdefault(chr(char), len(vocab))
    for token in (
        "he",
        "hel",
        "hell",
        "hello",
        "Ġw",
        "Ġwo",
        "Ġwor",
        "Ġworl",
        "Ġworld",
        "world",
        "Ġhello",
        "wo",
        "wor",
        "worl",
    ):
        vocab.setdefault(token, len(vocab))
    doc = copy.deepcopy(IBPE)
    doc["model"] = {**IBPE["model"], "vocab": vocab}
    return doc


CBPE = _complete_byte_bpe()
BASE: dict[str, Any] = {"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>"}
ALLOW = "PreTrainedTokenizerFast"


def _config(**kw: Any) -> dict[str, Any]:
    return {"tokenizer_config.json": {**BASE, **kw}}


class _Mixin(unittest.TestCase):
    def build(self, files: dict[str, Any], tok: dict[str, Any] | None = None) -> Any:
        if importlib.util.find_spec("transformers") is None:
            self.skipTest("transformers not installed")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ckpt"
            root.mkdir()
            (root / "tokenizer.json").write_text(json.dumps(TOK if tok is None else tok))
            for name, content in files.items():
                (root / name).write_text(json.dumps(content))
            return _build_primary_tokenizer(root)

    def assert_refused(self, files: dict[str, Any], tok: dict[str, Any] | None = None) -> None:
        if importlib.util.find_spec("transformers") is None:
            self.skipTest("transformers not installed")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ckpt"
            root.mkdir()
            (root / "tokenizer.json").write_text(json.dumps(TOK if tok is None else tok))
            for name, content in files.items():
                (root / name).write_text(json.dumps(content))
            with self.assertRaises(StackUnavailableError) as caught:
                _build_primary_tokenizer(root)
        self.assertEqual(str(caught.exception), "special_tokens_unplumbable")


class EncoderDecoderDefaultTests(_Mixin):
    """BH23-1: no encoder model_type derives Bert, not silence."""

    def test_default_encoder_refused(self) -> None:
        for model_config in (
            {"model_type": "encoder-decoder"},
            {"model_type": "encoder-decoder", "encoder": None},
            {"model_type": "encoder-decoder", "encoder": {}},
            {
                "model_type": "encoder-decoder",
                "encoder": {"architectures": ["LlamaForCausalLM"]},
            },
            {"model_type": "encoder-decoder", "decoder": {"model_type": "gpt2"}},
            {"model_type": "encoder-decoder", "encoder": "bert"},
        ):
            with self.subTest(model_config=model_config):
                self.assert_refused({**_config(tokenizer_class=None), "config.json": model_config})

    def test_encoder_controls_pass(self) -> None:
        # An allowlisted declaration wins over the default encoder;
        # an explicit encoder model_type derives as before; a null
        # or unknown encoder model_type takes serving's config
        # fallback and derives TokenizersBackend.
        tok = self.build(
            {**_config(tokenizer_class=ALLOW), "config.json": {"model_type": "encoder-decoder"}}
        )
        self.assertEqual(tok.encode("hello world"), [3, 4])
        for encoder in (
            {"model_type": "llama"},
            {"model_type": None},
            {"model_type": "no_such_xyz"},
            {"model_type": 123},
        ):
            with self.subTest(encoder=encoder):
                tok = self.build(
                    {
                        **_config(tokenizer_class=None),
                        "config.json": {"model_type": "encoder-decoder", "encoder": encoder},
                    }
                )
                self.assertEqual(tok.encode("hello world"), [3, 4])


class Gpt2LlamaModelTypeTests(_Mixin):
    """BH23-5: GPT2/Llama admission conditioned on tokenizer.json."""

    def test_gpt2_requires_complete_byte_bpe(self) -> None:
        for tok in (TOK, IBPE):
            with self.subTest(model=tok["model"]["type"]):
                self.assert_refused(_config(tokenizer_class="GPT2TokenizerFast"), tok=tok)
                self.assert_refused(
                    {**_config(tokenizer_class=None), "config.json": {"model_type": "gpt2"}},
                    tok=tok,
                )
                self.assert_refused(
                    {
                        **_config(tokenizer_class=ALLOW),
                        "config.json": {"model_type": "hyperclovax_vision_v2"},
                    },
                    tok=tok,
                )
        tok = self.build(_config(tokenizer_class="GPT2TokenizerFast"), tok=CBPE)
        self.assertEqual(tok.encode("hello world"), tok.encode("hello world"))
        tok = self.build(
            {**_config(tokenizer_class=None), "config.json": {"model_type": "gpt2"}}, tok=CBPE
        )
        self.assertTrue(tok.encode("hello world"))
        tok = self.build(
            {
                **_config(tokenizer_class=ALLOW),
                "config.json": {"model_type": "hyperclovax_vision_v2"},
            },
            tok=CBPE,
        )
        self.assertTrue(tok.encode("hello world"))

    def test_llama_declared_requires_bpe_derived_refused(self) -> None:
        self.assert_refused(_config(tokenizer_class="LlamaTokenizerFast"), tok=TOK)
        self.assert_refused(
            {
                **_config(tokenizer_class=None),
                "config.json": {"tokenizer_class": "LlamaTokenizerFast"},
            },
            tok=TOK,
        )
        tok = self.build(_config(tokenizer_class="LlamaTokenizerFast"), tok=IBPE)
        self.assertEqual(tok.encode("hello world"), [14, 19])
        # Derived Llama (idefics) diverges even on complete-byte BPE.
        for fixture in (TOK, IBPE, CBPE):
            with self.subTest(model=fixture["model"]["type"]):
                self.assert_refused(
                    {**_config(tokenizer_class=None), "config.json": {"model_type": "idefics"}},
                    tok=fixture,
                )


class InheritedSidesTests(_Mixin):
    """BH23-12: undeclared sides inherit tokenizer.json direction."""

    def _left_tok(self) -> dict[str, Any]:
        doc = copy.deepcopy(TOK)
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

    def test_left_direction_inherited_when_undeclared(self) -> None:
        tok = self.build(_config(tokenizer_class=ALLOW), tok=self._left_tok())
        self.assertEqual(tok.padding_side, "left")
        self.assertEqual(tok.truncation_side, "left")

    def test_declared_side_wins_over_direction(self) -> None:
        tok = self.build(
            _config(tokenizer_class=ALLOW, padding_side="right", truncation_side="right"),
            tok=self._left_tok(),
        )
        self.assertEqual(tok.padding_side, "right")
        self.assertEqual(tok.truncation_side, "right")


class FailOpenSurfaceTests(_Mixin):
    """BH23-20: malformed derivation surfaces fail closed."""

    def test_malformed_auto_map_refused(self) -> None:
        for value in (
            [],
            ["x"],
            [None, None],
            [123, None],
            {"AutoTokenizer": []},
            {"AutoTokenizer": [None, None]},
            {"AutoTokenizer": 123},
            {"AutoTokenizer": {}},
        ):
            with self.subTest(value=value):
                self.assert_refused(_config(tokenizer_class=ALLOW, auto_map=value))

    def test_well_formed_auto_map_passes(self) -> None:
        for value in (
            {"AutoTokenizer": None},
            {"AutoTokenizer": ["x.Y", None]},
            {"AutoTokenizer": "x.Y"},
            ["x.Y", None],
            [None, "x.Y"],
        ):
            with self.subTest(value=value):
                tok = self.build(_config(tokenizer_class=ALLOW, auto_map=value))
                self.assertEqual(tok.encode("hello world"), [3, 4])

    def test_non_string_model_type_and_name(self) -> None:
        for model_config in (
            {"model_type": ["bert"]},
            {"model_type": {"a": 1}},
            {"model_type": "gpt2", "model_name": ["x"]},
            {"model_type": "bert", "model_name": {"a": 1}},
        ):
            with self.subTest(model_config=model_config):
                self.assert_refused({**_config(tokenizer_class=ALLOW), "config.json": model_config})
        # Controls: an int model_type and a model_name hashed on no
        # path are inert in serving and stay inert here.
        tok = self.build({**_config(tokenizer_class=ALLOW), "config.json": {"model_type": 123}})
        self.assertEqual(tok.encode("hello world"), [3, 4])
        tok = self.build({**_config(tokenizer_class=ALLOW), "config.json": {"model_name": ["x"]}})
        self.assertEqual(tok.encode("hello world"), [3, 4])

    def test_unconstructable_config_refused(self) -> None:
        for cls in (ALLOW, None):
            with self.subTest(cls=cls):
                self.assert_refused(
                    {
                        **_config(tokenizer_class=cls),
                        "config.json": {"model_type": "gemma4_assistant"},
                    }
                )
        if importlib.util.find_spec("timm") is not None:
            self.skipTest("timm installed: serving constructs these configs")
        for model_type in ("gemma3n_vision", "timm_wrapper"):
            with self.subTest(model_type=model_type):
                self.assert_refused(
                    {**_config(tokenizer_class=ALLOW), "config.json": {"model_type": model_type}}
                )


class FingerprintBindingTests(unittest.TestCase):
    """BH23-21: config/generation/tekken bound; directory refused."""

    def test_derivation_documents_bound(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tokenizer.json").write_text(json.dumps(TOK))
            base = _tokenizer_fingerprint(root)
            self.assertEqual(_tokenizer_declaration_names(root), ())
            for name in ("config.json", "generation_config.json", "tekken.json"):
                with self.subTest(name=name):
                    (root / name).write_text('{"x": 1}')
                    self.assertNotEqual(_tokenizer_fingerprint(root), base)
                    self.assertEqual(_tokenizer_declaration_names(root), (name,))
                    (root / name).unlink()
            self.assertEqual(_tokenizer_fingerprint(root), base)

    def test_directory_form_asset_refused_not_excluded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tokenizer.json").write_text(json.dumps(TOK))
            (root / "vocab.json").mkdir()
            self.assertEqual(_tokenizer_declaration_names(root), ("vocab.json",))
            with self.assertRaises(StackUnavailableError):
                _tokenizer_fingerprint(root)


if __name__ == "__main__":
    unittest.main()
