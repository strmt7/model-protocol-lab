"""Wave-22 specials parity repairs (BH22-1/5/11/12).

Spec: serving parity on transformers 5.27.1, execute-verified in
``~/workspace/agents_out/bughunt22/design_specials.md``. The
effective tokenizer class is resolved including config.json
derivation and the incorrect-hub-class override; the tokenizer.json
post-processor survives plumbing unless the map declares
add_bos/add_eos; method-colliding declaration keys and
non-iterable ``model_input_names`` fail closed; the HF backend
identity binds the slow-tokenizer files serving's fingerprint
binds. Every refused shape below certified pre-fix.
"""

from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from model_protocol_lab.backends import _manifest, _tokenizer_declaration_names
from model_protocol_lab.core import StackUnavailableError
from model_protocol_lab.doctor import _build_primary_tokenizer
from model_protocol_lab.render_worker import (
    _DECLARATION_COLLISION_KEYS,
    _init_worker,
    declared_specials_from_docs,
    validate_tokenizer_class,
)
from model_protocol_lab.servingbackends import _TOKENIZER_ASSETS

TOK: dict[str, Any] = {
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
    "bos_token": "<s>",
    "eos_token": "</s>",
    "unk_token": "<unk>",
}
ALLOW = "PreTrainedTokenizerFast"


def _write(root: Path, files: dict[str, Any], tok: dict[str, Any] | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "tokenizer.json").write_text(json.dumps(TOK if tok is None else tok), encoding="utf-8")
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


class _Mixin(unittest.TestCase):
    def build(self, files: dict[str, Any], tok: dict[str, Any] | None = None) -> Any:
        try:
            import transformers  # noqa: F401
        except ImportError:
            self.skipTest("transformers not installed")
        with tempfile.TemporaryDirectory() as tmp:
            return _build_primary_tokenizer(_write(Path(tmp) / "ckpt", files, tok))

    def assert_refused(self, files: dict[str, Any], tok: dict[str, Any] | None = None) -> None:
        try:
            import transformers  # noqa: F401
        except ImportError:
            self.skipTest("transformers not installed")
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", files, tok)
            with self.assertRaises(StackUnavailableError) as caught:
                _build_primary_tokenizer(root)
        self.assertEqual(str(caught.exception), "special_tokens_unplumbable")


class ConfigJsonDerivationTests(_Mixin):
    """BH22-1: config.json derivation cannot bypass the allowlist.

    Mutants killed: reading only tokenizer_config (bert/qwen2
    shapes pass), ignoring the incorrect-hub-class override
    (qwen2-over-allow passes), treating "" as absent (bert
    classempty refused / Qwen2 mismatch passes), ignoring
    model_name, ignoring the encoder sub-config.
    """

    def test_model_type_derivation_refused(self) -> None:
        for model_type in ("bert", "roberta", "qwen2", "gemma", "clip", "bart", "whisper"):
            with self.subTest(model_type=model_type):
                self.assert_refused(
                    {**_config(tokenizer_class=None), "config.json": {"model_type": model_type}}
                )
                self.assert_refused({"config.json": {"model_type": model_type}})

    def test_serving_fail_derivations_refused(self) -> None:
        for model_type in ("t5", "albert", "xlnet", "marian", "siglip"):
            with self.subTest(model_type=model_type):
                self.assert_refused(
                    {**_config(tokenizer_class=None), "config.json": {"model_type": model_type}}
                )
        self.assert_refused({**_config(tokenizer_class=None), "config.json": {"model_type": None}})
        self.assert_refused(
            {**_config(tokenizer_class=None), "config.json": {"model_type": ["bert"]}}
        )

    def test_config_json_tokenizer_class_refused(self) -> None:
        for value in (
            "BertTokenizerFast",
            "Qwen2TokenizerFast",
            "LlamaTokenizerFast",
            123,
            "NoSuch",
            "MistralTokenizer",
        ):
            with self.subTest(value=value):
                # LlamaTokenizerFast is allowlisted; it must pass.
                files = {**_config(tokenizer_class=None), "config.json": {"tokenizer_class": value}}
                if value == "LlamaTokenizerFast":
                    self.assertEqual(
                        self.build(files).encode("hello", add_special_tokens=False), [3]
                    )
                else:
                    self.assert_refused(files)

    def test_incorrect_hub_class_override_refused(self) -> None:
        self.assert_refused(
            {**_config(tokenizer_class=ALLOW), "config.json": {"model_type": "qwen2"}}
        )
        self.assert_refused(
            {
                **_config(tokenizer_class=ALLOW),
                "config.json": {"model_type": "bert", "model_name": "qwen2"},
            }
        )
        self.assert_refused(
            {
                **_config(tokenizer_class=""),
                "config.json": {"model_type": "bert", "tokenizer_class": "Qwen2TokenizerFast"},
            }
        )

    def test_gpt2_derivation_conditional(self) -> None:
        tok = self.build({**_config(tokenizer_class=None), "config.json": {"model_type": "gpt2"}})
        self.assertEqual(tok.encode("hello", add_special_tokens=False), [3])
        self.assert_refused(
            {
                **_config(tokenizer_class=None, split_special_tokens=True),
                "config.json": {"model_type": "gpt2"},
            }
        )
        self.assert_refused(
            {
                **_config(tokenizer_class=None, split_special_tokens=True),
                "config.json": {"tokenizer_class": "GPT2TokenizerFast"},
            }
        )
        # Incorrect-set override to GPT2 is conditional too.
        self.assert_refused(
            {
                **_config(tokenizer_class=ALLOW, split_special_tokens=True),
                "config.json": {"model_type": "hyperclovax_vision_v2"},
            }
        )

    def test_backend_derivations_pass(self) -> None:
        # llama/mistral/unknown/absent/empty/non-string model_type and
        # an empty-string declared class all derive TokenizersBackend
        # in serving; refusing them would break supported checkpoints.
        for model_config in (
            {"model_type": "llama"},
            {"model_type": "mistral"},
            {"model_type": "no_such_type_xyz"},
            {"model_type": "phi3"},
            {"model_type": 123},
            {"model_type": ""},
            {},
            {"architectures": ["BertForMaskedLM"]},
        ):
            with self.subTest(model_config=model_config):
                tok = self.build({**_config(tokenizer_class=None), "config.json": model_config})
                self.assertEqual(tok.encode("hello", add_special_tokens=False), [3])
        tok = self.build({**_config(tokenizer_class=""), "config.json": {"model_type": "bert"}})
        self.assertEqual(tok.pad_token, None)
        tok = self.build(_config(tokenizer_class=None))  # no config.json at all
        self.assertEqual(tok.encode("hello", add_special_tokens=False), [3])
        # Allowlisted declaration wins over a non-incorrect mismatch.
        tok = self.build({**_config(tokenizer_class=ALLOW), "config.json": {"model_type": "bert"}})
        self.assertEqual(tok.pad_token, None)
        # Non-string config class is inert behind an allowlisted hub.
        tok = self.build(
            {
                **_config(tokenizer_class=ALLOW),
                "config.json": {"model_type": "llama", "tokenizer_class": 123},
            }
        )
        self.assertEqual(tok.encode("hello", add_special_tokens=False), [3])

    def test_auto_map_does_not_block_derivation(self) -> None:
        self.assert_refused(
            {
                **_config(tokenizer_class=None, auto_map={"AutoTokenizer": ["x.Y", None]}),
                "config.json": {"model_type": "bert"},
            }
        )
        self.assert_refused(
            {**_config(tokenizer_class=None, auto_map="x"), "config.json": {"model_type": "bert"}}
        )

    def test_encoder_decoder_derives_from_encoder(self) -> None:
        self.assert_refused(
            {
                **_config(tokenizer_class=None),
                "config.json": {
                    "model_type": "encoder-decoder",
                    "encoder": {"model_type": "bert"},
                    "decoder": {"model_type": "gpt2"},
                },
            }
        )

    def test_no_transformers_fallback_fails_closed(self) -> None:
        declared = declared_specials_from_docs({**BASE, "tokenizer_class": ALLOW}, None)
        with mock.patch.dict(sys.modules, {"transformers.models.auto.tokenization_auto": None}):
            validate_tokenizer_class({"tokenizer_class": ALLOW}, declared, None)
            with self.assertRaises(StackUnavailableError):
                validate_tokenizer_class(
                    {"tokenizer_class": None}, declared, {"model_type": "bert"}
                )

    def test_mistral_common_registration_refused(self) -> None:
        fake = types.ModuleType("transformers.models.auto.tokenization_auto")
        fake.TOKENIZER_MAPPING_NAMES = {"mistralx": "MistralCommonBackend"}  # type: ignore[attr-defined]
        fake.MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS = set()  # type: ignore[attr-defined]
        declared = declared_specials_from_docs({**BASE, "tokenizer_class": ALLOW}, None)
        with (
            mock.patch.dict(sys.modules, {"transformers.models.auto.tokenization_auto": fake}),
            self.assertRaises(StackUnavailableError),
        ):
            validate_tokenizer_class(
                {"tokenizer_class": ALLOW}, declared, {"model_type": "mistralx"}
            )


def _pp_tok(kind: str) -> dict[str, Any]:
    template = {
        "type": "TemplateProcessing",
        "single": [
            {"SpecialToken": {"id": "<s>", "type_id": 0}},
            {"Sequence": {"id": "A", "type_id": 0}},
            {"SpecialToken": {"id": "</s>", "type_id": 0}},
        ],
        "pair": [
            {"SpecialToken": {"id": "<s>", "type_id": 0}},
            {"Sequence": {"id": "A", "type_id": 0}},
            {"SpecialToken": {"id": "</s>", "type_id": 0}},
            {"Sequence": {"id": "B", "type_id": 1}},
            {"SpecialToken": {"id": "</s>", "type_id": 1}},
        ],
        "special_tokens": {
            "</s>": {"id": "</s>", "ids": [2], "tokens": ["</s>"]},
            "<s>": {"id": "<s>", "ids": [1], "tokens": ["<s>"]},
        },
    }
    processors: dict[str, Any] = {
        "template": template,
        "bert": {"type": "BertProcessing", "sep": ["</s>", 2], "cls": ["<s>", 1]},
        "roberta": {
            "type": "RobertaProcessing",
            "sep": ["</s>", 2],
            "cls": ["<s>", 1],
            "trim_offsets": True,
            "add_prefix_space": False,
        },
        "sequence": {"type": "Sequence", "processors": [template]},
    }
    tok = copy.deepcopy(TOK)
    tok["post_processor"] = processors[kind]
    return tok


class PostProcessorTests(_Mixin):
    """BH22-5: plumbing preserves the tokenizer.json post-processor.

    Mutants killed: unconditional add_bos/eos setters (base shape
    loses [1, ..., 2]), skipping setters whenever no parts install
    (explicit map False shapes keep the post-processor serving
    strips), treating config add_bos as declared.
    """

    def test_post_processor_preserved_undeclared(self) -> None:
        for kind in ("template", "bert", "roberta", "sequence"):
            with self.subTest(kind=kind):
                tok = self.build(_config(tokenizer_class=ALLOW), tok=_pp_tok(kind))
                self.assertEqual(tok.encode("hello world"), [1, 3, 4, 2])
                pair = [1, 3, 2, 2, 4, 2] if kind == "roberta" else [1, 3, 2, 4, 2]
                self.assertEqual(tok.encode("hello", "world"), pair)
                self.assertEqual(tok.encode("hello world", add_special_tokens=False), [3, 4])

    def test_config_add_bos_ignored_preserves(self) -> None:
        for value in (True, False):
            with self.subTest(value=value):
                tok = self.build(
                    _config(tokenizer_class=ALLOW, add_bos_token=value), tok=_pp_tok("template")
                )
                self.assertEqual(tok.encode("hello world"), [1, 3, 4, 2])

    def test_map_explicit_false_strips_like_serving(self) -> None:
        for map_doc in ({"add_bos_token": False}, {"add_eos_token": False}):
            with self.subTest(map_doc=map_doc):
                tok = self.build(
                    {**_config(tokenizer_class=ALLOW), "special_tokens_map.json": map_doc},
                    tok=_pp_tok("template"),
                )
                self.assertEqual(tok.encode("hello world"), [3, 4])

    def test_map_add_bos_true_replaces(self) -> None:
        tok = self.build(
            {**_config(tokenizer_class=ALLOW), "special_tokens_map.json": {"add_bos_token": True}},
            tok=_pp_tok("template"),
        )
        self.assertEqual(tok.encode("hello world"), [1, 3, 4])

    def test_decoder_skips_map_declaration(self) -> None:
        files = {
            **_config(
                tokenizer_class=ALLOW,
                added_tokens_decoder={"0": {"content": "<unk>", "special": True}},
            ),
            "special_tokens_map.json": {"add_bos_token": False},
        }
        tok = self.build(files, tok=_pp_tok("template"))
        self.assertEqual(tok.encode("hello world"), [1, 3, 4, 2])

    def test_worker_frame_declared_flag_validated(self) -> None:
        _tok, status = _init_worker({"add_bos_eos_declared": 1})
        self.assertEqual(status["code"], "tokenizer_load_failed")


class DeclarationKeyTests(_Mixin):
    """BH22-11: method-colliding keys / model_input_names fail closed.

    Mutants killed: denylist subset (lane's 12 only), checking only
    one document, checking the map when a decoder skips it,
    refusing list-form model_input_names.
    """

    def test_colliding_keys_refused_both_docs(self) -> None:
        for key in ("encode", "decode", "get_vocab", "all_special_ids", "model", "__class__"):
            with self.subTest(key=key):
                self.assert_refused(_config(tokenizer_class=ALLOW, **{key: "x"}))
                self.assert_refused(
                    {**_config(tokenizer_class=ALLOW), "special_tokens_map.json": {key: "x"}}
                )

    def test_decoder_skips_map_collision(self) -> None:
        tok = self.build(
            {
                **_config(
                    tokenizer_class=ALLOW,
                    added_tokens_decoder={"0": {"content": "<unk>", "special": True}},
                ),
                "special_tokens_map.json": {"encode": "x"},
            }
        )
        self.assertEqual(tok.encode("hello", add_special_tokens=False), [3])
        # The config document itself is never skipped.
        self.assert_refused(
            _config(
                tokenizer_class=ALLOW,
                added_tokens_decoder={"0": {"content": "<unk>", "special": True}},
                encode="x",
            )
        )

    def test_model_input_names_shapes(self) -> None:
        for value in (None, 123, True, 1.5):
            with self.subTest(value=value):
                self.assert_refused(_config(tokenizer_class=ALLOW, model_input_names=value))
                self.assert_refused(
                    {
                        **_config(tokenizer_class=ALLOW),
                        "special_tokens_map.json": {"model_input_names": value},
                    }
                )
        self.assert_refused(
            {
                **_config(tokenizer_class=ALLOW),
                "special_tokens_map.json": {"model_input_names": {"a": "b"}},
            }
        )
        tok = self.build(_config(tokenizer_class=ALLOW, model_input_names=["input_ids"]))
        self.assertEqual(tok.encode("hello", add_special_tokens=False), [3])

    def test_collision_census_matches_transformers(self) -> None:
        try:
            import transformers
        except ImportError:
            self.skipTest("transformers not installed")
        derived: set[str] = {"all_special_ids"}
        for name in ("PreTrainedTokenizerFast", "GPT2TokenizerFast", "LlamaTokenizerFast"):
            cls = getattr(transformers, name)
            derived.update(k for k in dir(cls) if callable(getattr(cls, k, None)))
        # Dunder callables drift with the CPython version (e.g.
        # __getstate__ 3.11+, __replace__ 3.13+); the denylist carries
        # the union and may be stricter than one interpreter, but no
        # non-dunder serving collision may be missing.
        self.assertEqual(derived - set(_DECLARATION_COLLISION_KEYS), set())
        extras = set(_DECLARATION_COLLISION_KEYS) - derived
        self.assertTrue(all(k.startswith("__") for k in extras), extras)


class DeclarationNamesTests(unittest.TestCase):
    """BH22-12: HF identity binds the slow-tokenizer files.

    Mutants killed: omitting any of the four names, including a
    symlinked name without refusal.
    """

    def test_names_agree_with_serving_assets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in _TOKENIZER_ASSETS:
                (root / name).write_text("x", encoding="utf-8")
            names = _tokenizer_declaration_names(root)
        self.assertEqual(set(names) | {"tokenizer.json"}, set(_TOKENIZER_ASSETS))

    def test_slow_files_bound_and_symlink_refused(self) -> None:
        for name in ("vocab.json", "merges.txt", "vocab.txt", "tokenizer.model"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "tokenizer.json").write_text("{}", encoding="utf-8")
                self.assertEqual(_tokenizer_declaration_names(root), ())
                (root / name).write_bytes(b"a")
                self.assertEqual(_tokenizer_declaration_names(root), (name,))
                record = _manifest(root, ("tokenizer.json", name))
                self.assertEqual([r["name"] for r in record], ["tokenizer.json", name])
                (root / name).unlink()
                (root / "real").write_bytes(b"x")
                (root / name).symlink_to(root / "real")
                self.assertEqual(_tokenizer_declaration_names(root), (name,))
                with self.assertRaises(StackUnavailableError):
                    _manifest(root, ("tokenizer.json", name))


if __name__ == "__main__":
    unittest.main()
