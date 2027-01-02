"""Wave-30 specials repairs (BH30-4/16).

Spec: lane C of bug-hunt wave 30 (``agents_out/bughunt30/``),
execute-verified. BH30-4: BH29-10's
``refuse_undeclared_gpt2_default_roles`` refused only GPT2/GPT2Fast
names, so a checkpoint declaring any other tokenizer class measured
in ``LocalHFBackend`` with the bare ``tokenizer.json`` load while
serving registers that class's default specials (GPTNeoX/Qwen2:
length and encode diverge) or fails the load outright (Bert) --
the BH29-10 divergence via explicit declaration. The helper now
allowlist-gates the effective declared class (tokenizer_config
first, then config.json, the serving precedence
``validate_tokenizer_class`` mirrors) against doctor's allowlist
plus the conditional GPT2 names, before the all-roles-declared
early return (all-roles GPTNeoX still registers a pad default in
serving). BH30-16: a falsy non-string ``tokenizer_class`` in
tokenizer_config (0/false/[]/{}/0.0) slipped the helper through
the ``or`` fallthrough and the empty-string branch while serving
TypeErrors; the declared value is now type-checked itself, before
the early return, mirroring ``validate_tokenizer_class``.

Stated bounds pinned below, none suppressed: bogus and
``TokenizersBackend`` declarations refuse even though serving
currently falls back to a matching bare load (doctor's adjudicated
stricter stance: a future registry class must not silently enter
measurement); ``tokenizer_class=""`` in tokenizer_config with a
non-allowlist config.json class refuses on llama even though
serving/doctor admit-match there (fail-closed over-refusal of a
contradictory declaration; on gpt2 serving really does instantiate
the config.json class, execute-verified); the GPT2/Llama
conditional conditions beyond undeclared defaults (BPE model,
canonical pipeline, split_special_tokens, padding section) remain
doctor-only, as under BH29-10; a well-formed ``auto_map`` with all
roles declared stays admitted (serving loads with
trust_remote_code=False and matches the bare load, doctor admits),
while the undeclared-roles auto_map refusal is retained. Every
refused shape below constructed/measured pre-fix; every control
passed pre-fix and must keep passing.
"""

from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

from model_protocol_lab.core import StackUnavailableError
from model_protocol_lab.render_worker import (
    DeclaredSpecials,
    refuse_undeclared_gpt2_default_roles,
)
from tests.test_cycle314_wave23_specials import CBPE

_TEMPLATE = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
ROLES: dict[str, Any] = {"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>"}
_ALLOWLIST = (
    "PreTrainedTokenizer",
    "PreTrainedTokenizerFast",
    "MistralTokenizerFast",
    "LlamaTokenizer",
    "LlamaTokenizerFast",
)
_NON_ALLOWLIST = (
    "GPTNeoXTokenizer",
    "Qwen2TokenizerFast",
    "BertTokenizer",
    "RobertaTokenizerFast",
    "GemmaTokenizerFast",
    "MistralTokenizer",
    "TokenizersBackend",
    "BogusTokenizer",
    " PreTrainedTokenizerFast ",
    "pretrainedtokenizerfast",
)
_FALSY_NON_STRING = (0, False, [], {}, 0.0)


def _declared(roles: dict[str, Any]) -> DeclaredSpecials:
    return DeclaredSpecials(
        roles={**dict.fromkeys(ROLES), **roles},
        extra=[],
        model_specific={},
        added_tokens=[],
        named_specs={},
        extra_specs={},
        split_special_tokens=False,
        padding_side="right",
        truncation_side="right",
        model_max_length=None,
        add_prefix_space=False,
        add_bos_token=False,
        add_eos_token=False,
        add_bos_eos_declared=False,
    )


class _HelperMixin(unittest.TestCase):
    def assert_refused(
        self,
        config_doc: dict[str, Any] | None,
        declared: DeclaredSpecials,
        model_config: dict[str, Any],
    ) -> None:
        with self.assertRaises(StackUnavailableError) as caught:
            refuse_undeclared_gpt2_default_roles(config_doc, declared, model_config)
        self.assertEqual(str(caught.exception), "special_tokens_unplumbable")

    def assert_admitted(
        self,
        config_doc: dict[str, Any] | None,
        declared: DeclaredSpecials,
        model_config: dict[str, Any],
    ) -> None:
        self.assertIsNone(refuse_undeclared_gpt2_default_roles(config_doc, declared, model_config))


class DeclaredNonAllowlistClassHelperTests(_HelperMixin):
    """BH30-4: non-allowlist declared classes refuse in the helper.

    Kills the mutant that drops the allowlist clause (every refused
    shape then admits), the mutant that restores the
    all-roles-declared early return ahead of the class gate (the
    all-roles shapes then admit), and the mutant that drops the
    config.json fallthrough (the config-declared shapes then admit
    on llama).
    """

    def test_non_allowlist_declared_class_refused(self) -> None:
        for cls in _NON_ALLOWLIST:
            for model_type in ("llama", "gpt2"):
                with self.subTest(cls=cls, model_type=model_type):
                    self.assert_refused(
                        {"tokenizer_class": cls},
                        _declared({}),
                        {"model_type": model_type},
                    )

    def test_non_allowlist_all_roles_declared_refused(self) -> None:
        # Serving still registers class defaults (GPTNeoX pad) or
        # fails the load; declaring bos/eos/unk does not close it.
        for cls in ("GPTNeoXTokenizer", "Qwen2TokenizerFast", "BertTokenizer"):
            with self.subTest(cls=cls):
                self.assert_refused(
                    {"tokenizer_class": cls, **ROLES, "pad_token": "<pad>"},
                    _declared(dict(ROLES)),
                    {"model_type": "llama"},
                )

    def test_config_json_declared_class_refused(self) -> None:
        for tok_doc in (None, {}, {"tokenizer_class": None}):
            with self.subTest(tok_doc=tok_doc):
                self.assert_refused(
                    tok_doc,
                    _declared({}),
                    {"model_type": "llama", "tokenizer_class": "GPTNeoXTokenizer"},
                )
        # tokenizer_config wins over config.json in serving: an
        # allowlisted declaration overrides a non-allowlist
        # config.json class and stays admitted.
        self.assert_admitted(
            {"tokenizer_class": "PreTrainedTokenizerFast"},
            _declared({}),
            {"model_type": "gpt2", "tokenizer_class": "GPTNeoXTokenizer"},
        )

    def test_empty_string_class_precedence(self) -> None:
        # "" alone blocks derivation and matches serving's bare
        # load on both model types.
        for model_type in ("llama", "gpt2"):
            with self.subTest(model_type=model_type):
                self.assert_admitted(
                    {"tokenizer_class": ""}, _declared({}), {"model_type": model_type}
                )
        # On gpt2 serving instantiates the config.json class over
        # the empty tokenizer_config class (execute-verified
        # GPTNeoX, length 275); on llama it admit-matches and the
        # refusal is a stated fail-closed over-refusal.
        for model_type in ("gpt2", "llama"):
            with self.subTest(model_type=model_type):
                self.assert_refused(
                    {"tokenizer_class": ""},
                    _declared({}),
                    {"model_type": model_type, "tokenizer_class": "GPTNeoXTokenizer"},
                )

    def test_allowlist_and_conditional_controls_admitted(self) -> None:
        for cls in _ALLOWLIST:
            with self.subTest(cls=cls):
                self.assert_admitted(
                    {"tokenizer_class": cls}, _declared({}), {"model_type": "llama"}
                )
        # Conditional GPT2 with all roles declared stays admitted;
        # undeclared GPT2 defaults still refuse (BH29-10).
        self.assert_admitted(
            {"tokenizer_class": "GPT2TokenizerFast"},
            _declared(dict(ROLES)),
            {"model_type": "gpt2"},
        )
        self.assert_refused(
            {"tokenizer_class": "GPT2TokenizerFast"},
            _declared({}),
            {"model_type": "gpt2"},
        )
        # No class anywhere: llama derives the bare load, gpt2
        # derives GPT2 defaults.
        self.assert_admitted(None, _declared({}), {"model_type": "llama"})
        self.assert_refused(None, _declared({}), {"model_type": "gpt2"})

    def test_model_name_override_bounds(self) -> None:
        # Incorrect-hub model_name overrides an allowlisted
        # declaration with registered GPT2 on gpt2 (refuse), and
        # is inert on llama, whose registered class is the bare
        # backend (execute-verified match).
        self.assert_refused(
            {"tokenizer_class": "PreTrainedTokenizerFast"},
            _declared({}),
            {"model_type": "gpt2", "model_name": "qwen2"},
        )
        self.assert_admitted(
            {"tokenizer_class": "PreTrainedTokenizerFast"},
            _declared({}),
            {"model_type": "llama", "model_name": "qwen2"},
        )

    def test_auto_map_bound_retained(self) -> None:
        auto_map = {"auto_map": {"AutoTokenizer": ["x.Y", None]}}
        self.assert_refused(
            {"tokenizer_class": "PreTrainedTokenizerFast", **auto_map},
            _declared({}),
            {"model_type": "llama"},
        )
        self.assert_admitted(
            {"tokenizer_class": "PreTrainedTokenizerFast", **auto_map},
            _declared(dict(ROLES)),
            {"model_type": "llama"},
        )


class FalsyNonStringClassHelperTests(_HelperMixin):
    """BH30-16: falsy non-string tokenizer_class refuses.

    Kills the mutant that drops the tokenizer_config type clause
    (the falsy shapes then slip through the ``or`` fallthrough and
    the empty-string branch) and the mutant that restores the
    all-roles early return ahead of it.
    """

    def test_falsy_non_string_tokenizer_class_refused(self) -> None:
        for value in _FALSY_NON_STRING:
            for model_type in ("llama", "gpt2"):
                with self.subTest(value=repr(value), model_type=model_type):
                    self.assert_refused(
                        {"tokenizer_class": value},
                        _declared({}),
                        {"model_type": model_type},
                    )

    def test_falsy_non_string_all_roles_and_cfg_override_refused(self) -> None:
        for value in _FALSY_NON_STRING:
            with self.subTest(value=repr(value)):
                self.assert_refused(
                    {"tokenizer_class": value, **ROLES},
                    _declared(dict(ROLES)),
                    {"model_type": "llama"},
                )
                # An allowlisted config.json class does not rescue
                # a non-string tokenizer_config declaration; serving
                # TypeErrors on the declared value itself.
                self.assert_refused(
                    {"tokenizer_class": value},
                    _declared({}),
                    {
                        "model_type": "llama",
                        "tokenizer_class": "PreTrainedTokenizerFast",
                    },
                )

    def test_non_string_config_json_class_refused(self) -> None:
        for value in (*_FALSY_NON_STRING, 7, ["x"], {"x": 1}):
            with self.subTest(value=repr(value)):
                self.assert_refused(
                    {},
                    _declared({}),
                    {"model_type": "llama", "tokenizer_class": value},
                )

    def test_truthy_non_string_and_null_controls(self) -> None:
        for value in (7, ["x"], {"x": 1}, True):
            with self.subTest(value=repr(value)):
                self.assert_refused(
                    {"tokenizer_class": value},
                    _declared({}),
                    {"model_type": "llama"},
                )
        # Null/absent still falls through to an allowlisted
        # config.json class.
        self.assert_admitted(
            {"tokenizer_class": None},
            _declared({}),
            {"model_type": "llama", "tokenizer_class": "PreTrainedTokenizerFast"},
        )


class _LocalHfMixin(unittest.TestCase):
    """Tiny real GPT2/Llama checkpoints carrying the CBPE tokenizer."""

    def setUp(self) -> None:
        if importlib.util.find_spec("transformers") is None:
            self.skipTest("transformers not installed")
        if importlib.util.find_spec("torch") is None:
            self.skipTest("torch not installed")

    def _checkpoint(
        self,
        tmp: str,
        model_type: str,
        files: dict[str, Any] | None = None,
        config_extra: dict[str, Any] | None = None,
    ) -> Path:
        root = Path(tmp) / "ckpt"
        root.mkdir(parents=True)
        if model_type == "gpt2":
            from transformers import GPT2Config, GPT2LMHeadModel

            GPT2LMHeadModel(
                GPT2Config(
                    vocab_size=512,
                    n_layer=1,
                    n_embd=32,
                    n_head=4,
                    n_positions=2048,
                    eos_token_id=2,
                    bos_token_id=1,
                )
            ).save_pretrained(str(root))
        else:
            from transformers import LlamaConfig, LlamaForCausalLM

            LlamaForCausalLM(
                LlamaConfig(
                    vocab_size=512,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=1,
                    num_attention_heads=4,
                    num_key_value_heads=4,
                    max_position_embeddings=2048,
                    eos_token_id=2,
                    bos_token_id=1,
                )
            ).save_pretrained(str(root))
        (root / "tokenizer.json").write_text(json.dumps(CBPE), encoding="utf-8")
        (root / "generation_config.json").write_text(
            json.dumps({"eos_token_id": 2}), encoding="utf-8"
        )
        if config_extra:
            config = json.loads((root / "config.json").read_text(encoding="utf-8"))
            config.update(config_extra)
            (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
        for name, content in (files or {}).items():
            (root / name).write_text(
                content if isinstance(content, str) else json.dumps(content),
                encoding="utf-8",
            )
        return root

    def assert_backend_refused(self, root: Path) -> None:
        from model_protocol_lab.backends import LocalHFBackend

        with self.assertRaises(RuntimeError) as caught:
            LocalHFBackend(root)
        self.assertEqual(str(caught.exception), "local_backend_initialization_failed")

    def assert_backend_constructs(self, root: Path) -> None:
        from model_protocol_lab.backends import LocalHFBackend

        backend = LocalHFBackend(root)
        try:
            self.assertEqual(backend.encode("hello world"), (262, 267))
        finally:
            backend.close()


class DeclaredClassBackendTests(_LocalHfMixin):
    """BH30-4/16 at construction: the measuring path itself.

    Kills the mutant that drops the helper call from
    ``LocalHFBackend.__init__`` (every refused shape then
    constructs and measures) on top of the helper mutants above.
    """

    def test_non_allowlist_declared_class_refused(self) -> None:
        shapes = (
            ("gpt2", {"tokenizer_class": "GPTNeoXTokenizer"}),
            ("llama", {"tokenizer_class": "Qwen2TokenizerFast"}),
            ("gpt2", {"tokenizer_class": "BertTokenizer"}),
            (
                "gpt2",
                {"tokenizer_class": "GPTNeoXTokenizer", **ROLES, "pad_token": "<pad>"},
            ),
        )
        for model_type, tok_config in shapes:
            with (
                self.subTest(model_type=model_type, tok_config=tok_config),
                tempfile.TemporaryDirectory() as tmp,
            ):
                root = self._checkpoint(
                    tmp,
                    model_type,
                    {
                        "tokenizer_config.json": {
                            **tok_config,
                            "chat_template": _TEMPLATE,
                        }
                    },
                )
                self.assert_backend_refused(root)

    def test_config_json_declared_class_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._checkpoint(
                tmp,
                "llama",
                {"tokenizer_config.json": {"chat_template": _TEMPLATE}},
                config_extra={"tokenizer_class": "GPTNeoXTokenizer"},
            )
            self.assert_backend_refused(root)

    def test_falsy_non_string_class_refused(self) -> None:
        for value in (0, [], False):
            with self.subTest(value=repr(value)), tempfile.TemporaryDirectory() as tmp:
                root = self._checkpoint(
                    tmp,
                    "gpt2",
                    {
                        "tokenizer_config.json": {
                            "tokenizer_class": value,
                            "chat_template": _TEMPLATE,
                        }
                    },
                )
                self.assert_backend_refused(root)

    def test_allowlist_controls_construct(self) -> None:
        shapes = (
            ("gpt2", {"tokenizer_class": "PreTrainedTokenizerFast"}),
            ("llama", {"tokenizer_class": "LlamaTokenizerFast"}),
            ("llama", {"tokenizer_class": "MistralTokenizerFast"}),
            ("gpt2", {"tokenizer_class": ""}),
            ("gpt2", {"tokenizer_class": "GPT2TokenizerFast", **ROLES}),
            ("llama", {}),
        )
        for model_type, tok_config in shapes:
            with (
                self.subTest(model_type=model_type, tok_config=tok_config),
                tempfile.TemporaryDirectory() as tmp,
            ):
                root = self._checkpoint(
                    tmp,
                    model_type,
                    {
                        "tokenizer_config.json": {
                            **tok_config,
                            "chat_template": _TEMPLATE,
                        }
                    },
                )
                self.assert_backend_constructs(root)


if __name__ == "__main__":
    unittest.main()
