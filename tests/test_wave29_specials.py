"""Wave-29 specials repairs (BH29-10/11/12).

Spec: lane C of bug-hunt wave 29
(``agents_out/bughunt29/laneC/`` probes), execute-verified.
BH29-10: BH28-1's GPT2 undeclared-defaults refusal was
doctor/render only; ``LocalHFBackend`` construction -- the
measuring path behind CLI run/transfer, MCP ``local_hf``,
surface-noise, and verify ``--determinism`` -- still measured
GPT2 checkpoints whose bos/eos/unk serving defaults to
``<|endoftext|>`` (serving length 270, roles set) with the roles
unset and the literal encoded byte-wise (length 269). Construction
now refuses the same shape with the same
``special_tokens_unplumbable`` code (surfacing as the backend's
fixed ``local_backend_initialization_failed``, the BH25-17
precedent); all-declared GPT2 and declared-non-GPT2-class
controls still construct. BH29-11: ``unk_token == ""`` combined
with an empty bos or eos recurses in the serving load
(``RecursionError``) while the lab admitted it; admission and
construction now refuse the resolved combination, while lone
empty roles and empty bos+eos with a non-empty/absent unk --
which serving loads -- stay admitted. BH29-12: ``config.json``
over the 128 MiB declaration cap refused on the primary loader
but loaded on the serving/vLLM arm, whose ``AutoTokenizer``
re-reads it uncapped; the oversize guard now covers it with the
primary code. Oversize is exercised by patching the cap down,
never by writing 128 MiB fixtures. Every refused shape below
loaded, constructed, or measured pre-fix; every control passed
pre-fix and must keep passing.
"""

from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

from model_protocol_lab import doctor
from model_protocol_lab.core import StackUnavailableError
from model_protocol_lab.doctor import _build_primary_tokenizer
from model_protocol_lab.render_worker import (
    DeclaredSpecials,
    refuse_undeclared_gpt2_default_roles,
)
from model_protocol_lab.servingbackends import VllmOfflineBackend, _load_hf_tokenizer
from tests.test_cycle314_wave23_specials import CBPE

_TEMPLATE = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
ROLES: dict[str, Any] = {"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>"}
BASE: dict[str, Any] = {**ROLES, "chat_template": _TEMPLATE}
_LLAMA_CONFIG: dict[str, Any] = {
    "model_type": "llama",
    "max_position_embeddings": 2048,
    "eos_token_id": 2,
}
_DOC_SIZE = 512


def _write(root: Path, files: dict[str, Any] | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "tokenizer.json").write_text(json.dumps(CBPE), encoding="utf-8")
    for name, content in (files or {}).items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            content if isinstance(content, str) else json.dumps(content),
            encoding="utf-8",
        )
    return root


def _padded_json(doc: Any, size: int = _DOC_SIZE) -> str:
    text = doc if isinstance(doc, str) else json.dumps(doc)
    assert len(text) <= size
    return text + " " * (size - len(text))


def _serving_files(**extra: Any) -> dict[str, Any]:
    return {
        "tokenizer_config.json": {**BASE, "tokenizer_class": "PreTrainedTokenizerFast"},
        "config.json": dict(_LLAMA_CONFIG),
        "generation_config.json": {"eos_token_id": 1},
        **extra,
    }


def _backend(root: Path) -> VllmOfflineBackend:
    return VllmOfflineBackend(root, tokenizer=object(), kv_cache_memory_bytes=1 << 20)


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


class _Mixin(unittest.TestCase):
    def setUp(self) -> None:
        if importlib.util.find_spec("transformers") is None:
            self.skipTest("transformers not installed")

    def assert_code(self, code: str, fn: Any, *args: Any) -> None:
        with self.assertRaises(StackUnavailableError) as caught:
            fn(*args)
        self.assertEqual(str(caught.exception), code)


class _LocalHfMixin(_Mixin):
    """Tiny real GPT2/Llama checkpoints carrying the CBPE tokenizer."""

    def _checkpoint(self, tmp: str, model_type: str, files: dict[str, Any] | None = None) -> Path:
        if importlib.util.find_spec("torch") is None:
            self.skipTest("torch not installed")
        root = Path(tmp) / "ckpt"
        root.mkdir(parents=True)
        if model_type == "gpt2":
            from transformers import GPT2Config, GPT2LMHeadModel

            config = GPT2Config(
                vocab_size=512,
                n_layer=1,
                n_embd=32,
                n_head=4,
                n_positions=2048,
                eos_token_id=2,
                bos_token_id=1,
            )
            GPT2LMHeadModel(config).save_pretrained(str(root))
        else:
            from transformers import LlamaConfig, LlamaForCausalLM

            config = LlamaConfig(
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
            LlamaForCausalLM(config).save_pretrained(str(root))
        (root / "tokenizer.json").write_text(json.dumps(CBPE), encoding="utf-8")
        (root / "generation_config.json").write_text(
            json.dumps({"eos_token_id": 2}), encoding="utf-8"
        )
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


class Gpt2UndeclaredDefaultsBackendTests(_LocalHfMixin):
    """BH29-10: construction refuses GPT2 undeclared defaults.

    Kills the mutant that drops the
    ``refuse_undeclared_gpt2_default_roles`` call from
    ``LocalHFBackend.__init__`` (every refused shape then
    constructs and measures) and the mutant that refuses on
    model_type alone (the declared-non-GPT2-class control then
    fails to construct).
    """

    def test_gpt2_no_tokenizer_config_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assert_backend_refused(self._checkpoint(tmp, "gpt2"))

    def test_gpt2_declared_class_only_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._checkpoint(
                tmp,
                "gpt2",
                {
                    "tokenizer_config.json": {
                        "tokenizer_class": "GPT2TokenizerFast",
                        "chat_template": _TEMPLATE,
                    }
                },
            )
            self.assert_backend_refused(root)

    def test_gpt2_partial_roles_refused(self) -> None:
        for declared in ({"bos_token": "<s>"}, {"bos_token": "<s>", "eos_token": "</s>"}):
            with self.subTest(declared=sorted(declared)), tempfile.TemporaryDirectory() as tmp:
                root = self._checkpoint(
                    tmp,
                    "gpt2",
                    {
                        "tokenizer_config.json": {
                            "tokenizer_class": "GPT2TokenizerFast",
                            **declared,
                            "chat_template": _TEMPLATE,
                        }
                    },
                )
                self.assert_backend_refused(root)

    def test_gpt2_map_null_role_refused(self) -> None:
        # The map wins per role, so a map null un-declares the
        # config's eos and serving defaults it again.
        with tempfile.TemporaryDirectory() as tmp:
            root = self._checkpoint(
                tmp,
                "gpt2",
                {
                    "tokenizer_config.json": {**BASE, "tokenizer_class": "GPT2TokenizerFast"},
                    "special_tokens_map.json": {"eos_token": None},
                },
            )
            self.assert_backend_refused(root)

    def test_llama_with_declared_gpt2_class_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._checkpoint(
                tmp,
                "llama",
                {
                    "tokenizer_config.json": {
                        "tokenizer_class": "GPT2TokenizerFast",
                        "chat_template": _TEMPLATE,
                    }
                },
            )
            self.assert_backend_refused(root)

    def test_gpt2_all_declared_control_constructs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._checkpoint(
                tmp,
                "gpt2",
                {"tokenizer_config.json": {**BASE, "tokenizer_class": "GPT2TokenizerFast"}},
            )
            self.assert_backend_constructs(root)

    def test_gpt2_roles_declared_in_map_control_constructs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._checkpoint(
                tmp,
                "gpt2",
                {
                    "tokenizer_config.json": {
                        "tokenizer_class": "GPT2TokenizerFast",
                        "chat_template": _TEMPLATE,
                    },
                    "special_tokens_map.json": dict(ROLES),
                },
            )
            self.assert_backend_constructs(root)

    def test_gpt2_declared_non_gpt2_class_control_constructs(self) -> None:
        # Serving loads the declared class without registering
        # GPT2 defaults, so the bare load matches it exactly.
        for cls in ("PreTrainedTokenizerFast", "LlamaTokenizerFast", ""):
            with self.subTest(cls=cls), tempfile.TemporaryDirectory() as tmp:
                root = self._checkpoint(
                    tmp,
                    "gpt2",
                    {
                        "tokenizer_config.json": {
                            "tokenizer_class": cls,
                            "chat_template": _TEMPLATE,
                        }
                    },
                )
                self.assert_backend_constructs(root)

    def test_llama_no_roles_control_constructs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assert_backend_constructs(self._checkpoint(tmp, "llama"))

    def test_mcp_local_hf_refused(self) -> None:
        # The executed measuring path: MCP tool_probe over
        # local_hf measured the undeclared shape pre-fix
        # (baseline_all_abstained over real generations).
        from model_protocol_lab.mcp_server import MCPError, tool_probe

        with tempfile.TemporaryDirectory() as tmp:
            root = self._checkpoint(tmp, "gpt2")
            params = {
                "prompt": "<|endoftext|> hello",
                "fixtures": [
                    {
                        "id": "f1",
                        "messages": [{"role": "user", "content": "hello"}],
                        "expected": "world",
                    }
                ],
                "boundary": [2],
                "backend": {"kind": "local_hf", "checkpoint": str(root)},
                "max_new_tokens": 2,
                "seed": 0,
            }
            with self.assertRaises(MCPError) as caught:
                tool_probe(params)
            self.assertEqual(caught.exception.code, -32602)


class Gpt2DefaultRolesHelperTests(_Mixin):
    """BH29-10 helper branches: unprovable effective classes."""

    def test_auto_map_and_non_string_class_refused(self) -> None:
        declared = _declared({})
        for config_doc in (
            {"auto_map": {"AutoTokenizer": ["x.Y", None]}},
            {"auto_map": ["x.Y", None]},
            {"tokenizer_class": 7},
        ):
            with self.subTest(config_doc=config_doc):
                self.assert_code(
                    "special_tokens_unplumbable",
                    refuse_undeclared_gpt2_default_roles,
                    config_doc,
                    declared,
                    {"model_type": "llama"},
                )

    def test_model_name_override_refused(self) -> None:
        # A model_name in the incorrect-hub-class set makes
        # serving instantiate registered GPT2 over the declared
        # class, defaults included.
        self.assert_code(
            "special_tokens_unplumbable",
            refuse_undeclared_gpt2_default_roles,
            {"tokenizer_class": "PreTrainedTokenizerFast"},
            _declared({}),
            {"model_type": "gpt2", "model_name": "qwen2"},
        )

    def test_all_declared_and_non_gpt2_controls_pass(self) -> None:
        refuse_undeclared_gpt2_default_roles(
            {"tokenizer_class": "GPT2TokenizerFast"},
            _declared(dict(ROLES)),
            {"model_type": "gpt2"},
        )
        refuse_undeclared_gpt2_default_roles(
            {"tokenizer_class": "PreTrainedTokenizerFast"},
            _declared({}),
            {"model_type": "gpt2", "model_name": "gpt2"},
        )
        refuse_undeclared_gpt2_default_roles(None, _declared({}), {"model_type": "llama"})


class EmptyUnkRoleCombinationTests(_LocalHfMixin):
    """BH29-11: empty unk + empty bos/eos refuses everywhere.

    Kills the mutant that drops the combination check from
    ``declared_specials_from_docs`` (the primary loader and
    LocalHFBackend then admit the shape serving recurses on)
    and the mutant that drops the serving-arm guard call from
    ``_load_hf_tokenizer`` / ``VllmOfflineBackend`` (the serving
    load then raises a raw RecursionError / the backend
    constructs over it).
    """

    _COMBOS = (
        {"bos_token": "", "eos_token": "</s>", "unk_token": ""},
        {"bos_token": "<s>", "eos_token": "", "unk_token": ""},
        {"bos_token": "", "eos_token": "", "unk_token": ""},
        {"bos_token": "", "unk_token": ""},
        {"eos_token": "", "unk_token": ""},
    )

    def test_primary_refuses_combinations(self) -> None:
        for roles in self._COMBOS:
            with self.subTest(roles=roles), tempfile.TemporaryDirectory() as tmp:
                root = _write(
                    Path(tmp) / "ckpt",
                    {
                        "tokenizer_config.json": {
                            "tokenizer_class": "PreTrainedTokenizerFast",
                            **roles,
                            "chat_template": _TEMPLATE,
                        },
                        "config.json": dict(_LLAMA_CONFIG),
                    },
                )
                self.assert_code("special_tokens_unplumbable", _build_primary_tokenizer, root)

    def test_primary_refuses_map_and_dict_form_combinations(self) -> None:
        shapes = (
            {
                "tokenizer_config.json": {**BASE, "tokenizer_class": "PreTrainedTokenizerFast"},
                "special_tokens_map.json": dict.fromkeys(ROLES, ""),
                "config.json": dict(_LLAMA_CONFIG),
            },
            {
                "tokenizer_config.json": {
                    "tokenizer_class": "PreTrainedTokenizerFast",
                    "chat_template": _TEMPLATE,
                    "extra_special_tokens": dict.fromkeys(ROLES, ""),
                },
                "config.json": dict(_LLAMA_CONFIG),
            },
        )
        for files in shapes:
            with tempfile.TemporaryDirectory() as tmp:
                root = _write(Path(tmp) / "ckpt", files)
                self.assert_code("special_tokens_unplumbable", _build_primary_tokenizer, root)

    def test_serving_and_vllm_refuse_combination(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(
                Path(tmp) / "ckpt",
                _serving_files(
                    **{
                        "tokenizer_config.json": {
                            "tokenizer_class": "PreTrainedTokenizerFast",
                            "bos_token": "",
                            "eos_token": "</s>",
                            "unk_token": "",
                            "chat_template": _TEMPLATE,
                        }
                    }
                ),
            )
            self.assert_code("special_tokens_unplumbable", _load_hf_tokenizer, root)
            self.assert_code("special_tokens_unplumbable", _backend, root)

    def test_local_hf_refuses_combination(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._checkpoint(
                tmp,
                "llama",
                {
                    "tokenizer_config.json": {
                        "tokenizer_class": "PreTrainedTokenizerFast",
                        "bos_token": "<s>",
                        "eos_token": "",
                        "unk_token": "",
                        "chat_template": _TEMPLATE,
                    },
                },
            )
            self.assert_backend_refused(root)

    def test_legit_empty_forms_control_admitted(self) -> None:
        # Serving loads each of these and the lab matched it
        # pre-fix; the refusal must not widen to them.
        controls = (
            {"bos_token": "<s>", "eos_token": "</s>", "unk_token": ""},
            {"bos_token": "", "eos_token": "", "unk_token": "<unk>"},
            {"bos_token": "", "eos_token": ""},
            {"unk_token": ""},
            {**ROLES, "pad_token": "", "sep_token": "", "cls_token": "", "mask_token": ""},
        )
        for roles in controls:
            with self.subTest(roles=roles), tempfile.TemporaryDirectory() as tmp:
                root = _write(
                    Path(tmp) / "ckpt",
                    {
                        "tokenizer_config.json": {
                            "tokenizer_class": "PreTrainedTokenizerFast",
                            **roles,
                            "chat_template": _TEMPLATE,
                        },
                        "config.json": dict(_LLAMA_CONFIG),
                        "generation_config.json": {"eos_token_id": 1},
                    },
                )
                tokenizer = _build_primary_tokenizer(root)
                self.assertEqual(
                    tokenizer.encode("hello world", add_special_tokens=False),
                    [262, 267],
                )
                self.assertEqual(
                    _load_hf_tokenizer(root).encode("hello world", add_special_tokens=False),
                    [262, 267],
                )
                self.assertEqual(_backend(root)._declared_eos_ids, (1, 2))

    def test_local_hf_lone_empty_unk_control_constructs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._checkpoint(
                tmp,
                "gpt2",
                {
                    "tokenizer_config.json": {
                        "tokenizer_class": "GPT2TokenizerFast",
                        "bos_token": "<s>",
                        "eos_token": "</s>",
                        "unk_token": "",
                        "chat_template": _TEMPLATE,
                    },
                },
            )
            self.assert_backend_constructs(root)


class OversizeConfigDocumentTests(_Mixin):
    """BH29-12: config.json cap parity on the serving/vLLM arm.

    Kills the mutant that removes ``config.json`` from
    ``_refuse_oversize_declaration_documents`` (the serving
    loader then loads over the oversize document and the vLLM
    backend refuses only later, with a different code, while
    the primary loader refuses it as unreadable).
    """

    def _files(self, name: str) -> dict[str, Any]:
        docs = {
            "config.json": _padded_json(_LLAMA_CONFIG),
            "generation_config.json": _padded_json({"eos_token_id": 1}),
        }
        return _serving_files(**{name: docs[name]})

    def test_oversize_config_refused_everywhere(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", self._files("config.json"))
            with mock.patch.object(doctor, "_DECLARATION_DOC_CAP", _DOC_SIZE - 1):
                self.assert_code("tokenizer_config_unreadable", _load_hf_tokenizer, root)
                self.assert_code("tokenizer_config_unreadable", _backend, root)
                self.assert_code("tokenizer_config_unreadable", _build_primary_tokenizer, root)

    def test_exactly_cap_config_admitted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", self._files("config.json"))
            with mock.patch.object(doctor, "_DECLARATION_DOC_CAP", _DOC_SIZE):
                tokenizer = _load_hf_tokenizer(root)
                self.assertEqual(
                    tokenizer.encode("hello world", add_special_tokens=False),
                    [262, 267],
                )
                self.assertEqual(_backend(root)._declared_eos_ids, (1, 2))
                _build_primary_tokenizer(root)

    def test_symlinked_config_refused_on_serving(self) -> None:
        # Member discipline is part of the same parity: the
        # primary loader never reads config.json through a
        # symlink, so the serving loader must not either. The
        # vLLM manifest already refused this form in its own
        # taxonomy.
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", _serving_files())
            target = Path(tmp) / "target.json"
            target.write_text(json.dumps(_LLAMA_CONFIG), encoding="utf-8")
            (root / "config.json").unlink()
            (root / "config.json").symlink_to(target)
            self.assert_code("tokenizer_config_unreadable", _load_hf_tokenizer, root)
            self.assert_code("tokenizer_config_unreadable", _build_primary_tokenizer, root)
            self.assert_code("stack_checkpoint_unavailable", _backend, root)

    def test_oversize_generation_config_parity_control(self) -> None:
        # Bound, not a gap: generation_config.json is not a
        # tokenizer declaration surface -- both tokenizer arms
        # admit its oversize form (execute-verified parity at
        # the real cap, wave 29 lane C, where the vLLM
        # backend's own capped read refuses it as
        # stack_checkpoint_unavailable).
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", self._files("generation_config.json"))
            with mock.patch.object(doctor, "_DECLARATION_DOC_CAP", _DOC_SIZE - 1):
                tokenizer = _load_hf_tokenizer(root)
                self.assertEqual(
                    tokenizer.encode("hello world", add_special_tokens=False),
                    [262, 267],
                )
                _build_primary_tokenizer(root)


if __name__ == "__main__":
    unittest.main()
