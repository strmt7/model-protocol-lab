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
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

from model_protocol_lab import backends, doctor, render_worker
from model_protocol_lab.core import StackUnavailableError
from model_protocol_lab.doctor import _build_primary_tokenizer
from model_protocol_lab.render_worker import (
    DeclaredSpecials,
    declared_specials_from_docs,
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


class Cycle337DirectBranchTests(_Mixin):
    """Direct in-process branch pins for the cycle-336 surfaces.

    The subprocess/loader arms exercise these helpers only
    indirectly, so their literal contracts are pinned here:
    hub-env pinning (strip + force + frozen-constants refusal),
    declaration merging, the GPT2-defaults refusal precedence,
    doctor's tolerant/oversize guards, and the backend
    BaseException boundary.
    """

    _OPT_OUTS = {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "DO_NOT_TRACK": "1",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "LITELLM_OFFLINE_MODE": "true",
        "LITELLM_TELEMETRY": "False",
    }

    def test_pin_hub_offline_env_strips_and_forces(self) -> None:
        ambient = {
            "HF_TOKEN": "sentinel",
            "hf_endpoint": "https://example.invalid",
            "HUGGINGFACE_CO_STAGING": "1",
            "SENTENCE_TRANSFORMERS_HOME": "/sentinel",
            "OPENAI_API_KEY": "sentinel",
            "anthropic_api_key": "sentinel",
            "TRANSFORMERS_CACHE": "/sentinel",
            "DO_NOT_TRACK": "0",
            "MPL_KEEP_ME": "kept",
        }
        good = types.SimpleNamespace(
            HF_HUB_OFFLINE=True,
            HF_HUB_DISABLE_TELEMETRY=True,
            HF_HUB_DISABLE_IMPLICIT_TOKEN=True,
            ENDPOINT="https://huggingface.co",
        )
        with (
            mock.patch.dict(os.environ, ambient),
            mock.patch.dict(sys.modules, {"huggingface_hub.constants": good}),
        ):
            self.assertIsNone(render_worker._pin_hub_offline_env())
            for name in ambient:
                if name not in ("MPL_KEEP_ME", "DO_NOT_TRACK"):
                    self.assertNotIn(name, os.environ, name)
            self.assertEqual(os.environ["MPL_KEEP_ME"], "kept")
            for name, value in self._OPT_OUTS.items():
                self.assertEqual(os.environ[name], value, name)

    def test_pin_hub_offline_env_refuses_unproven_frozen_constants(self) -> None:
        variants = (
            types.SimpleNamespace(
                HF_HUB_OFFLINE=False,
                HF_HUB_DISABLE_TELEMETRY=True,
                HF_HUB_DISABLE_IMPLICIT_TOKEN=True,
                ENDPOINT="https://huggingface.co",
            ),
            types.SimpleNamespace(
                HF_HUB_OFFLINE=True,
                HF_HUB_DISABLE_TELEMETRY=True,
                HF_HUB_DISABLE_IMPLICIT_TOKEN=True,
                ENDPOINT="https://example.invalid",
            ),
            types.SimpleNamespace(HF_HUB_OFFLINE=True),
        )
        for constants in variants:
            with (
                self.subTest(constants=vars(constants)),
                mock.patch.dict(os.environ, {"HF_TOKEN": "sentinel"}),
                mock.patch.dict(sys.modules, {"huggingface_hub.constants": constants}),
            ):
                self.assert_code("stack_config_unpinned", render_worker._pin_hub_offline_env)
                # The env pin itself still landed before the refusal.
                self.assertNotIn("HF_TOKEN", os.environ)
                self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")

    def test_declared_specials_merges_config_map_and_added(self) -> None:
        declared = declared_specials_from_docs(
            {"bos_token": "<s>", "custom_token": "<c>", "add_bos_token": True},
            {
                "eos_token": {"content": "</s>", "special": True},
                "map_token": "<m>",
                "extra_special_tokens": ["<x>"],
            },
            {"<s>": 5, "<y>": 3},
        )
        self.assertEqual(declared.roles["bos_token"], "<s>")
        self.assertEqual(declared.roles["eos_token"], "</s>")
        self.assertIsNone(declared.roles["unk_token"])
        self.assertEqual(declared.model_specific, {"map_token": "<m>", "custom_token": "<c>"})
        self.assertEqual(declared.extra, ["<x>"])
        self.assertIn("eos_token", declared.named_specs)
        self.assertEqual(
            [
                (spec.content, spec.special, spec.normalized, spec.declared_id)
                for spec in declared.added_tokens
            ],
            [("<y>", False, True, 3), ("<s>", True, False, 5)],
        )

    def test_declared_specials_map_plain_role_clears_config_spec(self) -> None:
        declared = declared_specials_from_docs(
            {"eos_token": {"__type": "AddedToken", "content": "</s>"}},
            {"eos_token": "</s2>"},
        )
        self.assertEqual(declared.roles["eos_token"], "</s2>")
        self.assertEqual(declared.named_specs, {})
        nulled = declared_specials_from_docs({"bos_token": "<s>"}, {"bos_token": None})
        self.assertIsNone(nulled.roles["bos_token"])

    def test_declared_specials_extra_and_msst_branches(self) -> None:
        merged = declared_specials_from_docs(
            {"extra_special_tokens": ["<a>"]},
            {"extra_special_tokens": ["<b>"]},
        )
        self.assertEqual(merged.extra, ["<a>", "<b>"])
        cleared = declared_specials_from_docs(
            {"extra_special_tokens": ["<a>"]}, {"extra_special_tokens": None}
        )
        self.assertEqual(cleared.extra, [])
        msst = declared_specials_from_docs(
            {"model_specific_special_tokens": {"ms_token": "<ms>"}}, None
        )
        self.assertEqual(msst.model_specific, {"ms_token": "<ms>"})
        empty = declared_specials_from_docs({}, None)
        self.assertEqual(empty.model_specific, {})
        self.assertEqual(empty.extra, [])
        self.assert_code(
            "special_tokens_unplumbable",
            declared_specials_from_docs,
            {"model_specific_special_tokens": ["<ms>"]},
            None,
        )
        self.assert_code(
            "special_tokens_unplumbable",
            declared_specials_from_docs,
            {"unk_token": "", "eos_token": ""},
            None,
        )
        self.assert_code(
            "special_tokens_unplumbable",
            declared_specials_from_docs,
            {"unk_token": "", "bos_token": ""},
            None,
        )
        lone = declared_specials_from_docs({"unk_token": "", "bos_token": "<s>"}, None)
        self.assertEqual(lone.roles["unk_token"], "")

    def test_refuse_gpt2_defaults_precedence(self) -> None:
        partial = _declared({"bos_token": "<s>"})
        # All declared (empty strings included): never refuses.
        self.assertIsNone(
            refuse_undeclared_gpt2_default_roles(
                {"tokenizer_class": "GPT2TokenizerFast"},
                _declared({"bos_token": "", "eos_token": "</s>", "unk_token": "<u>"}),
                {"model_type": "gpt2"},
            )
        )
        # Declared GPT2 class via config.json fallback, and via
        # model_type derivation with no class anywhere.
        self.assert_code(
            "special_tokens_unplumbable",
            refuse_undeclared_gpt2_default_roles,
            {},
            partial,
            {"tokenizer_class": "GPT2Tokenizer", "model_type": "llama"},
        )
        self.assert_code(
            "special_tokens_unplumbable",
            refuse_undeclared_gpt2_default_roles,
            None,
            partial,
            {"model_type": "gpt2"},
        )
        # Non-string declared class and auto_map fail closed.
        self.assert_code(
            "special_tokens_unplumbable",
            refuse_undeclared_gpt2_default_roles,
            {"tokenizer_class": 7},
            partial,
            {"model_type": "llama"},
        )
        self.assert_code(
            "special_tokens_unplumbable",
            refuse_undeclared_gpt2_default_roles,
            {"auto_map": {"AutoTokenizer": ["mod.Cls", None]}},
            partial,
            {"model_type": "llama"},
        )
        # Empty-string class blocks derivation; non-GPT2 model
        # type with no class derives nothing.
        self.assertIsNone(
            refuse_undeclared_gpt2_default_roles(
                {"tokenizer_class": ""}, partial, {"model_type": "gpt2"}
            )
        )
        self.assertIsNone(
            refuse_undeclared_gpt2_default_roles(None, partial, {"model_type": "llama"})
        )
        self.assertIsNone(
            refuse_undeclared_gpt2_default_roles(
                {"tokenizer_class": "LlamaTokenizerFast"},
                partial,
                {"model_type": "llama"},
            )
        )

    def test_refuse_gpt2_incorrect_hub_override_and_unprovable(self) -> None:
        partial = _declared({"bos_token": "<s>"})
        model_config = {"model_type": "gpt2", "model_name": "llava"}
        # A model_name in transformers' incorrect-hub-class set
        # overrides the declared non-GPT2 class with GPT2.
        with mock.patch.dict(os.environ, {}):
            self.assert_code(
                "special_tokens_unplumbable",
                refuse_undeclared_gpt2_default_roles,
                {"tokenizer_class": "LlamaTokenizerFast"},
                partial,
                model_config,
            )
        # Without the registry the same shape is unprovable and
        # fails closed with the same code, never admitted.
        with (
            mock.patch.dict(os.environ, {}),
            mock.patch.dict(
                sys.modules,
                {"transformers.models.auto.tokenization_auto": None},
            ),
        ):
            self.assert_code(
                "special_tokens_unplumbable",
                refuse_undeclared_gpt2_default_roles,
                {"tokenizer_class": "LlamaTokenizerFast"},
                partial,
                model_config,
            )
        # An unknown model_name does not override the declaration.
        with mock.patch.dict(os.environ, {}):
            self.assertIsNone(
                refuse_undeclared_gpt2_default_roles(
                    {"tokenizer_class": "LlamaTokenizerFast"},
                    partial,
                    {"model_type": "gpt2", "model_name": "not-a-real-model-xyz"},
                )
            )

    def test_doctor_tolerant_declaration_doc(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tokenizer_config.json").write_text(
                '{"bos_token": "<a>", "bos_token": "<b>"}', encoding="utf-8"
            )
            self.assertEqual(
                doctor._tolerant_declaration_doc(root, "tokenizer_config.json"),
                {"bos_token": "<b>"},
            )
            self.assertIsNone(doctor._tolerant_declaration_doc(root, "absent.json"))
            (root / "list.json").write_text("[1, 2]", encoding="utf-8")
            self.assertIsNone(doctor._tolerant_declaration_doc(root, "list.json"))
            (root / "broken.json").write_text("{nope", encoding="utf-8")
            self.assertIsNone(doctor._tolerant_declaration_doc(root, "broken.json"))
            # A failed fdopen still closes the raw fd and reads as
            # no declaration, never leaking or raising.
            with mock.patch("os.fdopen", side_effect=OSError("boom")):
                self.assertIsNone(doctor._tolerant_declaration_doc(root, "tokenizer_config.json"))

    def test_doctor_oversize_guard_lstat_failure_and_empty_unk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", _serving_files())
            real_lstat = Path.lstat
            calls = {"count": 0}

            def flaky_lstat(path: Path, *args: Any, **kwargs: Any) -> Any:
                calls["count"] += 1
                if calls["count"] == 1:
                    raise OSError("vanished")
                return real_lstat(path, *args, **kwargs)

            # A vanished-mid-check declaration document routes to
            # the primary reader, which reads the valid document
            # fine: the guard passes rather than crashing.
            with mock.patch.object(Path, "lstat", flaky_lstat):
                self.assertIsNone(doctor._refuse_oversize_declaration_documents(root))
            self.assertGreaterEqual(calls["count"], 1)
            self.assertIsNone(doctor._refuse_empty_unk_role_combination(root))
            empty_root = _write(
                Path(tmp) / "empty",
                {
                    "tokenizer_config.json": {
                        "unk_token": "",
                        "eos_token": "",
                        "chat_template": _TEMPLATE,
                    }
                },
            )
            self.assert_code(
                "special_tokens_unplumbable",
                doctor._refuse_empty_unk_role_combination,
                empty_root,
            )

    def test_backend_base_exception_boundary(self) -> None:
        class _Panic(BaseException):
            pass

        with (
            mock.patch.object(backends, "_directory", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            backends.LocalHFBackend("ckpt")
        with mock.patch.object(backends, "_directory", side_effect=SystemExit(3)):
            with self.assertRaises(SystemExit) as caught:
                backends.LocalHFBackend("ckpt")
            self.assertEqual(caught.exception.code, 3)
        with mock.patch.object(backends, "_directory", side_effect=_Panic("rust")):
            with self.assertRaises(RuntimeError) as caught:
                backends.LocalHFBackend("ckpt")
            self.assertEqual(str(caught.exception), "local_backend_initialization_failed")


if __name__ == "__main__":
    unittest.main()
