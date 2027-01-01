"""Wave-28 specials repairs (BH28-1 + BH28-4).

Spec: lane C of bug-hunt wave 28 (``agents_out/bughunt28/
laneC_specials.md`` sections C-2 and C-1), execute-verified.
BH28-1: serving's GPT2 class registers ``<|endoftext|>`` as the
bos/eos/unk default when any of those roles is undeclared (all 14
GPT2-derived model_types in the 316-type census diverged), while
the lab's bare load admitted the checkpoint with the roles unset
and encoded the literal byte-wise. GPT2 conditional admission now
refuses when any of bos/eos/unk is undeclared -- the BH25-17
padding shape -- instead of plumbing a default the checkpoint
never declared. BH28-4: BH27-11 gave the serving/vLLM arm cap
parity for ``tokenizer.json`` only; oversize declaration documents
(``tokenizer_config.json`` / ``special_tokens_map.json`` /
``added_tokens.json`` over the 128 MiB document cap) and oversize
chat templates (root/additional ``.jinja``, config/map
``chat_template`` over 1,000,000 chars, more than 64 additional
templates) still loaded on ``_load_hf_tokenizer`` and constructed
``VllmOfflineBackend`` while the primary loader refused them.
The serving/vLLM arm now refuses with the primary codes.
Oversize is exercised by patching the cap constants down, never
by writing 128 MiB fixtures; exactly-at-cap controls admit.
Every refused shape below loaded, constructed, or was admitted
pre-fix; every control passed pre-fix and must keep passing.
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

from model_protocol_lab import doctor
from model_protocol_lab.core import StackUnavailableError
from model_protocol_lab.doctor import _build_primary_tokenizer
from model_protocol_lab.servingbackends import VllmOfflineBackend, _load_hf_tokenizer
from tests.test_cycle314_wave23_specials import CBPE

_TEMPLATE = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
ROLES: dict[str, Any] = {"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>"}
BASE: dict[str, Any] = {**ROLES, "chat_template": _TEMPLATE}
_MODEL_CONFIG: dict[str, Any] = {
    "model_type": "llama",
    "max_position_embeddings": 2048,
    "eos_token_id": 2,
}
# Declaration fixtures are padded to this size with JSON trailing
# whitespace, so patching the document cap to _DOC_SIZE - 1 is the
# CAP+1 shape and patching it to _DOC_SIZE is exactly CAP.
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


def _serving_files(**extra: Any) -> dict[str, Any]:
    """A checkpoint every arm admits: declared roles and template."""
    return {
        "tokenizer_config.json": {**BASE, "tokenizer_class": "PreTrainedTokenizerFast"},
        "config.json": dict(_MODEL_CONFIG),
        "generation_config.json": {"eos_token_id": 1},
        **extra,
    }


def _padded_json(doc: Any, size: int = _DOC_SIZE) -> str:
    text = doc if isinstance(doc, str) else json.dumps(doc)
    assert len(text) <= size
    return text + " " * (size - len(text))


def _template_of_length(length: int) -> str:
    assert length >= len(_TEMPLATE) + 4
    return _TEMPLATE + "{#" + "x" * (length - len(_TEMPLATE) - 4) + "#}"


def _backend(root: Path) -> VllmOfflineBackend:
    return VllmOfflineBackend(root, tokenizer=object(), kv_cache_memory_bytes=1 << 20)


class _Mixin(unittest.TestCase):
    def setUp(self) -> None:
        if importlib.util.find_spec("transformers") is None:
            self.skipTest("transformers not installed")

    def assert_code(self, code: str, fn: Any, *args: Any) -> None:
        with self.assertRaises(StackUnavailableError) as caught:
            fn(*args)
        self.assertEqual(str(caught.exception), code)

    def _assert_template_cap(
        self, files: dict[str, Any], code: str = "chat_template_too_large"
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", files)
            with mock.patch.object(doctor, "_CHAT_TEMPLATE_MAX_CHARS", 99):
                self.assert_code(code, _load_hf_tokenizer, root)
                self.assert_code(code, _backend, root)
                self.assert_code(code, _build_primary_tokenizer, root)
            with mock.patch.object(doctor, "_CHAT_TEMPLATE_MAX_CHARS", 100):
                tokenizer = _load_hf_tokenizer(root)
                self.assertEqual(
                    tokenizer.encode("hello world", add_special_tokens=False),
                    [262, 267],
                )
                self.assertEqual(_backend(root)._declared_eos_ids, (1, 2))
                _build_primary_tokenizer(root)


class Gpt2DefaultSpecialsTests(_Mixin):
    """BH28-1: GPT2 admission requires declared bos/eos/unk.

    Kills the mutant that drops the undeclared-role refusal from
    GPT2 conditional admission (the lab then admits a checkpoint
    whose serving load registers ``<|endoftext|>`` defaults the
    lab never plumbs, and the literal encodes differently).
    """

    def test_declared_gpt2_no_roles_refused(self) -> None:
        for cls in ("GPT2Tokenizer", "GPT2TokenizerFast"):
            with self.subTest(cls=cls), tempfile.TemporaryDirectory() as tmp:
                root = _write(
                    Path(tmp) / "ckpt",
                    {"tokenizer_config.json": {"tokenizer_class": cls}},
                )
                self.assert_code("special_tokens_unplumbable", _build_primary_tokenizer, root)

    def test_declared_gpt2_partial_roles_refused(self) -> None:
        # Each single missing role defaults serving-side, so each
        # partial declaration diverges on that role alone.
        for missing in ROLES:
            declared = {k: v for k, v in ROLES.items() if k != missing}
            with self.subTest(missing=missing), tempfile.TemporaryDirectory() as tmp:
                root = _write(
                    Path(tmp) / "ckpt",
                    {
                        "tokenizer_config.json": {
                            **declared,
                            "tokenizer_class": "GPT2TokenizerFast",
                        }
                    },
                )
                self.assert_code("special_tokens_unplumbable", _build_primary_tokenizer, root)

    def test_derived_gpt2_no_roles_refused(self) -> None:
        # The noclass census shapes: no tokenizer_config at all,
        # the GPT2 class derived from config.json's model_type.
        for model_type in ("gpt2", "opt", "phi", "codegen", "gptj", "starcoder2"):
            with self.subTest(model_type=model_type), tempfile.TemporaryDirectory() as tmp:
                root = _write(
                    Path(tmp) / "ckpt",
                    {"config.json": {"model_type": model_type, "eos_token_id": 2}},
                )
                self.assert_code("special_tokens_unplumbable", _build_primary_tokenizer, root)

    def test_gpt2_empty_config_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(
                Path(tmp) / "ckpt",
                {
                    "tokenizer_config.json": {},
                    "config.json": {"model_type": "gpt2", "eos_token_id": 2},
                },
            )
            self.assert_code("special_tokens_unplumbable", _build_primary_tokenizer, root)

    def test_gpt2_map_null_role_refused(self) -> None:
        # A map null overrides the config declaration, so the role
        # is undeclared in the resolved reading serving defaults.
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(
                Path(tmp) / "ckpt",
                {
                    "tokenizer_config.json": {**BASE, "tokenizer_class": "GPT2TokenizerFast"},
                    "special_tokens_map.json": {"unk_token": None},
                },
            )
            self.assert_code("special_tokens_unplumbable", _build_primary_tokenizer, root)

    def test_gpt2_all_declared_matches_serving(self) -> None:
        # The MATCH control: every role declared, primary and
        # serving agree on roles, length, specials, and encode --
        # including the <|endoftext|> literal both encode byte-wise.
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(
                Path(tmp) / "ckpt",
                {
                    "tokenizer_config.json": {**BASE, "tokenizer_class": "GPT2TokenizerFast"},
                    "config.json": {"model_type": "gpt2", "eos_token_id": 2},
                },
            )
            primary = _build_primary_tokenizer(root)
            serving = _load_hf_tokenizer(root)
            for tokenizer in (primary, serving):
                self.assertEqual(
                    (tokenizer.bos_token, tokenizer.eos_token, tokenizer.unk_token),
                    ("<s>", "</s>", "<unk>"),
                )
            self.assertEqual(len(primary), len(serving))
            self.assertEqual(primary.all_special_tokens, serving.all_special_tokens)
            for text in ("hello world", "<|endoftext|> hello", "<s> hello </s>"):
                self.assertEqual(
                    primary.encode(text, add_special_tokens=False),
                    serving.encode(text, add_special_tokens=False),
                )

    def test_gpt2_roles_declared_in_map_control_passes(self) -> None:
        # Roles resolved from special_tokens_map.json are declared
        # roles; admission must not demand them in the config.
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(
                Path(tmp) / "ckpt",
                {
                    "tokenizer_config.json": {"tokenizer_class": "GPT2TokenizerFast"},
                    "special_tokens_map.json": dict(ROLES),
                },
            )
            tokenizer = _build_primary_tokenizer(root)
            self.assertEqual(tokenizer.eos_token, "</s>")

    def test_pretrained_no_roles_control_passes(self) -> None:
        # Allowlisted classes register no defaults; refusing their
        # undeclared roles would break supported checkpoints.
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(
                Path(tmp) / "ckpt",
                {"tokenizer_config.json": {"tokenizer_class": "PreTrainedTokenizerFast"}},
            )
            tokenizer = _build_primary_tokenizer(root)
            self.assertIsNone(tokenizer.bos_token)
            self.assertIsNone(tokenizer.eos_token)
            self.assertIsNone(tokenizer.unk_token)


class OversizeDeclarationDocumentTests(_Mixin):
    """BH28-4: declaration-document cap parity on serving/vLLM.

    Kills the mutant that drops the oversize-declaration guard
    call from ``_load_hf_tokenizer`` and the mutant that drops it
    from ``VllmOfflineBackend.__init__`` (each arm then loads or
    constructs over a document the primary loader refuses), and
    the mutant that removes a document name from the guard.
    """

    def _oversize_files(self, name: str) -> dict[str, Any]:
        docs: dict[str, Any] = {
            "tokenizer_config.json": _padded_json({**BASE, "padding_side": "left"}),
            "special_tokens_map.json": _padded_json({"eos_token": "</s>", "pad_token": "<unk>"}),
            "added_tokens.json": _padded_json({"<extra>": 268}),
        }
        files = _serving_files()
        files[name] = docs[name]
        return files

    def test_oversize_declaration_docs_refused_everywhere(self) -> None:
        for name in (
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
        ):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                root = _write(Path(tmp) / "ckpt", self._oversize_files(name))
                with mock.patch.object(doctor, "_DECLARATION_DOC_CAP", _DOC_SIZE - 1, create=True):
                    self.assert_code("tokenizer_config_unreadable", _load_hf_tokenizer, root)
                    self.assert_code("tokenizer_config_unreadable", _backend, root)
                    self.assert_code("tokenizer_config_unreadable", _build_primary_tokenizer, root)

    def test_exactly_cap_declaration_docs_admitted(self) -> None:
        for name in (
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
        ):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                root = _write(Path(tmp) / "ckpt", self._oversize_files(name))
                with mock.patch.object(doctor, "_DECLARATION_DOC_CAP", _DOC_SIZE, create=True):
                    tokenizer = _load_hf_tokenizer(root)
                    self.assertEqual(
                        tokenizer.encode("hello world", add_special_tokens=False),
                        [262, 267],
                    )
                    self.assertEqual(_backend(root)._declared_eos_ids, (1, 2))
                    _build_primary_tokenizer(root)

    def test_oversize_duplicate_key_config_refused(self) -> None:
        # Serving reads duplicate keys last-wins, so the cap --
        # not the strict reader -- is what refuses this shape.
        raw = (
            '{"tokenizer_class": "PreTrainedTokenizerFast", "bos_token": "<s>",'
            ' "eos_token": "<unk>", "eos_token": "</s>", "unk_token": "<unk>",'
            ' "padding_side": "left", "chat_template": ' + json.dumps(_TEMPLATE) + "}"
        )
        with tempfile.TemporaryDirectory() as tmp:
            files = _serving_files()
            files["tokenizer_config.json"] = _padded_json(raw)
            root = _write(Path(tmp) / "ckpt", files)
            with mock.patch.object(doctor, "_DECLARATION_DOC_CAP", _DOC_SIZE - 1, create=True):
                self.assert_code("tokenizer_config_unreadable", _load_hf_tokenizer, root)
                self.assert_code("tokenizer_config_unreadable", _backend, root)
            # At exactly the cap the duplicate-key document is the
            # serving-mirror reading and still loads.
            with mock.patch.object(doctor, "_DECLARATION_DOC_CAP", _DOC_SIZE, create=True):
                self.assertEqual(_load_hf_tokenizer(root).eos_token, "</s>")

    def test_decoder_skips_oversize_map_and_added_control(self) -> None:
        # A config carrying added_tokens_decoder makes serving
        # (and the primary loader) skip the map and added_tokens
        # entirely; their oversize forms stay admitted, exactly
        # as the primary loader admits them.
        with tempfile.TemporaryDirectory() as tmp:
            files = _serving_files()
            files["tokenizer_config.json"] = {
                **BASE,
                "tokenizer_class": "PreTrainedTokenizerFast",
                "added_tokens_decoder": {
                    "0": {"content": "<unk>", "special": True},
                    "1": {"content": "<s>", "special": True},
                    "2": {"content": "</s>", "special": True},
                },
            }
            files["special_tokens_map.json"] = _padded_json({"eos_token": "</s>"})
            files["added_tokens.json"] = _padded_json({"<extra>": 268})
            root = _write(Path(tmp) / "ckpt", files)
            with mock.patch.object(doctor, "_DECLARATION_DOC_CAP", _DOC_SIZE - 1, create=True):
                self.assertEqual(_load_hf_tokenizer(root).eos_token, "</s>")
                self.assertEqual(_backend(root)._declared_eos_ids, (1, 2))
                _build_primary_tokenizer(root)

    def test_symlinked_declaration_doc_refused_on_serving(self) -> None:
        # Member discipline is part of the same parity: the
        # primary loader never reads a declaration document
        # through a symlink, so the serving loader must not
        # either. The backend manifest already refused this form
        # in its own taxonomy.
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", _serving_files())
            target = Path(tmp) / "target.json"
            target.write_text(json.dumps(BASE), encoding="utf-8")
            (root / "tokenizer_config.json").unlink()
            (root / "tokenizer_config.json").symlink_to(target)
            self.assert_code("tokenizer_config_unreadable", _load_hf_tokenizer, root)
            self.assert_code("stack_checkpoint_unavailable", _backend, root)

    def test_absent_declaration_docs_control_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(
                Path(tmp) / "ckpt",
                {
                    "config.json": dict(_MODEL_CONFIG),
                    "generation_config.json": {"eos_token_id": 1},
                },
            )
            tokenizer = _load_hf_tokenizer(root)
            self.assertEqual(tokenizer.encode("hello world", add_special_tokens=False), [262, 267])
            self.assertEqual(_backend(root)._declared_eos_ids, (1, 2))


class OversizeChatTemplateTests(_Mixin):
    """BH28-4: chat-template cap parity on serving/vLLM.

    Kills the mutant that drops the template-cap check from the
    oversize guard (every form below then loads and constructs
    while the primary loader refuses it).
    """

    def test_root_template_file_cap(self) -> None:
        files = _serving_files()
        files["tokenizer_config.json"] = {
            **ROLES,
            "tokenizer_class": "PreTrainedTokenizerFast",
        }
        files["chat_template.jinja"] = _template_of_length(100)
        self._assert_template_cap(files)

    def test_config_template_string_cap(self) -> None:
        files = _serving_files()
        files["tokenizer_config.json"] = {
            **BASE,
            "tokenizer_class": "PreTrainedTokenizerFast",
            "chat_template": _template_of_length(100),
        }
        self._assert_template_cap(files)

    def test_map_template_string_cap(self) -> None:
        files = _serving_files()
        files["special_tokens_map.json"] = {"chat_template": _template_of_length(100)}
        self._assert_template_cap(files)

    def test_additional_template_file_cap(self) -> None:
        files = _serving_files()
        files["additional_chat_templates/default.jinja"] = _template_of_length(100)
        self._assert_template_cap(files)

    def test_additional_template_count_cap(self) -> None:
        for count, admitted in ((64, True), (65, False)):
            with self.subTest(count=count), tempfile.TemporaryDirectory() as tmp:
                files = _serving_files()
                files["additional_chat_templates/default.jinja"] = _TEMPLATE
                for index in range(count - 1):
                    files[f"additional_chat_templates/t{index}.jinja"] = _TEMPLATE
                root = _write(Path(tmp) / "ckpt", files)
                if admitted:
                    _load_hf_tokenizer(root)
                    self.assertEqual(_backend(root)._declared_eos_ids, (1, 2))
                    _build_primary_tokenizer(root)
                else:
                    self.assert_code("chat_template_unreadable", _load_hf_tokenizer, root)
                    self.assert_code("chat_template_unreadable", _backend, root)
                    self.assert_code("chat_template_unreadable", _build_primary_tokenizer, root)

    def test_non_default_named_template_over_cap_control(self) -> None:
        # Only the default template is resolved (and capped) on
        # the primary arm; an oversize named sibling stays
        # admitted everywhere.
        with tempfile.TemporaryDirectory() as tmp:
            files = _serving_files()
            files["tokenizer_config.json"] = {
                **BASE,
                "tokenizer_class": "PreTrainedTokenizerFast",
                "chat_template": {
                    "default": _template_of_length(100),
                    "tool": _template_of_length(200),
                },
            }
            root = _write(Path(tmp) / "ckpt", files)
            with mock.patch.object(doctor, "_CHAT_TEMPLATE_MAX_CHARS", 100):
                _load_hf_tokenizer(root)
                self.assertEqual(_backend(root)._declared_eos_ids, (1, 2))
                _build_primary_tokenizer(root)

    def test_template_file_wins_over_oversize_config_control(self) -> None:
        # Template files win over the config value, so an oversize
        # config template behind a within-cap root file is never
        # the resolved template on any arm.
        with tempfile.TemporaryDirectory() as tmp:
            files = _serving_files()
            files["tokenizer_config.json"] = {
                **BASE,
                "tokenizer_class": "PreTrainedTokenizerFast",
                "chat_template": _template_of_length(200),
            }
            files["chat_template.jinja"] = _template_of_length(100)
            root = _write(Path(tmp) / "ckpt", files)
            with mock.patch.object(doctor, "_CHAT_TEMPLATE_MAX_CHARS", 100):
                _load_hf_tokenizer(root)
                self.assertEqual(_backend(root)._declared_eos_ids, (1, 2))
                _build_primary_tokenizer(root)


class OversizeGuardBranchTests(_Mixin):
    """BH28-4 guard branches: tolerant reads and map template forms.

    The guard's tolerant declaration read must never raise (it
    feeds only the decoder-declared decision), and a map
    ``chat_template`` in legacy list form carries the same cap as
    the string form while a non-string/non-list value is not the
    guard's refusal.
    """

    def test_tolerant_doc_oversize_and_malformed_return_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(
                Path(tmp) / "ckpt",
                {"tokenizer_config.json": "{not json"},
            )
            self.assertIsNone(doctor._tolerant_declaration_doc(root, "tokenizer_config.json"))
            (root / "special_tokens_map.json").write_text(
                json.dumps({"bos_token": "<s>"}) + " " * 600, encoding="utf-8"
            )
            with mock.patch.object(doctor, "_DECLARATION_DOC_CAP", 512):
                self.assertIsNone(doctor._tolerant_declaration_doc(root, "special_tokens_map.json"))
            self.assertIsNone(doctor._tolerant_declaration_doc(root, "absent.json"))

    def test_map_list_template_cap_and_nonstring_control(self) -> None:
        files = _serving_files()
        files["special_tokens_map.json"] = {
            "chat_template": [{"name": "default", "template": _template_of_length(100)}]
        }
        self._assert_template_cap(files)
        with tempfile.TemporaryDirectory() as tmp:
            files = _serving_files()
            files["special_tokens_map.json"] = {"chat_template": 7}
            root = _write(Path(tmp) / "ckpt", files)
            # A non-string/non-list map value is not a cap shape:
            # the guard passes it to the load's own reading.
            doctor._refuse_oversize_declaration_documents(root)

    def test_root_template_directory_refused_unreadable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", _serving_files())
            (root / "chat_template.jinja").mkdir()
            self.assert_code(
                "chat_template_unreadable",
                doctor._refuse_oversize_declaration_documents,
                root,
            )


if __name__ == "__main__":
    unittest.main()
