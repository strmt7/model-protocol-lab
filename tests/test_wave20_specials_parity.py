"""Wave-20 specials parity repairs (BH20-5/6/12/13/34).

Spec: serving parity. The lab bare load plus declared-specials
plumbing must resolve the same roles, model-specific specials, extra
specials, added-token flags, vocab ids, chat template, render text,
encode ids, and decode-skip text as
``AutoTokenizer.from_pretrained(local_files_only=True,
trust_remote_code=False)`` on transformers 5.27.1, or fail closed
with a fixed code where serving refuses (or where the lab is
adjudicated stricter, enumerated in ``render_worker``/``doctor``
docstrings). Every parity shape below diverged pre-fix
(regression-first, execute-verified against the serving oracle).
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from model_protocol_lab.core import StackUnavailableError
from model_protocol_lab.doctor import (
    _build_primary_tokenizer,
    _resolve_chat_template,
    template_firewall,
)

TOK = {
    "version": "1.0",
    "truncation": None,
    "padding": None,
    "added_tokens": [
        {
            "id": 0,
            "content": "<unk>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        },
        {
            "id": 1,
            "content": "<s>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        },
        {
            "id": 2,
            "content": "</s>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        },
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
TOK_ADDED = copy.deepcopy(TOK)
TOK_ADDED["added_tokens"].append(
    {
        "id": 5,
        "content": "<tokadded>",
        "single_word": True,
        "lstrip": True,
        "rstrip": True,
        "normalized": True,
        "special": False,
    }
)
TOK_ADDED["model"]["vocab"]["<tokadded>"] = 5
TMPL = (
    "{{ bos_token }}|{{ eos_token }}|{{ pad_token }}|{{ custom_token }}|"
    "{% for m in messages %}{{ m['content'] }}{% endfor %}"
)
BASE: dict[str, Any] = {
    "tokenizer_class": "PreTrainedTokenizerFast",
    "bos_token": "<s>",
    "eos_token": "</s>",
    "unk_token": "<unk>",
    "chat_template": TMPL,
}
ENCODE_TEXT = "hello <pad> <custom> <x> <e1> world hello<pad>world hello <x>world"


def _write(
    root: Path,
    files: dict[str, Any],
    tok: dict[str, Any] | None = None,
) -> Path:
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


def _snapshot(tokenizer: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "bos": tokenizer.bos_token,
        "eos": tokenizer.eos_token,
        "pad": tokenizer.pad_token,
        "unk": tokenizer.unk_token,
        "custom_token": getattr(tokenizer, "custom_token", None),
        "image_token": getattr(tokenizer, "image_token", None),
        "image": getattr(tokenizer, "image", None),
        # Serving stores a named-template set as a dict; the lab
        # resolves its default. Compare the default, not the
        # representation.
        "chat_template": tokenizer.chat_template.get("default")
        if isinstance(tokenizer.chat_template, dict)
        else tokenizer.chat_template,
        "all_special": sorted(tokenizer.all_special_tokens),
        "vocab": tokenizer.get_vocab(),
        "len": len(tokenizer),
        "added_decoder": {
            idx: (
                entry.content,
                entry.special,
                entry.normalized,
                entry.single_word,
                entry.lstrip,
                entry.rstrip,
            )
            for idx, entry in sorted(tokenizer.added_tokens_decoder.items())
        },
        "enc": tokenizer.encode(ENCODE_TEXT, add_special_tokens=False),
        "decode_skip": tokenizer.decode([3, 5, 4], skip_special_tokens=True),
    }
    try:
        out["render"] = tokenizer.apply_chat_template(
            [{"role": "user", "content": "hello"}],
            tokenize=False,
            add_generation_prompt=True,
        )
    except (TypeError, ValueError) as exc:  # parity compares failure class
        out["render"] = f"ERR {type(exc).__name__}"
    return out


class _ParityMixin(unittest.TestCase):
    """Shared lab-vs-serving parity harness (no tests of its own)."""

    def assert_parity(self, files: dict[str, Any], tok: dict[str, Any] | None = None) -> None:
        try:
            from transformers import AutoTokenizer
        except ImportError:
            self.skipTest("transformers not installed")
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", files, tok=tok)
            lab = _snapshot(_build_primary_tokenizer(root))
            serving = _snapshot(
                AutoTokenizer.from_pretrained(
                    str(root), local_files_only=True, trust_remote_code=False
                )
            )
        self.assertEqual(lab, serving)

    def assert_lab_fails_closed(
        self, files: dict[str, Any], code: str = "special_tokens_unplumbable"
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", files)
            with self.assertRaises(StackUnavailableError) as caught:
                _build_primary_tokenizer(root)
        self.assertEqual(str(caught.exception), code)


def _config(**kw: Any) -> dict[str, Any]:
    return {"tokenizer_config.json": {**BASE, **kw}}


def _map(doc: dict[str, Any]) -> dict[str, Any]:
    return {"tokenizer_config.json": BASE, "special_tokens_map.json": doc}


class MapDictFlagTests(_ParityMixin):
    """BH20-5: special_tokens_map.json dict-form flags are preserved."""

    def test_map_dict_role_flags(self) -> None:
        self.assert_parity(
            _map(
                {
                    "pad_token": {
                        "content": "<pad>",
                        "normalized": True,
                        "lstrip": True,
                        "rstrip": True,
                        "single_word": True,
                    }
                }
            )
        )

    def test_map_dict_model_specific_flags(self) -> None:
        self.assert_parity(
            _map(
                {
                    "custom_token": {
                        "content": "<custom>",
                        "normalized": True,
                        "lstrip": True,
                        "single_word": True,
                    }
                }
            )
        )

    def test_map_dict_partial_flags_and_special_forced(self) -> None:
        # Serving pops a declared ``special`` and forces True; an
        # absent ``normalized`` defaults to False for a special.
        self.assert_parity(
            _map({"pad_token": {"content": "<pad>", "special": False, "lstrip": True}})
        )

    def test_map_dict_unknown_key_ignored(self) -> None:
        self.assert_parity(_map({"pad_token": {"content": "<pad>", "bogus": True, "lstrip": True}}))

    def test_map_dict_flag_nonbool_fails_closed(self) -> None:
        # Serving raises TypeError constructing the AddedToken.
        self.assert_lab_fails_closed(_map({"pad_token": {"content": "<pad>", "lstrip": 1}}))

    def test_map_dict_content_missing_is_empty(self) -> None:
        # BH20-34: AddedToken(**{...}) defaults content to "".
        self.assert_parity(_map({"custom_token": {"foo": 1}}))
        self.assert_parity(_map({"pad_token": {}}))
        self.assert_parity(_map({"custom_token": {"content": None}}))

    def test_map_dict_existing_added_token_flags_kept(self) -> None:
        # A content the backend already carries as an added token
        # keeps its backend flags; only ``special`` is forced.
        self.assert_parity(
            _map(
                {
                    "pad_token": {
                        "content": "<tokadded>",
                        "lstrip": False,
                        "normalized": False,
                        "single_word": False,
                    }
                }
            ),
            tok=TOK_ADDED,
        )

    def test_map_dict_plus_added_tokens_json(self) -> None:
        # The added_tokens.json entry wins over the map dict flags.
        files = _map({"pad_token": {"content": "<pad>", "lstrip": True, "normalized": True}})
        files["added_tokens.json"] = {"<pad>": 100, "<x>": 101}
        self.assert_parity(files)

    def test_map_extra_list_dict_entries(self) -> None:
        # BH20-34: map extra-list dict entries become AddedTokens.
        self.assert_parity(
            _map(
                {"extra_special_tokens": [{"content": "<e1>", "lstrip": True, "normalized": True}]}
            )
        )

    def test_map_extra_list_dict_then_str_same_content(self) -> None:
        # Last occurrence's form decides the final flags.
        self.assert_parity(
            _map(
                {
                    "extra_special_tokens": [
                        {"content": "<e1>", "lstrip": True, "normalized": True},
                        "<e1>",
                    ]
                }
            )
        )
        self.assert_parity(
            _map(
                {
                    "extra_special_tokens": [
                        "<e1>",
                        {"content": "<e1>", "lstrip": True, "normalized": True},
                    ]
                }
            )
        )

    def test_map_extra_list_dict_special_key_fails_closed(self) -> None:
        # Serving passes special=True alongside the entry's own key.
        self.assert_lab_fails_closed(
            _map({"extra_special_tokens": [{"content": "<e1>", "special": False}]})
        )

    def test_config_type_added_token_forms(self) -> None:
        # convert_added_tokens: {"__type": "AddedToken", ...} in the
        # config is an AddedToken declaration with flags (BH20-5
        # class, config surface).
        self.assert_parity(
            _config(
                pad_token={
                    "__type": "AddedToken",
                    "content": "<pad>",
                    "lstrip": True,
                    "normalized": True,
                }
            )
        )
        self.assert_parity(
            _config(
                custom_token={
                    "__type": "AddedToken",
                    "content": "<custom>",
                    "lstrip": True,
                    "normalized": True,
                }
            )
        )
        self.assert_parity(
            _config(
                extra_special_tokens=[
                    {
                        "__type": "AddedToken",
                        "content": "<e1>",
                        "special": False,
                        "lstrip": True,
                    }
                ]
            )
        )


class MapChatTemplateTests(_ParityMixin):
    """BH20-6: chat_template in special_tokens_map.json wins."""

    def test_map_template_beats_config(self) -> None:
        self.assert_parity(_map({"chat_template": "MAPTMPL"}))

    def test_map_template_beats_root_file(self) -> None:
        files = _map({"chat_template": "MAPTMPL"})
        files["chat_template.jinja"] = "ROOT"
        self.assert_parity(files)

    def test_map_template_beats_additional_default(self) -> None:
        files = _map({"chat_template": "MAPTMPL"})
        files["additional_chat_templates/default.jinja"] = "DEF"
        self.assert_parity(files)

    def test_map_template_beats_additional_without_default(self) -> None:
        files = _map({"chat_template": "MAPTMPL"})
        files["additional_chat_templates/tool.jinja"] = "TOOL"
        self.assert_parity(files)

    def test_map_template_without_config_template(self) -> None:
        config = {k: v for k, v in BASE.items() if k != "chat_template"}
        self.assert_parity(
            {
                "tokenizer_config.json": config,
                "special_tokens_map.json": {"chat_template": "MAPTMPL"},
            }
        )

    def test_map_template_list_form(self) -> None:
        self.assert_parity(_map({"chat_template": [{"name": "default", "template": "MAPDEF"}]}))

    def test_map_template_null_and_empty(self) -> None:
        self.assert_parity(_map({"chat_template": None}))
        self.assert_parity(_map({"chat_template": ""}))

    def test_map_template_dict_form_fails_closed(self) -> None:
        # Serving turns a map dict into an AddedToken template and
        # rendering raises TypeError; the lab fails closed named.
        self.assert_lab_fails_closed(
            _map({"chat_template": {"default": "MAPDEF"}}),
            code="chat_template_unreadable",
        )
        self.assert_lab_fails_closed(_map({"chat_template": 5}), code="chat_template_unreadable")

    def test_map_template_ignored_with_decoder(self) -> None:
        files = _config(added_tokens_decoder={"100": {"content": "<x>"}})
        files["special_tokens_map.json"] = {"chat_template": "MAPTMPL"}
        self.assert_parity(files)

    def test_map_template_scanned_by_firewall(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", _map({"chat_template": TMPL}))
            template, detail = _resolve_chat_template(root)
            firewall = template_firewall(root)
        self.assertEqual((template, detail), (TMPL, ""))
        self.assertEqual(firewall["status"], "allowed")


class ModelSpecificDictTests(_ParityMixin):
    """BH20-12: config model_specific_special_tokens is read."""

    def test_msst_basic_and_order(self) -> None:
        self.assert_parity(
            _config(
                pad_token="<pad>",
                extra_special_tokens=["<e1>"],
                model_specific_special_tokens={
                    "custom_token": "<custom>",
                    "image_token": "<image>",
                },
            )
        )

    def test_msst_role_key_overrides(self) -> None:
        self.assert_parity(_config(model_specific_special_tokens={"bos_token": "<newbos>"}))

    def test_msst_empty_and_nontoken_key(self) -> None:
        self.assert_parity(_config(model_specific_special_tokens={"custom_token": ""}))
        self.assert_parity(_config(model_specific_special_tokens={"image": "<custom>"}))

    def test_msst_beats_map_plain_and_dict(self) -> None:
        files = _config(model_specific_special_tokens={"custom_token": "<frommsst>"})
        files["special_tokens_map.json"] = {"custom_token": "<custom>"}
        self.assert_parity(files)
        files["special_tokens_map.json"] = {"custom_token": {"content": "<custom>", "lstrip": True}}
        self.assert_parity(files)

    def test_msst_merges_map_extra_dict(self) -> None:
        files = _config(model_specific_special_tokens={"custom_token": "<frommsst>"})
        files["special_tokens_map.json"] = {"extra_special_tokens": {"image_token": "<image>"}}
        self.assert_parity(files)

    def test_config_custom_and_extra_dict_overwrite_msst(self) -> None:
        # Collected config declarations replace the msst dict whole,
        # so even a malformed msst is never validated then.
        self.assert_parity(
            _config(
                model_specific_special_tokens={"custom_token": "<frommsst>"},
                custom_token="<custom>",
            )
        )
        self.assert_parity(
            _config(
                model_specific_special_tokens=["bad"],
                extra_special_tokens={"custom_token": "<custom>"},
            )
        )

    def test_msst_malformed_fails_closed(self) -> None:
        # Serving raises TypeError for each of these.
        self.assert_lab_fails_closed(_config(model_specific_special_tokens=["<custom>"]))
        self.assert_lab_fails_closed(_config(model_specific_special_tokens={"custom_token": 5}))
        self.assert_lab_fails_closed(_config(model_specific_special_tokens={"custom_token": None}))
        self.assert_lab_fails_closed(
            _config(model_specific_special_tokens={"custom_token": {"content": "<custom>"}})
        )
        self.assert_lab_fails_closed(
            _map({"model_specific_special_tokens": {"custom_token": "<custom>"}})
        )
        self.assert_lab_fails_closed(_map({"model_specific_special_tokens": "<custom>"}))

    def test_map_msst_null_overwrites_config_custom(self) -> None:
        files = _config(custom_token="<custom>")
        files["special_tokens_map.json"] = {"model_specific_special_tokens": None}
        self.assert_parity(files)

    def test_msst_with_decoder_and_added_tokens(self) -> None:
        self.assert_parity(
            _config(
                added_tokens_decoder={"100": {"content": "<x>"}},
                model_specific_special_tokens={"custom_token": "<custom>"},
            )
        )
        files = _config(model_specific_special_tokens={"custom_token": "<custom>"})
        files["added_tokens.json"] = {"<custom>": 100, "<x>": 101}
        self.assert_parity(files)

    def test_msst_type_added_token_value(self) -> None:
        self.assert_parity(
            _config(
                model_specific_special_tokens={
                    "custom_token": {
                        "__type": "AddedToken",
                        "content": "<custom>",
                        "lstrip": True,
                    }
                }
            )
        )


class FlagRestoreScopeTests(_ParityMixin):
    """BH20-13: pre-existing added entries keep their flags."""

    def test_decoder_doubling_as_extra(self) -> None:
        self.assert_parity(
            _config(
                added_tokens_decoder={"100": {"content": "<x>", "lstrip": True}},
                extra_special_tokens=["<x>"],
            )
        )

    def test_decoder_doubling_as_additional(self) -> None:
        self.assert_parity(
            _config(
                added_tokens_decoder={"100": {"content": "<x>", "lstrip": True}},
                additional_special_tokens=["<x>"],
            )
        )

    def test_decoder_doubling_as_model_specific(self) -> None:
        # Named forcing flips special and the implicit normalized.
        self.assert_parity(
            _config(
                added_tokens_decoder={"100": {"content": "<x>", "lstrip": True}},
                custom_token="<x>",
            )
        )

    def test_decoder_doubling_as_role(self) -> None:
        self.assert_parity(
            _config(
                added_tokens_decoder={"100": {"content": "<x>", "lstrip": True}},
                pad_token="<x>",
            )
        )

    def test_decoder_explicit_normalized_kept_for_named(self) -> None:
        self.assert_parity(
            _config(
                added_tokens_decoder={
                    "100": {"content": "<x>", "lstrip": True, "normalized": True}
                },
                custom_token="<x>",
            )
        )

    def test_tokenizer_json_added_doubling(self) -> None:
        self.assert_parity(_config(pad_token="<tokadded>"), tok=TOK_ADDED)
        self.assert_parity(_config(custom_token="<tokadded>"), tok=TOK_ADDED)
        self.assert_parity(_config(extra_special_tokens=["<tokadded>"]), tok=TOK_ADDED)

    def test_added_tokens_json_doubling_controls(self) -> None:
        for kw in (
            {"custom_token": "<x>"},
            {"extra_special_tokens": ["<x>"]},
            {"pad_token": "<x>"},
        ):
            files = _config(**kw)
            files["added_tokens.json"] = {"<x>": 100}
            self.assert_parity(files)


class AvailabilityClusterTests(_ParityMixin):
    """BH20-34: fail-closed shapes serving loads, adjudicated."""

    def test_config_additional_dict_form(self) -> None:
        self.assert_parity(_config(additional_special_tokens={"custom_token": "<custom>"}))
        self.assert_parity(_config(additional_special_tokens={"bos_token": "<newbos>"}))
        self.assert_parity(
            _config(
                additional_special_tokens={"custom_token": "<custom>"},
                extra_special_tokens=[],
            )
        )
        # A surviving extra list drops the additional dict whole.
        self.assert_parity(
            _config(
                additional_special_tokens={"custom_token": "<custom>"},
                extra_special_tokens=["<e1>"],
            )
        )

    def test_map_additional_dict_fails_closed(self) -> None:
        # Serving raises TypeError (dict becomes an AddedToken).
        self.assert_lab_fails_closed(
            _map({"additional_special_tokens": {"custom_token": "<custom>"}})
        )

    def test_decoder_grammar_and_entry_shapes(self) -> None:
        for key in (" 100", "\t100", "100\n", "1_00", "１００", "١٠٠"):
            self.assert_parity(_config(added_tokens_decoder={key: {"content": "<x>"}}))
        self.assert_parity(_config(added_tokens_decoder={"100": {"content": "<x>", "bogus": True}}))
        self.assert_parity(_config(added_tokens_decoder={"100": {"content": ""}}))
        self.assert_parity(_config(added_tokens_decoder={"100": {"lstrip": True}}))
        self.assert_parity(_config(added_tokens_decoder={"100": {"content": None}}))

    def test_decoder_id_unparseable_fails_closed_fixed_code(self) -> None:
        self.assert_lab_fails_closed(_config(added_tokens_decoder={"1 00": {"content": "<x>"}}))
        self.assert_lab_fails_closed(_config(added_tokens_decoder={"9" * 5000: {"content": "<x>"}}))

    def test_empty_extra_entries(self) -> None:
        self.assert_parity(_config(extra_special_tokens=["", "<e1>"]))
        self.assert_parity(_config(additional_special_tokens=[""]))
        self.assert_parity(_map({"extra_special_tokens": [""]}))
        self.assert_parity(_map({"additional_special_tokens": [""]}))

    def test_additional_templates_nonregular_ignored(self) -> None:
        files = _config()
        files["additional_chat_templates"] = "not a dir"
        self.assert_parity(files)
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", _config())
            (root / "additional_chat_templates" / "default.jinja").mkdir(parents=True)
            template, detail = _resolve_chat_template(root)
        self.assertEqual((template, detail), (TMPL, ""))

    def test_internal_name_keys_fail_closed(self) -> None:
        # Adjudicated stricter (BH19-19 class): these names collide
        # with tokenizer internals the lab plumbs as attributes;
        # serving keeps them in its special-tokens map only. The
        # denylist is the mechanism, enumerated in render_worker.
        for key in (
            "backend_tokenizer",
            "_tokenizer",
            "init_kwargs",
            "_special_tokens_map",
            "model_input_names",
            "vocab_files_names",
            "num_special_tokens_to_add",
            "_added_tokens_decoder",
            "split_special_tokens",
            "verbose",
            "decoder",
            "model",
            "bos_token_ids",
            "pad_token_type_id",
        ):
            self.assert_lab_fails_closed(_config(extra_special_tokens={key: "<custom>"}))
        # The denylist itself refuses them at resolution, before
        # any attribute plumbing is attempted.
        from model_protocol_lab.render_worker import declared_specials_from_docs

        for key in ("verbose", "backend_tokenizer", "init_kwargs"):
            with self.assertRaises(StackUnavailableError):
                declared_specials_from_docs({"extra_special_tokens": {key: "<custom>"}}, None)


class MergeInteractionTests(_ParityMixin):
    """BH20-12/34 merge interactions execute-verified vs serving."""

    def test_map_extra_null_overwrites_config(self) -> None:
        files = _config(extra_special_tokens=["<e1>"])
        files["special_tokens_map.json"] = {"extra_special_tokens": None}
        self.assert_parity(files)

    def test_map_extra_dict_plus_map_additional(self) -> None:
        self.assert_parity(
            _map(
                {
                    "extra_special_tokens": {"custom_token": "<custom>"},
                    "additional_special_tokens": ["<e1>"],
                }
            )
        )

    def test_named_then_extra_same_content_extra_form_wins(self) -> None:
        files = _config(custom_token="<x>")
        files["special_tokens_map.json"] = {
            "extra_special_tokens": [{"content": "<x>", "lstrip": True, "normalized": True}]
        }
        self.assert_parity(files)

    def test_config_extra_falsy_additional_converts(self) -> None:
        self.assert_parity(_config(extra_special_tokens="", additional_special_tokens=["<e1>"]))
        self.assert_parity(_config(extra_special_tokens=0, additional_special_tokens=["<e1>"]))

    def test_msst_malformed_map_msst_null_clears(self) -> None:
        files = _config(model_specific_special_tokens=["bad"])
        files["special_tokens_map.json"] = {"model_specific_special_tokens": None}
        self.assert_parity(files)

    def test_map_msst_null_plus_map_extra_dict_fails_closed(self) -> None:
        self.assert_lab_fails_closed(
            _map(
                {
                    "model_specific_special_tokens": None,
                    "extra_special_tokens": {"custom_token": "<custom>"},
                }
            )
        )


class WorkerSessionSpecTests(unittest.TestCase):
    """BH20-5: flag specs survive the render-worker frame."""

    def test_named_spec_encode_through_worker(self) -> None:
        from model_protocol_lab.render_worker import (
            RenderSession,
            declared_specials_from_docs,
        )

        declared = declared_specials_from_docs(
            BASE,
            {
                "pad_token": {
                    "content": "<pad>",
                    "normalized": True,
                    "lstrip": True,
                    "rstrip": True,
                    "single_word": True,
                }
            },
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", {"tokenizer_config.json": BASE})
            session = RenderSession(
                str(root / "tokenizer.json"),
                TMPL,
                declared.roles["bos_token"],
                eos_token=declared.roles["eos_token"],
                pad_token=declared.roles["pad_token"],
                unk_token=declared.roles["unk_token"],
                named_specs=tuple((declared.named_specs or {}).items()),
                extra_specs=tuple((declared.extra_specs or {}).items()),
            )
            with session:
                session.start()
                ids = session.encode("hello<pad>world")
        # Serving ids for the single_word/normalized pad (BH20-5
        # repro): the pad does not match inside the word.
        self.assertEqual(ids, (3, 0, 0, 0, 4))


class Wave20BranchCoverageTests(unittest.TestCase):
    """Genuine branch tests for BH20-5/6/12/13/34 surfaces."""

    def test_map_extra_dict_entry_with_special_key_refused(self) -> None:
        from model_protocol_lab.render_worker import declared_specials_from_docs

        with self.assertRaises(StackUnavailableError):
            declared_specials_from_docs(
                {},
                {"extra_special_tokens": [{"content": "<e>", "special": True}]},
            )

    def test_config_extra_null_blocks_map_additional(self) -> None:
        from model_protocol_lab.render_worker import declared_specials_from_docs

        declared = declared_specials_from_docs(
            {"extra_special_tokens": None},
            {"additional_special_tokens": ["<a>"]},
        )
        self.assertEqual(declared.extra, [])

    def test_map_extra_dict_non_string_key_refused(self) -> None:
        from model_protocol_lab.render_worker import declared_specials_from_docs

        with self.assertRaises(StackUnavailableError):
            declared_specials_from_docs(
                {},
                {"extra_special_tokens": {7: "<x>"}},  # type: ignore[dict-item]
            )

    def test_map_chat_template_too_large(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(
                Path(tmp) / "ckpt",
                {
                    "tokenizer_config.json": BASE,
                    "special_tokens_map.json": {"chat_template": "x" * 1_000_001},
                },
            )
            self.assertEqual(_resolve_chat_template(root), (None, "chat_template_too_large"))

    def test_worker_frame_spec_maps_validated(self) -> None:
        from model_protocol_lab.render_worker import _init_worker

        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", {"tokenizer_config.json": BASE})
            frame: dict[str, Any] = {
                "tokenizer_file": str(root / "tokenizer.json"),
                "template": TMPL,
                "named_specs": {"pad_token": {"content": "<pad>", "special": True}},
                "extra_specs": {"<e1>": {"content": "<e1>"}},
            }
            tokenizer, reply = _init_worker(frame)
            self.assertIsNotNone(tokenizer, reply)
            bad = dict(frame, named_specs={"pad_token": {"content": 7}})
            tokenizer, reply = _init_worker(bad)
            self.assertIsNone(tokenizer)
            self.assertEqual(reply["code"], "tokenizer_load_failed")
            bad_type = dict(frame, extra_specs=["<e1>"])
            tokenizer, reply = _init_worker(bad_type)
            self.assertIsNone(tokenizer)
            self.assertEqual(reply["code"], "tokenizer_load_failed")


if __name__ == "__main__":
    unittest.main()
