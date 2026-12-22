"""Cycle 274: wave-18 specials/template parity completion (BH18-1).

Spec: serving parity. The lab bare load plus declared-specials
plumbing must resolve the same roles, extra specials, added tokens,
vocab ids, chat template, render text, and encode ids as
``AutoTokenizer.from_pretrained(local_files_only=True,
trust_remote_code=False)`` on transformers 5.27.1, or fail closed
with a fixed code where serving refuses. BH18-1 enumerated six
silent-divergence classes the wave-17 fixes did not cover; the
repair census additionally execute-verified the list-precedence
semantics (additional converts to extra only when no extra list
survives), the added_tokens_decoder surface (whose presence makes
serving ignore special_tokens_map.json entirely), model-specific
``*_token`` declarations, dict/list-form chat templates, and
verbatim empty/whitespace templates.

Regression-first: every parity shape below diverged pre-fix.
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
TMPL = (
    "{{ bos_token }}|{{ eos_token }}|{{ pad_token }}|{{ unk_token }}|"
    "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    "{{ add_generation_prompt }}"
)
BASE: dict[str, Any] = {
    "tokenizer_class": "PreTrainedTokenizerFast",
    "bos_token": "<s>",
    "eos_token": "</s>",
    "unk_token": "<unk>",
    "chat_template": TMPL,
}
ENCODE_TEXT = "<e1> <e2> <a1> <a2> <x2> <y> <added> <image> <pad> hello"


def _write(root: Path, files: dict[str, Any]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "tokenizer.json").write_text(json.dumps(TOK), encoding="utf-8")
    for name, content in files.items():
        (root / name).write_text(
            content if isinstance(content, str) else json.dumps(content), encoding="utf-8"
        )
    return root


def _snapshot(tokenizer: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "bos": tokenizer.bos_token,
        "eos": tokenizer.eos_token,
        "pad": tokenizer.pad_token,
        "all_special": sorted(tokenizer.all_special_tokens),
        "vocab": tokenizer.get_vocab(),
        "len": len(tokenizer),
    }
    try:
        out["render"] = tokenizer.apply_chat_template(
            [{"role": "user", "content": "hello"}],
            tokenize=False,
            add_generation_prompt=True,
        )
    except (TypeError, ValueError) as exc:  # parity compares failure class
        out["render"] = f"ERR {type(exc).__name__}"
    out["enc"] = tokenizer.encode(ENCODE_TEXT, add_special_tokens=False)
    return out


class SpecialsParityTests(unittest.TestCase):
    """BH18-1: lab load equals serving load on every declared shape."""

    def assert_parity(self, files: dict[str, Any]) -> None:
        try:
            from transformers import AutoTokenizer
        except ImportError:
            self.skipTest("transformers not installed")
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", files)
            lab = _snapshot(_build_primary_tokenizer(root))
            serving = _snapshot(
                AutoTokenizer.from_pretrained(
                    str(root), local_files_only=True, trust_remote_code=False, token=None
                )
            )
        self.assertEqual(lab, serving)

    def test_additional_special_tokens_in_config(self) -> None:
        self.assert_parity(
            {"tokenizer_config.json": {**BASE, "additional_special_tokens": ["<x2>"]}}
        )

    def test_extra_special_tokens_in_map(self) -> None:
        self.assert_parity(
            {
                "tokenizer_config.json": BASE,
                "special_tokens_map.json": {"extra_special_tokens": ["<y>"]},
            }
        )

    def test_list_precedence_both_docs(self) -> None:
        # Serving semantics (execute-verified): extra lists merge
        # config-then-map; additional converts to extra only when no
        # extra list survives, so both additional lists drop here.
        self.assert_parity(
            {
                "tokenizer_config.json": {
                    **BASE,
                    "extra_special_tokens": ["<e1>"],
                    "additional_special_tokens": ["<a1>"],
                },
                "special_tokens_map.json": {
                    "extra_special_tokens": ["<e2>"],
                    "additional_special_tokens": ["<a2>"],
                },
            }
        )

    def test_list_precedence_config_additional_map_extra(self) -> None:
        self.assert_parity(
            {
                "tokenizer_config.json": {**BASE, "additional_special_tokens": ["<a1>"]},
                "special_tokens_map.json": {"extra_special_tokens": ["<e2>"]},
            }
        )

    def test_list_precedence_config_extra_map_additional(self) -> None:
        self.assert_parity(
            {
                "tokenizer_config.json": {**BASE, "extra_special_tokens": ["<e1>"]},
                "special_tokens_map.json": {"additional_special_tokens": ["<a2>"]},
            }
        )

    def test_null_role_in_map_overrides_config(self) -> None:
        self.assert_parity(
            {
                "tokenizer_config.json": BASE,
                "special_tokens_map.json": {"eos_token": None},
            }
        )

    def test_empty_jinja_template_verbatim(self) -> None:
        self.assert_parity({"tokenizer_config.json": BASE, "chat_template.jinja": ""})

    def test_whitespace_jinja_template_verbatim(self) -> None:
        self.assert_parity({"tokenizer_config.json": BASE, "chat_template.jinja": "   \n"})

    def test_whitespace_config_template_verbatim(self) -> None:
        self.assert_parity({"tokenizer_config.json": {**BASE, "chat_template": "   "}})

    def test_empty_config_template_verbatim(self) -> None:
        self.assert_parity({"tokenizer_config.json": {**BASE, "chat_template": ""}})

    def test_dict_form_chat_template_default(self) -> None:
        self.assert_parity(
            {
                "tokenizer_config.json": {
                    **BASE,
                    "chat_template": {"default": TMPL, "tool_use": "TOOL"},
                }
            }
        )

    def test_list_form_chat_template_default(self) -> None:
        self.assert_parity(
            {
                "tokenizer_config.json": {
                    **BASE,
                    "chat_template": [
                        {"name": "default", "template": TMPL},
                        {"name": "tool_use", "template": "TOOL"},
                    ],
                }
            }
        )

    def test_added_tokens_decoder_registered(self) -> None:
        self.assert_parity(
            {
                "tokenizer_config.json": {
                    **BASE,
                    "added_tokens_decoder": {
                        "5": {
                            "content": "<added>",
                            "special": True,
                            "single_word": False,
                            "lstrip": False,
                            "rstrip": False,
                            "normalized": False,
                        }
                    },
                }
            }
        )

    def test_added_tokens_decoder_order_and_map_ignored(self) -> None:
        # Serving reads special_tokens_map.json only when the config
        # carries no added_tokens_decoder; declared ids order the
        # registration, assigned sequentially from the vocab end.
        self.assert_parity(
            {
                "tokenizer_config.json": {
                    **BASE,
                    "added_tokens_decoder": {
                        "9": {"content": "<a2>", "special": True},
                        "6": {"content": "<a1>", "special": False},
                    },
                },
                "special_tokens_map.json": {"eos_token": None, "pad_token": "<pad>"},
            }
        )

    def test_model_specific_token_declared(self) -> None:
        self.assert_parity({"tokenizer_config.json": {**BASE, "image_token": "<image>"}})

    def test_extra_dict_form_model_specific(self) -> None:
        self.assert_parity(
            {
                "tokenizer_config.json": {
                    **BASE,
                    "extra_special_tokens": {"image_token": "<image>"},
                }
            }
        )

    def test_registration_order_added_roles_model_extra(self) -> None:
        self.assert_parity(
            {
                "tokenizer_config.json": {
                    **BASE,
                    "pad_token": "<pad>",
                    "image_token": "<image>",
                    "extra_special_tokens": ["<e1>"],
                    "added_tokens_decoder": {"5": {"content": "<added>", "special": True}},
                }
            }
        )


class TemplateResolutionTests(unittest.TestCase):
    """BH18-1: template resolution fails closed, never false-absent."""

    def test_dict_template_without_default_is_not_no_template(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(
                Path(tmp) / "ckpt",
                {"tokenizer_config.json": {**BASE, "chat_template": {"tool_use": "TOOL"}}},
            )
            template, detail = _resolve_chat_template(root)
            firewall = template_firewall(root)
        self.assertIsNone(template)
        self.assertEqual(detail, "chat_template_no_default")
        self.assertEqual(firewall["status"], "unavailable")
        self.assertEqual(firewall["detail"], "chat_template_no_default")

    def test_dict_template_default_scanned_by_firewall(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(
                Path(tmp) / "ckpt",
                {
                    "tokenizer_config.json": {
                        **BASE,
                        "chat_template": {"default": TMPL, "tool_use": "TOOL"},
                    }
                },
            )
            firewall = template_firewall(root)
        self.assertEqual(firewall["status"], "allowed")

    def test_named_template_file_without_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(
                Path(tmp) / "ckpt",
                {"tokenizer_config.json": BASE, "chat_template_tool_use.jinja": "TOOL"},
            )
            template, detail = _resolve_chat_template(root)
        self.assertIsNone(template)
        self.assertEqual(detail, "chat_template_no_default")

    def test_malformed_added_tokens_decoder_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(
                Path(tmp) / "ckpt",
                {
                    "tokenizer_config.json": {
                        **BASE,
                        "added_tokens_decoder": {"x": {"content": "<added>"}},
                    }
                },
            )
            with self.assertRaises(ValueError) as ctx:
                _build_primary_tokenizer(root)
        self.assertEqual(str(ctx.exception), "special_tokens_unplumbable")

    def test_mapping_form_list_entry_fails_closed(self) -> None:
        # Serving raises TypeError for mapping-form list entries.
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(
                Path(tmp) / "ckpt",
                {
                    "tokenizer_config.json": BASE,
                    "special_tokens_map.json": {
                        "additional_special_tokens": [{"content": "<a2>", "special": True}]
                    },
                },
            )
            with self.assertRaises(ValueError) as ctx:
                _build_primary_tokenizer(root)
        self.assertEqual(str(ctx.exception), "special_tokens_unplumbable")


class MalformedDeclarationBranchTests(unittest.TestCase):
    """BH18-1: every malformed declaration shape fails closed.

    Spec: serving raises on these shapes (execute-verified census);
    the lab must refuse with the fixed code, never register a shape
    serving never produces. Each case pins one fail-closed branch
    of the parity plumbing.
    """

    def assert_unplumbable(self, config: Any, map_doc: Any = None) -> None:
        from model_protocol_lab.render_worker import declared_specials_from_docs

        with self.assertRaises(ValueError) as ctx:
            declared_specials_from_docs(config, map_doc)
        self.assertEqual(str(ctx.exception), "special_tokens_unplumbable")

    def test_added_tokens_decoder_not_a_dict(self) -> None:
        self.assert_unplumbable({"added_tokens_decoder": ["<added>"]})

    def test_added_tokens_decoder_entry_not_a_dict(self) -> None:
        self.assert_unplumbable({"added_tokens_decoder": {"5": "<added>"}})

    def test_added_tokens_decoder_content_missing(self) -> None:
        self.assert_unplumbable({"added_tokens_decoder": {"5": {"special": True}}})

    def test_added_tokens_decoder_attr_not_bool(self) -> None:
        self.assert_unplumbable(
            {"added_tokens_decoder": {"5": {"content": "<added>", "special": "yes"}}}
        )

    def test_added_tokens_decoder_unknown_key(self) -> None:
        self.assert_unplumbable(
            {"added_tokens_decoder": {"5": {"content": "<added>", "bogus": True}}}
        )

    def test_config_extra_dict_entry_not_a_string(self) -> None:
        self.assert_unplumbable({"extra_special_tokens": {"image_token": 7}})

    def test_map_doc_not_a_dict(self) -> None:
        self.assert_unplumbable({}, ["eos_token"])

    def test_map_extra_dict_form_registers_model_specific(self) -> None:
        from model_protocol_lab.render_worker import declared_specials_from_docs

        declared = declared_specials_from_docs(
            {"extra_special_tokens": ["<e1>"]},
            {"extra_special_tokens": {"image_token": "<image>"}},
        )
        # The map dict overwrites the config extra list in serving.
        self.assertEqual(declared.extra, [])
        self.assertEqual(declared.model_specific, ["<image>"])

    def test_map_extra_dict_entry_not_a_string(self) -> None:
        self.assert_unplumbable({}, {"extra_special_tokens": {"image_token": 7}})

    def test_map_extra_list_merges_without_duplicates(self) -> None:
        from model_protocol_lab.render_worker import declared_specials_from_docs

        declared = declared_specials_from_docs(
            {"extra_special_tokens": ["<e1>"]},
            {"extra_special_tokens": ["<e1>", "<e2>"]},
        )
        self.assertEqual(declared.extra, ["<e1>", "<e2>"])

    def test_plumb_added_token_missing_from_vocab_fails_closed(self) -> None:
        from model_protocol_lab.render_worker import (
            AddedTokenSpec,
            DeclaredSpecials,
            plumb_declared_specials,
        )

        class _FakeTokenizer:
            def add_tokens(self, tokens: Any, special_tokens: bool = False) -> int:
                return 0

            def get_vocab(self) -> dict[str, int]:
                return {}

        declared = DeclaredSpecials(
            roles={},
            extra=[],
            model_specific=[],
            added_tokens=[AddedTokenSpec(content="<added>", special=True)],
        )
        with self.assertRaises(ValueError) as ctx:
            plumb_declared_specials(_FakeTokenizer(), declared)
        self.assertEqual(str(ctx.exception), "special_tokens_unplumbable")

    def _init_frame(self, root: Path, **overrides: Any) -> dict[str, Any]:
        frame: dict[str, Any] = {
            "tokenizer_file": str(root / "tokenizer.json"),
            "template": TMPL,
        }
        frame.update(overrides)
        return frame

    def test_worker_init_rejects_bad_model_specific_frame(self) -> None:
        from model_protocol_lab.render_worker import _init_worker

        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", {})
            tokenizer, reply = _init_worker(
                self._init_frame(root, model_specific_special_tokens=[7])
            )
        self.assertIsNone(tokenizer)
        self.assertEqual(reply, {"status": "init_error", "code": "tokenizer_load_failed"})

    def test_worker_init_rejects_bad_added_tokens_frame(self) -> None:
        from model_protocol_lab.render_worker import _init_worker

        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", {})
            for bad in ("<added>", [{"special": True}], ["<added>"]):
                tokenizer, reply = _init_worker(self._init_frame(root, added_tokens=bad))
                self.assertIsNone(tokenizer)
                self.assertEqual(reply, {"status": "init_error", "code": "tokenizer_load_failed"})

    def test_worker_init_accepts_valid_added_tokens_frame(self) -> None:
        from model_protocol_lab.render_worker import _init_worker

        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", {})
            tokenizer, reply = _init_worker(
                self._init_frame(
                    root,
                    added_tokens=[{"content": "<added>", "special": True}],
                    model_specific_special_tokens=["<image>"],
                    extra_special_tokens=["<e1>"],
                )
            )
        self.assertIsNotNone(tokenizer)
        self.assertEqual(reply.get("status"), "ok")
        self.assertIn("<added>", tokenizer.get_vocab())

    def test_list_template_malformed_entry_unreadable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(
                Path(tmp) / "ckpt",
                {
                    "tokenizer_config.json": {
                        **BASE,
                        "chat_template": [{"name": "default"}],
                    }
                },
            )
            template, detail = _resolve_chat_template(root)
        self.assertIsNone(template)
        self.assertEqual(detail, "chat_template_unreadable")

    def test_dict_template_default_not_a_string_unreadable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(
                Path(tmp) / "ckpt",
                {
                    "tokenizer_config.json": {
                        **BASE,
                        "chat_template": {"default": 7},
                    }
                },
            )
            template, detail = _resolve_chat_template(root)
        self.assertIsNone(template)
        self.assertEqual(detail, "chat_template_unreadable")

    def test_dict_template_default_too_large(self) -> None:
        from model_protocol_lab.doctor import _CHAT_TEMPLATE_MAX_CHARS

        with tempfile.TemporaryDirectory() as tmp:
            root = _write(
                Path(tmp) / "ckpt",
                {
                    "tokenizer_config.json": {
                        **BASE,
                        "chat_template": {"default": "x" * (_CHAT_TEMPLATE_MAX_CHARS + 1)},
                    }
                },
            )
            template, detail = _resolve_chat_template(root)
        self.assertIsNone(template)
        self.assertEqual(detail, "chat_template_too_large")


if __name__ == "__main__":
    unittest.main()
