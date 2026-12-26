"""Cycle 274: wave-18 specials/template parity completion (BH18-1),
extended by wave-19 repairs BH19-16/19/35 (added_tokens.json,
model-specific plumbing, additional_chat_templates).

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
ENCODE_TEXT = "<e1> <e2> <a1> <a2> <x2> <y> <added> <image> <pad> <custom> <x1> hello"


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


def _snapshot(tokenizer: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "bos": tokenizer.bos_token,
        "eos": tokenizer.eos_token,
        "pad": tokenizer.pad_token,
        "unk": tokenizer.unk_token,
        "custom_token": getattr(tokenizer, "custom_token", None),
        "image_token": getattr(tokenizer, "image_token", None),
        "zeta_token": getattr(tokenizer, "zeta_token", None),
        "alpha_token": getattr(tokenizer, "alpha_token", None),
        "image": getattr(tokenizer, "image", None),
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
                    str(root), local_files_only=True, trust_remote_code=False, token=None
                )
            )
        self.assertEqual(lab, serving)


class SpecialsParityTests(_ParityMixin):
    """BH18-1: lab load equals serving load on every declared shape."""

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
        # BH19-35 correction: a root chat_template_<name>.jinja is
        # not a serving declaration surface; serving ignores it
        # (execute-verified), so the config template resolves. The
        # pre-fix scan fail-closed the whole load on a file serving
        # never reads.
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(
                Path(tmp) / "ckpt",
                {"tokenizer_config.json": BASE, "chat_template_tool_use.jinja": "TOOL"},
            )
            template, detail = _resolve_chat_template(root)
        self.assertEqual(template, TMPL)
        self.assertEqual(detail, "")

    def test_named_template_file_alone_is_no_template(self) -> None:
        config = {key: value for key, value in BASE.items() if key != "chat_template"}
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(
                Path(tmp) / "ckpt",
                {
                    "tokenizer_config.json": config,
                    "chat_template_tool_use.jinja": "TOOL",
                },
            )
            template, detail = _resolve_chat_template(root)
        self.assertIsNone(template)
        self.assertEqual(detail, "no_chat_template_declared")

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


class _UnplumbableMixin(unittest.TestCase):
    """Shared fail-closed harness (no tests of its own)."""

    def assert_unplumbable(self, config: Any, map_doc: Any = None, added_doc: Any = None) -> None:
        from model_protocol_lab.render_worker import declared_specials_from_docs

        with self.assertRaises(ValueError) as ctx:
            declared_specials_from_docs(config, map_doc, added_doc)
        self.assertEqual(str(ctx.exception), "special_tokens_unplumbable")

    def _init_frame(self, root: Path, **overrides: Any) -> dict[str, Any]:
        frame: dict[str, Any] = {
            "tokenizer_file": str(root / "tokenizer.json"),
            "template": TMPL,
        }
        frame.update(overrides)
        return frame


class MalformedDeclarationBranchTests(_UnplumbableMixin):
    """BH18-1: every malformed declaration shape fails closed.

    Spec: serving raises on these shapes (execute-verified census);
    the lab must refuse with the fixed code, never register a shape
    serving never produces. Each case pins one fail-closed branch
    of the parity plumbing.
    """

    def test_added_tokens_decoder_not_a_dict(self) -> None:
        self.assert_unplumbable({"added_tokens_decoder": ["<added>"]})

    def test_added_tokens_decoder_entry_not_a_dict(self) -> None:
        self.assert_unplumbable({"added_tokens_decoder": {"5": "<added>"}})

    def test_added_tokens_decoder_content_missing(self) -> None:
        # BH20-34: serving defaults missing decoder content to "";
        # the lab matches serving instead of refusing.
        from model_protocol_lab.render_worker import declared_specials_from_docs

        declared = declared_specials_from_docs(
            {"added_tokens_decoder": {"5": {"special": True}}}, None
        )
        self.assertEqual([spec.content for spec in declared.added_tokens], [""])
        self.assertTrue(declared.added_tokens[0].special)

    def test_added_tokens_decoder_attr_not_bool(self) -> None:
        self.assert_unplumbable(
            {"added_tokens_decoder": {"5": {"content": "<added>", "special": "yes"}}}
        )

    def test_added_tokens_decoder_unknown_key(self) -> None:
        # BH20-34: serving ignores unknown decoder keys; match it.
        from model_protocol_lab.render_worker import declared_specials_from_docs

        declared = declared_specials_from_docs(
            {"added_tokens_decoder": {"5": {"content": "<added>", "bogus": True}}},
            None,
        )
        self.assertEqual([spec.content for spec in declared.added_tokens], ["<added>"])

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
        self.assertEqual(declared.model_specific, {"image_token": "<image>"})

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
            model_specific={},
            added_tokens=[AddedTokenSpec(content="<added>", special=True)],
        )
        with self.assertRaises(ValueError) as ctx:
            plumb_declared_specials(_FakeTokenizer(), declared)
        self.assertEqual(str(ctx.exception), "special_tokens_unplumbable")

    def test_worker_init_rejects_bad_model_specific_frame(self) -> None:
        from model_protocol_lab.render_worker import _init_worker

        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", {})
            tokenizer, reply = _init_worker(
                self._init_frame(root, model_specific_special_tokens=["<image>"])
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
                    added_tokens=[{"content": "<added>", "special": True, "declared_id": 9}],
                    model_specific_special_tokens={"image_token": "<image>"},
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


CUSTOM_TMPL = (
    "{{ bos_token }}|{{ custom_token }}|{{ image_token }}|"
    "{{ zeta_token }}{{ alpha_token }}|"
    "{% for m in messages %}{{ m['content'] }}{% endfor %}"
)
CUSTOM_BASE: dict[str, Any] = {**BASE, "chat_template": CUSTOM_TMPL}


def _tok_with_added_x1() -> dict[str, Any]:
    """TOK plus a tokenizer.json added token <x1> at id 5."""
    tok = json.loads(json.dumps(TOK))
    tok["added_tokens"].append(
        {
            "id": 5,
            "content": "<x1>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": False,
        }
    )
    tok["model"]["vocab"]["<x1>"] = 5
    return tok


class AddedTokensJsonParityTests(_ParityMixin):
    """BH19-16: added_tokens.json is a declaration document.

    Spec: serving registers its tokens (declared id orders,
    sequential assignment from the vocab end) unless the config
    carries added_tokens_decoder, which makes serving ignore the
    file entirely. Every shape diverged pre-fix: the lab ignored
    the file, shifting every subsequent fresh id.
    """

    def test_added_tokens_json_only(self) -> None:
        self.assert_parity(
            {
                "tokenizer_config.json": BASE,
                "added_tokens.json": {"<added>": 5, "<x1>": 6},
            }
        )

    def test_added_tokens_json_with_map_eos(self) -> None:
        self.assert_parity(
            {
                "tokenizer_config.json": BASE,
                "special_tokens_map.json": {"eos_token": "<custom>"},
                "added_tokens.json": {"<added>": 5},
            }
        )

    def test_added_tokens_json_with_config_extra(self) -> None:
        self.assert_parity(
            {
                "tokenizer_config.json": {**BASE, "extra_special_tokens": ["<x1>"]},
                "added_tokens.json": {"<added>": 5},
            }
        )

    def test_added_tokens_json_far_gap_ids_order_only(self) -> None:
        self.assert_parity(
            {
                "tokenizer_config.json": BASE,
                "added_tokens.json": {"<x1>": 101, "<added>": 100},
            }
        )

    def test_added_tokens_json_duplicate_id_last_wins(self) -> None:
        self.assert_parity(
            {
                "tokenizer_config.json": BASE,
                "added_tokens.json": {"<added>": 5, "<x1>": 5},
            }
        )

    def test_added_tokens_json_id_collides_vocab(self) -> None:
        self.assert_parity({"tokenizer_config.json": BASE, "added_tokens.json": {"<added>": 3}})

    def test_added_tokens_json_content_is_role_extra_custom(self) -> None:
        # The custom content is not in serving's special set, so
        # its declared flags are special=False/normalized=True and
        # the final flags after model-specific registration are
        # (True, True); the flag restore in plumbing earns that.
        self.assert_parity(
            {
                "tokenizer_config.json": {
                    **CUSTOM_BASE,
                    "custom_token": "<custom>",
                    "extra_special_tokens": ["<x1>"],
                },
                "added_tokens.json": {"<s>": 9, "<x1>": 8, "<custom>": 7, "<added>": 6},
            }
        )

    def test_added_tokens_json_ignored_when_decoder_present(self) -> None:
        self.assert_parity(
            {
                "tokenizer_config.json": {
                    **BASE,
                    "added_tokens_decoder": {"5": {"content": "<added>", "special": True}},
                },
                "added_tokens.json": {"<x1>": 6},
            }
        )

    def test_added_tokens_json_malformed_ignored_when_decoder_present(self) -> None:
        # Serving never opens the file when the config carries a
        # decoder; the lab must not even read it.
        self.assert_parity(
            {
                "tokenizer_config.json": {
                    **BASE,
                    "added_tokens_decoder": {"5": {"content": "<added>", "special": True}},
                },
                "added_tokens.json": "{broken",
            }
        )

    def test_added_tokens_json_no_config_file(self) -> None:
        self.assert_parity({"added_tokens.json": {"<added>": 5}})

    def test_added_tokens_json_empty_doc(self) -> None:
        self.assert_parity({"tokenizer_config.json": BASE, "added_tokens.json": {}})

    def test_added_tokens_json_negative_and_huge_ids(self) -> None:
        self.assert_parity({"tokenizer_config.json": BASE, "added_tokens.json": {"<added>": -1}})
        self.assert_parity(
            {"tokenizer_config.json": BASE, "added_tokens.json": {"<added>": 10**12}}
        )

    def test_added_tokens_json_id_overwritten_by_tokenizer_json(self) -> None:
        # tokenizer.json's added tokens overwrite the decoder dict
        # by id in serving: the <added> entry at declared id 5
        # vanishes entirely.
        self.assert_parity(
            {"tokenizer_config.json": BASE, "added_tokens.json": {"<added>": 5}},
            tok=_tok_with_added_x1(),
        )

    def test_added_tokens_json_content_already_in_tokenizer_json(self) -> None:
        self.assert_parity(
            {
                "tokenizer_config.json": BASE,
                "added_tokens.json": {"<x1>": 9, "<added>": 6},
            },
            tok=_tok_with_added_x1(),
        )

    def test_decoder_entry_flag_defaults(self) -> None:
        # Absent normalized defaults to not special in serving.
        for entry in (
            {"content": "<a1>"},
            {"content": "<a1>", "special": True},
            {"content": "<a1>", "special": False, "normalized": False},
        ):
            with self.subTest(entry=entry):
                self.assert_parity(
                    {
                        "tokenizer_config.json": {
                            **BASE,
                            "added_tokens_decoder": {"6": entry},
                        }
                    }
                )

    def test_decoder_spec_doubling_as_role_keeps_normalized(self) -> None:
        self.assert_parity(
            {
                "tokenizer_config.json": {
                    **BASE,
                    "added_tokens_decoder": {
                        "5": {"content": "<s>", "special": False, "normalized": True}
                    },
                }
            }
        )


class AddedTokensJsonMalformedTests(_UnplumbableMixin):
    """BH19-16: malformed added_tokens.json shapes fail closed.

    Float/bool declared ids and empty content are adjudicated
    stricter than serving (which accepts or drops them); list
    form, string id, and null id are refused by both. A file that
    is not a JSON object reports the shared reader's
    ``tokenizer_config_unreadable``; a readable file with an
    unplumbable shape reports ``special_tokens_unplumbable``.
    """

    def test_added_doc_not_a_dict(self) -> None:
        self.assert_unplumbable({}, None, ["<added>"])

    def test_added_doc_string_id(self) -> None:
        self.assert_unplumbable({}, None, {"<added>": "5"})

    def test_added_doc_float_id(self) -> None:
        self.assert_unplumbable({}, None, {"<added>": 5.0})

    def test_added_doc_bool_id(self) -> None:
        self.assert_unplumbable({}, None, {"<added>": True})

    def test_added_doc_null_id(self) -> None:
        self.assert_unplumbable({}, None, {"<added>": None})

    def test_added_doc_empty_content(self) -> None:
        self.assert_unplumbable({}, None, {"": 5})

    def test_added_doc_ignored_when_decoder_present(self) -> None:
        from model_protocol_lab.render_worker import declared_specials_from_docs

        declared = declared_specials_from_docs(
            {"added_tokens_decoder": {"5": {"content": "<added>", "special": True}}},
            None,
            {"<x1>": "not-an-id"},
        )
        self.assertEqual([spec.content for spec in declared.added_tokens], ["<added>"])

    def test_added_tokens_file_not_an_object_unreadable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(
                Path(tmp) / "ckpt",
                {"tokenizer_config.json": BASE, "added_tokens.json": ["<added>"]},
            )
            with self.assertRaises(ValueError) as ctx:
                _build_primary_tokenizer(root)
        self.assertEqual(str(ctx.exception), "tokenizer_config_unreadable")

    def test_added_tokens_file_malformed_json_unreadable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(
                Path(tmp) / "ckpt",
                {"tokenizer_config.json": BASE, "added_tokens.json": "{broken"},
            )
            with self.assertRaises(ValueError) as ctx:
                _build_primary_tokenizer(root)
        self.assertEqual(str(ctx.exception), "tokenizer_config_unreadable")

    def test_added_tokens_file_bad_shape_unplumbable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(
                Path(tmp) / "ckpt",
                {"tokenizer_config.json": BASE, "added_tokens.json": {"<added>": "5"}},
            )
            with self.assertRaises(ValueError) as ctx:
                _build_primary_tokenizer(root)
        self.assertEqual(str(ctx.exception), "special_tokens_unplumbable")


class ModelSpecificParityTests(_ParityMixin):
    """BH19-19: model-specific *_token names are plumbed.

    Spec: serving's explicit/auto merge (config custom and dict
    forms explicit, plain map custom auto, map dict updates
    explicit, final ``{**auto, **explicit}``), dict-form role
    override, empty-string declarations registered as attributes,
    and the Jinja variable defined by name. Pre-fix the lab
    registered values as anonymous extra specials and templates
    rendered the variables empty.
    """

    def test_custom_config_rendered_by_name(self) -> None:
        self.assert_parity({"tokenizer_config.json": {**CUSTOM_BASE, "custom_token": "<custom>"}})

    def test_custom_extra_dict_rendered_by_name(self) -> None:
        self.assert_parity(
            {
                "tokenizer_config.json": {
                    **CUSTOM_BASE,
                    "extra_special_tokens": {"custom_token": "<custom>"},
                }
            }
        )

    def test_custom_map_only(self) -> None:
        self.assert_parity(
            {
                "tokenizer_config.json": CUSTOM_BASE,
                "special_tokens_map.json": {"custom_token": "<custom>"},
            }
        )

    def test_custom_map_mapping_form(self) -> None:
        self.assert_parity(
            {
                "tokenizer_config.json": CUSTOM_BASE,
                "special_tokens_map.json": {"custom_token": {"content": "<custom>"}},
            }
        )

    def test_custom_config_beats_map_plain(self) -> None:
        self.assert_parity(
            {
                "tokenizer_config.json": {**CUSTOM_BASE, "custom_token": "<custom>"},
                "special_tokens_map.json": {"custom_token": "<added>"},
            }
        )

    def test_custom_extra_dict_beats_map_plain(self) -> None:
        self.assert_parity(
            {
                "tokenizer_config.json": {
                    **CUSTOM_BASE,
                    "extra_special_tokens": {"custom_token": "<custom>"},
                },
                "special_tokens_map.json": {"custom_token": "<added>"},
            }
        )

    def test_custom_map_extra_dict_beats_config(self) -> None:
        self.assert_parity(
            {
                "tokenizer_config.json": {**CUSTOM_BASE, "custom_token": "<custom>"},
                "special_tokens_map.json": {"extra_special_tokens": {"custom_token": "<added>"}},
            }
        )

    def test_custom_map_extra_dict_beats_config_extra_dict(self) -> None:
        self.assert_parity(
            {
                "tokenizer_config.json": {
                    **CUSTOM_BASE,
                    "extra_special_tokens": {"custom_token": "<custom>"},
                },
                "special_tokens_map.json": {"extra_special_tokens": {"custom_token": "<added>"}},
            }
        )

    def test_extra_dict_bos_override(self) -> None:
        self.assert_parity(
            {
                "tokenizer_config.json": {
                    **CUSTOM_BASE,
                    "extra_special_tokens": {"bos_token": "<custom>"},
                }
            }
        )

    def test_extra_dict_bos_override_beats_map_bos(self) -> None:
        self.assert_parity(
            {
                "tokenizer_config.json": {
                    **CUSTOM_BASE,
                    "extra_special_tokens": {"bos_token": "<custom>"},
                },
                "special_tokens_map.json": {"bos_token": "<added>"},
            }
        )

    def test_map_extra_dict_bos_override(self) -> None:
        self.assert_parity(
            {
                "tokenizer_config.json": CUSTOM_BASE,
                "special_tokens_map.json": {"extra_special_tokens": {"bos_token": "<custom>"}},
            }
        )

    def test_custom_empty_config(self) -> None:
        self.assert_parity({"tokenizer_config.json": {**CUSTOM_BASE, "custom_token": ""}})

    def test_custom_empty_extra_dict(self) -> None:
        self.assert_parity(
            {
                "tokenizer_config.json": {
                    **CUSTOM_BASE,
                    "extra_special_tokens": {"custom_token": ""},
                }
            }
        )

    def test_custom_empty_map(self) -> None:
        self.assert_parity(
            {
                "tokenizer_config.json": CUSTOM_BASE,
                "special_tokens_map.json": {"custom_token": ""},
            }
        )

    def test_two_custom_registration_order(self) -> None:
        self.assert_parity(
            {
                "tokenizer_config.json": {
                    **CUSTOM_BASE,
                    "zeta_token": "<x1>",
                    "alpha_token": "<added>",
                    "extra_special_tokens": ["<image>"],
                }
            }
        )

    def test_custom_plus_added_tokens_json_order(self) -> None:
        self.assert_parity(
            {
                "tokenizer_config.json": {**CUSTOM_BASE, "custom_token": "<custom>"},
                "added_tokens.json": {"<added>": 5},
            }
        )

    def test_extra_dict_non_token_key(self) -> None:
        self.assert_parity(
            {
                "tokenizer_config.json": {
                    **CUSTOM_BASE,
                    "extra_special_tokens": {"image": "<image>"},
                }
            }
        )


class ModelSpecificRefusalTests(_UnplumbableMixin):
    """BH19-19: API-colliding model-specific names fail closed.

    Serving accepts these keys into its special-tokens map; the
    lab sets model-specific names as tokenizer attributes, so a
    key naming tokenizer API would overwrite a method or property
    on the measurement tokenizer. Adjudicated stricter.
    """

    def test_extra_dict_api_keys_refused(self) -> None:
        for key in (
            "extra_special_tokens",
            "additional_special_tokens",
            "chat_template",
            "all_special_tokens",
            "added_tokens_decoder",
            "bos_token_id",
            "encode",
            "__class__",
            "",
        ):
            with self.subTest(key=key):
                self.assert_unplumbable({"extra_special_tokens": {key: "<custom>"}})

    def test_map_extra_dict_api_key_refused(self) -> None:
        self.assert_unplumbable({}, {"extra_special_tokens": {"chat_template": "<custom>"}})

    def test_worker_init_rejects_bad_model_specific_dict_frame(self) -> None:
        from model_protocol_lab.render_worker import _init_worker

        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", {})
            for bad in (
                {"custom_token": 7},
                {7: "<custom>"},
                {"extra_special_tokens": "<custom>"},
                {"__class__": "<custom>"},
            ):
                tokenizer, reply = _init_worker(
                    self._init_frame(root, model_specific_special_tokens=bad)
                )
                self.assertIsNone(tokenizer)
                self.assertEqual(reply, {"status": "init_error", "code": "tokenizer_load_failed"})

    def test_worker_init_rejects_bad_declared_id_frame(self) -> None:
        from model_protocol_lab.render_worker import _init_worker

        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", {})
            for bad in ("5", 5.0, True):
                tokenizer, reply = _init_worker(
                    self._init_frame(
                        root,
                        added_tokens=[{"content": "<added>", "declared_id": bad}],
                    )
                )
                self.assertIsNone(tokenizer)
                self.assertEqual(reply, {"status": "init_error", "code": "tokenizer_load_failed"})


class AdditionalChatTemplatesTests(unittest.TestCase):
    """BH19-35: additional_chat_templates/ is the named surface.

    Spec (execute-verified against serving): any *.jinja file in
    the directory makes a named set {default: root
    chat_template.jinja if present} updated by the additional
    stems; the set overwrites the config template, and a set
    without default refuses instead of falling back.
    """

    def assert_resolution(self, files: dict[str, Any], expected: tuple[str | None, str]) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", files)
            self.assertEqual(_resolve_chat_template(root), expected)

    def test_additional_tool_plus_config_is_no_default(self) -> None:
        self.assert_resolution(
            {
                "tokenizer_config.json": BASE,
                "additional_chat_templates/tool_use.jinja": "TOOL",
            },
            (None, "chat_template_no_default"),
        )

    def test_additional_tool_alone_is_no_default(self) -> None:
        config = {key: value for key, value in BASE.items() if key != "chat_template"}
        self.assert_resolution(
            {
                "tokenizer_config.json": config,
                "additional_chat_templates/tool_use.jinja": "TOOL",
            },
            (None, "chat_template_no_default"),
        )

    def test_additional_default_alone_wins_over_config(self) -> None:
        self.assert_resolution(
            {
                "tokenizer_config.json": BASE,
                "additional_chat_templates/default.jinja": "ADDDEF",
            },
            ("ADDDEF", ""),
        )

    def test_additional_default_plus_tool(self) -> None:
        self.assert_resolution(
            {
                "tokenizer_config.json": BASE,
                "additional_chat_templates/default.jinja": "ADDDEF",
                "additional_chat_templates/tool_use.jinja": "TOOL",
            },
            ("ADDDEF", ""),
        )

    def test_root_jinja_plus_additional_tool(self) -> None:
        self.assert_resolution(
            {
                "tokenizer_config.json": BASE,
                "chat_template.jinja": "ROOTDEF",
                "additional_chat_templates/tool_use.jinja": "TOOL",
            },
            ("ROOTDEF", ""),
        )

    def test_additional_default_overwrites_root_jinja(self) -> None:
        self.assert_resolution(
            {
                "tokenizer_config.json": BASE,
                "chat_template.jinja": "ROOTDEF",
                "additional_chat_templates/default.jinja": "ADDDEF",
            },
            ("ADDDEF", ""),
        )

    def test_additional_non_jinja_ignored(self) -> None:
        self.assert_resolution(
            {
                "tokenizer_config.json": BASE,
                "additional_chat_templates/notes.txt": "X",
            },
            (TMPL, ""),
        )

    def test_additional_empty_stem_is_named_entry(self) -> None:
        # Serving registers the empty stem under ""; with no
        # default the set refuses, config does not rescue it.
        self.assert_resolution(
            {
                "tokenizer_config.json": BASE,
                "additional_chat_templates/.jinja": "EMPTYNAME",
            },
            (None, "chat_template_no_default"),
        )

    def test_additional_empty_stem_with_default(self) -> None:
        self.assert_resolution(
            {
                "tokenizer_config.json": BASE,
                "additional_chat_templates/.jinja": "EMPTYNAME",
                "additional_chat_templates/default.jinja": "ADDDEF",
            },
            ("ADDDEF", ""),
        )

    def test_additional_no_default_firewall_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(
                Path(tmp) / "ckpt",
                {
                    "tokenizer_config.json": BASE,
                    "additional_chat_templates/tool_use.jinja": "TOOL",
                },
            )
            firewall = template_firewall(root)
        self.assertEqual(firewall["status"], "unavailable")
        self.assertEqual(firewall["detail"], "chat_template_no_default")

    def test_additional_symlinked_file_unreadable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", {"tokenizer_config.json": BASE})
            target = Path(tmp) / "elsewhere.jinja"
            target.write_text("ADDDEF", encoding="utf-8")
            directory = root / "additional_chat_templates"
            directory.mkdir()
            os.symlink(target, directory / "default.jinja")
            self.assertEqual(_resolve_chat_template(root), (None, "chat_template_unreadable"))

    def test_additional_symlinked_directory_unreadable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", {"tokenizer_config.json": BASE})
            elsewhere = Path(tmp) / "elsewhere"
            elsewhere.mkdir()
            (elsewhere / "default.jinja").write_text("ADDDEF", encoding="utf-8")
            os.symlink(elsewhere, root / "additional_chat_templates")
            self.assertEqual(_resolve_chat_template(root), (None, "chat_template_unreadable"))

    def test_additional_too_many_templates_unreadable(self) -> None:
        from model_protocol_lab.doctor import _ADDITIONAL_CHAT_TEMPLATES_MAX

        files: dict[str, Any] = {"tokenizer_config.json": BASE}
        for index in range(_ADDITIONAL_CHAT_TEMPLATES_MAX + 1):
            files[f"additional_chat_templates/t{index}.jinja"] = "TOOL"
        self.assert_resolution(files, (None, "chat_template_unreadable"))

    def test_additional_oversize_template_too_large(self) -> None:
        from model_protocol_lab.doctor import _CHAT_TEMPLATE_MAX_CHARS

        self.assert_resolution(
            {
                "tokenizer_config.json": BASE,
                "additional_chat_templates/default.jinja": "x" * (_CHAT_TEMPLATE_MAX_CHARS + 1),
            },
            (None, "chat_template_too_large"),
        )

    def test_additional_invalid_utf8_unreadable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", {"tokenizer_config.json": BASE})
            directory = root / "additional_chat_templates"
            directory.mkdir()
            (directory / "default.jinja").write_bytes(b"\xff\xfe invalid")
            self.assertEqual(_resolve_chat_template(root), (None, "chat_template_unreadable"))


class AdditionalChatTemplatesParityTests(_ParityMixin):
    """BH19-35: resolved default renders as serving renders."""

    def test_additional_default_plus_tool_parity(self) -> None:
        self.assert_parity(
            {
                "tokenizer_config.json": BASE,
                "additional_chat_templates/default.jinja": TMPL,
                "additional_chat_templates/tool_use.jinja": "TOOL",
            }
        )

    def test_root_jinja_plus_additional_tool_parity(self) -> None:
        self.assert_parity(
            {
                "tokenizer_config.json": BASE,
                "chat_template.jinja": TMPL,
                "additional_chat_templates/tool_use.jinja": "TOOL",
            }
        )

    def test_root_named_file_ignored_parity(self) -> None:
        self.assert_parity({"tokenizer_config.json": BASE, "chat_template_tool_use.jinja": "TOOL"})


class Wave19BranchCoverageTests(unittest.TestCase):
    """Cycle 296: genuine branch tests for BH19-16/19/35 surfaces.

    Spec: the diff-coverage gate refused cycle 294 at 86.6% added
    lines; these tests exercise the uncovered branches themselves
    (denylist predicate, plumb restore, template read failures),
    not the gate arithmetic.
    """

    def test_model_specific_name_refusal_predicate(self) -> None:
        from model_protocol_lab.render_worker import _model_specific_name_refused

        self.assertTrue(_model_specific_name_refused(7))
        self.assertTrue(_model_specific_name_refused(""))
        self.assertTrue(_model_specific_name_refused("chat_template"))
        self.assertTrue(_model_specific_name_refused("__dunder__"))
        self.assertFalse(_model_specific_name_refused("image_token"))

    def test_plumb_restore_and_attribute_fallback(self) -> None:
        from model_protocol_lab.render_worker import (
            AddedTokenSpec,
            DeclaredSpecials,
            plumb_declared_specials,
        )

        class _Fake:
            """Tokenizer without SPECIAL_TOKENS_ATTRIBUTES (fallback)."""

            def __init__(self) -> None:
                self.added: list[tuple[list[str], bool]] = []
                self.all_special_tokens = ["<image>", "<e1>", ""]

            def add_tokens(self, tokens: Any, special_tokens: bool = False) -> int:
                self.added.append(([t.content for t in tokens], special_tokens))
                return len(tokens)

            def add_special_tokens(self, registration: dict[str, Any]) -> int:
                return len(registration)

            def get_vocab(self) -> dict[str, int]:
                return {"<image>": 5}

        fake = _Fake()
        declared = DeclaredSpecials(
            roles={"eos_token": "<image>"},
            extra=["<e1>"],
            model_specific={"image_token": "<image>", "empty_token": ""},
            added_tokens=[AddedTokenSpec(content="<image>", special=False, normalized=True)],
        )
        plumb_declared_specials(fake, declared)
        # BH20-13: no restore step — existing added entries are
        # never re-registered; the extra registration is last.
        self.assertEqual(fake.added[-1], (["<e1>"], False))
        self.assertNotIn((["<image>"], True), fake.added)
        self.assertEqual(fake.image_token, "<image>")  # type: ignore[attr-defined]
        self.assertEqual(fake.empty_token, "")  # type: ignore[attr-defined]
        self.assertIn("image_token", fake.SPECIAL_TOKENS_ATTRIBUTES)  # type: ignore[attr-defined]

    def test_plumb_failure_is_fixed_code(self) -> None:
        from model_protocol_lab.render_worker import (
            AddedTokenSpec,
            DeclaredSpecials,
            plumb_declared_specials,
        )

        class _Boom:
            def add_tokens(self, tokens: Any, special_tokens: bool = False) -> int:
                raise RuntimeError("boom")

        declared = DeclaredSpecials(
            roles={},
            extra=[],
            model_specific={},
            added_tokens=[AddedTokenSpec(content="<x>", special=True)],
        )
        with self.assertRaises(ValueError) as ctx:
            plumb_declared_specials(_Boom(), declared)
        self.assertEqual(str(ctx.exception), "special_tokens_unplumbable")

    def test_template_file_read_failures(self) -> None:
        from unittest.mock import patch

        from model_protocol_lab.doctor import _additional_chat_templates, _read_template_file

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad = root / "bad.jinja"
            bad.write_bytes(b"\xff\xfe invalid")
            self.assertEqual(_read_template_file(bad), (None, "chat_template_unreadable"))
            self.assertEqual(
                _read_template_file(root / "missing.jinja"),
                (None, "chat_template_unreadable"),
            )
            directory = root / "additional_chat_templates"
            directory.mkdir()
            with patch.object(Path, "iterdir", side_effect=OSError("denied")):
                self.assertEqual(
                    _additional_chat_templates(root),
                    (None, "chat_template_unreadable"),
                )

    def test_worker_init_rejects_denylisted_model_specific(self) -> None:
        from model_protocol_lab.render_worker import _init_worker

        with tempfile.TemporaryDirectory() as tmp:
            root = _write(Path(tmp) / "ckpt", {})
            for bad in ({"chat_template": "x"}, {"image_token": 7}, {"__x__": "y"}):
                tokenizer, reply = _init_worker(
                    self._frame(root, model_specific_special_tokens=bad)
                )
                self.assertIsNone(tokenizer)
                self.assertEqual(reply["code"], "tokenizer_load_failed")

    def test_additional_template_records_symlink_refused(self) -> None:
        from model_protocol_lab.servingbackends import _additional_chat_template_records

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "additional_chat_templates"
            directory.mkdir()
            (directory / "notes.txt").write_text("ignored", encoding="utf-8")
            target = root / "elsewhere.jinja"
            target.write_text("TOOL", encoding="utf-8")
            (directory / "tool.jinja").symlink_to(target)
            with self.assertRaises(ValueError) as ctx:
                _additional_chat_template_records(root)
            self.assertEqual(str(ctx.exception), "missing_or_unsafe_asset")
            self.assertEqual(_additional_chat_template_records(root / "absent"), [])

    def test_config_and_map_custom_shapes(self) -> None:
        from model_protocol_lab.render_worker import declared_specials_from_docs

        declared = declared_specials_from_docs(
            {"image_token": "<image>", "empty_token": "", "bad_token": 7},
            {"audio_token": {"content": "<audio>"}, "null_token": None},
        )
        self.assertEqual(
            declared.model_specific,
            {"audio_token": "<audio>", "image_token": "<image>", "empty_token": ""},
        )

    @staticmethod
    def _frame(root: Path, **overrides: Any) -> dict[str, Any]:
        frame: dict[str, Any] = {"tokenizer_file": str(root / "tokenizer.json"), "template": TMPL}
        frame.update(overrides)
        return frame


if __name__ == "__main__":
    unittest.main()
