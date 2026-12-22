"""Cycle 251: wave-17 specials plumbing completion (BH17-21, 25..32).

Spec: serving parity. A checkpoint's declared specials (tokenizer_config
and special_tokens_map, all seven roles plus extra_special_tokens) and
its chat template (config string or standalone chat_template.jinja) are
what AutoTokenizer.from_pretrained renders with; every lab render path
must render the same text and resolve the same ids, or fail closed with
a fixed code. Regression templates assert substitution (the special's
text appears in the render), not mere definedness (BH17-32).

Regression-first: every test fails against the pre-fix tree.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from model_protocol_lab.catalog import candidates
from model_protocol_lab.doctor import (
    _build_primary_tokenizer,
    template_conformance,
    template_firewall,
    template_probe_section,
)
from model_protocol_lab.fixtures import Fixture, Message

VOCAB = {"[UNK]": 0, "hello": 1, "world": 2}


def _write_checkpoint(
    root: Path,
    *,
    config: dict | None = None,
    special_map: dict | None = None,
    jinja: str | None = None,
    template: str | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    doc = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {"type": "WordLevel", "vocab": VOCAB, "unk_token": "[UNK]"},
    }
    (root / "tokenizer.json").write_text(json.dumps(doc), encoding="utf-8")
    cfg = dict(config or {})
    if template is not None:
        cfg["chat_template"] = template
    if cfg:
        (root / "tokenizer_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    if special_map is not None:
        (root / "special_tokens_map.json").write_text(json.dumps(special_map), encoding="utf-8")
    if jinja is not None:
        (root / "chat_template.jinja").write_text(jinja, encoding="utf-8")
    return root


CONCAT = (
    "{{ bos_token }}{% for m in messages %}[{{ m.role }}] {{ m.content }}"
    "{{ eos_token }}{% endfor %}"
)
CONDITIONAL = (
    "{% if eos_token is defined %}EOS={{ eos_token }}{% else %}NOEOS{% endif %}"
    "{% for m in messages %}{{ m.content }}{% endfor %}"
)
DEFAULT_FORM = "{{ pad_token|default('NOPAD') }}{% for m in messages %}{{ m.content }}{% endfor %}"
LOOP_FORM = (
    "{% for t in [bos_token, eos_token, sep_token] %}<{{ t }}>{% endfor %}"
    "{% for m in messages %}{{ m.content }}{% endfor %}"
)


class MapOnlySpecialsTests(unittest.TestCase):
    """BH17-21: specials declared only in special_tokens_map.json render."""

    def test_map_only_eos_substituted_in_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_checkpoint(
                Path(tmp) / "ckpt",
                template=CONCAT,
                special_map={"bos_token": "[BOS]", "eos_token": "[EOS]"},
            )
            section = template_probe_section(root)
        self.assertEqual(section["status"], "ok")
        self.assertEqual(section["counts"]["clean"], 8)

    def test_map_only_conditional_form(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_checkpoint(
                Path(tmp) / "ckpt", template=CONDITIONAL, special_map={"eos_token": "[EOS]"}
            )
            tok = _build_primary_tokenizer(root)
            out = tok.apply_chat_template(
                [{"role": "user", "content": "hello"}], tokenize=False, add_generation_prompt=False
            )
        self.assertIn("EOS=[EOS]", out)

    def test_examine_reports_map_specials(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_checkpoint(
                Path(tmp) / "ckpt",
                config={"model_type": "llama"},
                special_map={"bos_token": "[BOS]", "eos_token": "[EOS]", "pad_token": "[PAD]"},
            )
            # examine needs full assets; use the tokenizer builder surface instead
            tok = _build_primary_tokenizer(root)
        self.assertEqual(tok.bos_token, "[BOS]")
        self.assertEqual(tok.eos_token, "[EOS]")
        self.assertEqual(tok.pad_token, "[PAD]")
        self.assertIsNotNone(tok.eos_token_id)


class AllRolesTests(unittest.TestCase):
    """BH17-25: sep/cls/mask and extra_special_tokens are plumbed."""

    def test_sep_cls_mask_and_extra(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_checkpoint(
                Path(tmp) / "ckpt",
                config={
                    "sep_token": "[SEP]",
                    "cls_token": "[CLS]",
                    "mask_token": "[MASK]",
                    "extra_special_tokens": ["[EXTRA]"],
                },
            )
            tok = _build_primary_tokenizer(root)
        self.assertEqual(tok.sep_token, "[SEP]")
        self.assertEqual(tok.cls_token, "[CLS]")
        self.assertEqual(tok.mask_token, "[MASK]")
        self.assertIn("[EXTRA]", tok.all_special_tokens)
        ids = tok.encode("[SEP] [EXTRA]", add_special_tokens=False)
        self.assertEqual(ids, [tok.sep_token_id, tok.convert_tokens_to_ids("[EXTRA]")])

    def test_loop_form_renders_all_roles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_checkpoint(
                Path(tmp) / "ckpt",
                template=LOOP_FORM,
                config={"bos_token": "[B]", "eos_token": "[E]", "sep_token": "[S]"},
            )
            tok = _build_primary_tokenizer(root)
            out = tok.apply_chat_template(
                [{"role": "user", "content": "hello"}], tokenize=False, add_generation_prompt=False
            )
        self.assertIn("<[B]><[E]><[S]>", out)

    def test_empty_string_bos_is_defined(self):
        """BH17-30: an empty-string special is a declaration, not an absence."""
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_checkpoint(
                Path(tmp) / "ckpt",
                template="{{ bos_token }}X{% for m in messages %}{{ m.content }}{% endfor %}",
                config={"bos_token": ""},
            )
            tok = _build_primary_tokenizer(root)
            self.assertEqual(tok.bos_token, "")
            out = tok.apply_chat_template(
                [{"role": "user", "content": "hello"}], tokenize=False, add_generation_prompt=False
            )
        self.assertTrue(out.startswith("X"))


class StandaloneTemplateTests(unittest.TestCase):
    """BH17-31: chat_template.jinja is a template declaration."""

    def test_firewall_scans_jinja_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_checkpoint(Path(tmp) / "ckpt", jinja=CONCAT)
            out = template_firewall(root)
        self.assertEqual(out["status"], "allowed")

    def test_probe_uses_jinja_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_checkpoint(
                Path(tmp) / "ckpt", jinja=CONCAT, config={"bos_token": "[B]", "eos_token": "[E]"}
            )
            section = template_probe_section(root)
        self.assertEqual(section["status"], "ok")
        self.assertEqual(section["counts"]["clean"], 8)


class FailClosedTests(unittest.TestCase):
    """BH17-27: present-but-invalid config fails closed everywhere."""

    def test_broken_config_json_fails_deep_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_checkpoint(Path(tmp) / "ckpt")
            (root / "tokenizer_config.json").write_text("{broken", encoding="utf-8")
            with self.assertRaises(ValueError):
                _build_primary_tokenizer(root)

    def test_list_eos_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_checkpoint(Path(tmp) / "ckpt", config={"eos_token": ["[E]"]})
            with self.assertRaises(ValueError):
                _build_primary_tokenizer(root)

    def test_missing_config_still_loads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_checkpoint(Path(tmp) / "ckpt")
            tok = _build_primary_tokenizer(root)
        self.assertIsNone(tok.eos_token)


class EosUnionTests(unittest.TestCase):
    """BH17-28: EOS resolution unions every declaration surface."""

    def test_classify_accepts_id_set(self):
        from model_protocol_lab.experiments_core import classify_observation

        obs = {
            "exact_match": False,
            "boundary_found": False,
            "status": "completed",
            "output_ids": [7, 24],
        }
        self.assertEqual(classify_observation(obs, (19, 24)), "eos-without-boundary")
        self.assertEqual(classify_observation(obs, 19), "no-boundary-in-N")


class PrecedenceAndShapeTests(unittest.TestCase):
    """BH17-21/27/31: declaration precedence and invalid shapes."""

    def test_map_wins_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_checkpoint(
                Path(tmp) / "ckpt",
                config={"eos_token": "[CFG]", "bos_token": "[CB]"},
                special_map={"eos_token": "[MAP]"},
            )
            tok = _build_primary_tokenizer(root)
        self.assertEqual(tok.eos_token, "[MAP]")
        self.assertEqual(tok.bos_token, "[CB]")

    def test_dict_form_map_accepted_config_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_checkpoint(
                Path(tmp) / "ckpt",
                special_map={"eos_token": {"content": "[EOS]", "special": True}},
            )
            tok = _build_primary_tokenizer(root)
            self.assertEqual(tok.eos_token, "[EOS]")
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_checkpoint(Path(tmp) / "ckpt", config={"eos_token": {"content": "[EOS]"}})
            with self.assertRaises(ValueError) as ctx:
                _build_primary_tokenizer(root)
        self.assertEqual(str(ctx.exception), "special_tokens_unplumbable")

    def test_duplicate_config_keys_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_checkpoint(Path(tmp) / "ckpt")
            (root / "tokenizer_config.json").write_text(
                '{"eos_token": "[A]", "eos_token": "[B]"}', encoding="utf-8"
            )
            with self.assertRaises(ValueError) as ctx:
                _build_primary_tokenizer(root)
        self.assertEqual(str(ctx.exception), "tokenizer_config_unreadable")

    def test_jinja_wins_over_config_template(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_checkpoint(
                Path(tmp) / "ckpt",
                template="CFG{% for m in messages %}{{ m.content }}{% endfor %}",
                jinja="FILE{% for m in messages %}{{ m.content }}{% endfor %}",
            )
            tok = _build_primary_tokenizer(root)
            out = tok.apply_chat_template(
                [{"role": "user", "content": "hello"}], tokenize=False, add_generation_prompt=False
            )
        self.assertTrue(out.startswith("FILE"))


class SubstitutionFormTests(unittest.TestCase):
    """BH17-32: substitution asserted per special and template form."""

    def _render(self, template: str, config: dict) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_checkpoint(Path(tmp) / "ckpt", template=template, config=config)
            tok = _build_primary_tokenizer(root)
            return tok.apply_chat_template(
                [{"role": "user", "content": "hello"}], tokenize=False, add_generation_prompt=False
            )

    def test_default_form_substitutes_pad(self):
        out = self._render(DEFAULT_FORM, {"pad_token": "[PAD]"})
        self.assertTrue(out.startswith("[PAD]"))

    def test_defined_form_substitutes_unk(self):
        out = self._render(
            "{% if unk_token is defined %}U={{ unk_token }}{% else %}NOUN{% endif %}"
            "{% for m in messages %}{{ m.content }}{% endfor %}",
            {"unk_token": "[U]"},
        )
        self.assertIn("U=[U]", out)

    def test_concat_substitutes_cls_and_mask(self):
        out = self._render(
            "{{ cls_token }}{{ mask_token }}{% for m in messages %}{{ m.content }}{% endfor %}",
            {"cls_token": "[C]", "mask_token": "[M]"},
        )
        self.assertTrue(out.startswith("[C][M]"))


class ServingParityTests(unittest.TestCase):
    """BH17-29: config-only specials receive serving-identical ids."""

    def test_fresh_id_assignment_matches_serving(self):
        from transformers import AutoTokenizer

        with tempfile.TemporaryDirectory() as tmp:
            root = _write_checkpoint(
                Path(tmp) / "ckpt",
                config={
                    "bos_token": "[BOS]",
                    "eos_token": "[EOS]",
                    "sep_token": "[SEP]",
                    "pad_token": "[PAD]",
                    "extra_special_tokens": ["[EXTRA]"],
                },
            )
            serving = AutoTokenizer.from_pretrained(
                str(root), local_files_only=True, trust_remote_code=False
            )
            lab = _build_primary_tokenizer(root)
        self.assertEqual(sorted(lab.all_special_ids), sorted(serving.all_special_ids))
        for attr in ("bos_token", "eos_token", "sep_token", "pad_token"):
            self.assertEqual(getattr(lab, attr), getattr(serving, attr), attr)
            self.assertEqual(getattr(lab, attr + "_id"), getattr(serving, attr + "_id"), attr)
        text = "[BOS] hello [SEP] [EXTRA]"
        self.assertEqual(
            lab.encode(text, add_special_tokens=False),
            serving.encode(text, add_special_tokens=False),
        )


class ConformanceAndPortabilityTests(unittest.TestCase):
    """BH17-21/26: conformance and portability see declared specials."""

    def test_conformance_renders_map_only_specials(self):
        fmts = candidates("chatml")
        cases = (
            Fixture(
                id="f1",
                messages=(Message(role="user", content="hello"),),
                expected="hello",
                group="g",
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_checkpoint(
                Path(tmp) / "ckpt",
                template=CONDITIONAL,
                special_map={"eos_token": "[EOS]"},
            )
            out = template_conformance(root, fmts[:1], cases)
        self.assertEqual(out["status"], "ok")

    def test_portability_registers_config_only_special(self):
        from model_protocol_lab.doctor import portability_matrix

        with tempfile.TemporaryDirectory() as tmp:
            root = _write_checkpoint(Path(tmp) / "ckpt", config={"eos_token": "<|endoftext|>"})
            out = portability_matrix(root)
        self.assertEqual(out["status"], "ok")


class EosUnionExtendedTests(unittest.TestCase):
    """BH17-28: multi-EOS stop emulation and report verification."""

    def test_emulate_fires_on_any_declared_eos(self):
        from model_protocol_lab.backends import emulate_eos_stop

        outcome = emulate_eos_stop((5, 24, 7), (19, 24))
        self.assertTrue(outcome.fired)
        self.assertEqual(outcome.truncated_ids, (5,))
        single = emulate_eos_stop((5, 24, 7), 19)
        self.assertFalse(single.fired)

    def test_verify_rejects_forged_eos_set(self):
        from model_protocol_lab.verify import _check_schema

        checks: list = []
        data = {
            "schema_version": 1,
            "decision": "no_candidate",
            "search": [],
            "selected_candidate": None,
            "max_new_tokens": 8,
            "boundary_token_ids": [1],
            "failure_taxonomy": {},
            "eos_token_id": 19,
            "eos_token_ids": [24],
        }
        self.assertIsNone(_check_schema(data, checks))
        data["eos_token_ids"] = [19, 24]
        checks = []
        self.assertIsNotNone(_check_schema(data, checks))


class WorkerOversizeTests(unittest.TestCase):
    """Wave-17 lead: oversize renders keep their own code."""

    def test_oversize_reply_maps_to_render_oversize(self):
        from unittest import mock

        from model_protocol_lab.render_worker import RenderFailed, RenderSession

        session = RenderSession("tokenizer.json", "t", None)
        with (
            mock.patch.object(RenderSession, "_request", return_value={"status": "oversize"}),
            self.assertRaises(RenderFailed) as ctx,
        ):
            session.render([{"role": "user", "content": "x"}])
        self.assertEqual(str(ctx.exception), "render_oversize")


class DeclarationShapeBranchTests(unittest.TestCase):
    """Invalid declaration shapes fail closed with the fixed code."""

    def test_helper_rejects_invalid_shapes(self):
        from model_protocol_lab.render_worker import declared_specials_from_docs

        bad_docs = [
            ({"extra_special_tokens": "not-a-list"}, None),
            ({"extra_special_tokens": [""]}, None),
            ({"extra_special_tokens": [7]}, None),
            (None, {"additional_special_tokens": [{}]}),
            ({"eos_token": 7}, None),
            (None, {"eos_token": ["[E]"]}),
        ]
        for config_doc, map_doc in bad_docs:
            with self.subTest(config=config_doc, map=map_doc):
                with self.assertRaises(ValueError) as ctx:
                    declared_specials_from_docs(config_doc, map_doc)
                self.assertEqual(str(ctx.exception), "special_tokens_unplumbable")

    def test_map_null_role_overrides_config(self):
        # BH18-1 correction: serving lets a null map role override
        # the config declaration (the pre-fix fallback rendered an
        # eos serving never produces), and a surviving extra list
        # drops the map additional list.
        from model_protocol_lab.render_worker import declared_specials_from_docs

        declared = declared_specials_from_docs(
            {"eos_token": "[CFG]", "extra_special_tokens": ["[X]"]},
            {"eos_token": None, "additional_special_tokens": ["[X]", "[Y]"]},
        )
        self.assertIsNone(declared.roles["eos_token"])
        self.assertEqual(declared.extra, ["[X]"])

    def test_plumb_post_condition_verified(self):
        from model_protocol_lab.render_worker import (
            DeclaredSpecials,
            plumb_declared_specials,
        )

        class Stubborn:
            def __init__(self):
                self.all_special_tokens = []

            def add_special_tokens(self, _registration):
                return 0

            def __setattr__(self, name, value):
                if name == "eos_token":
                    object.__setattr__(self, name, "[OTHER]")
                else:
                    object.__setattr__(self, name, value)

        with self.assertRaises(ValueError) as ctx:
            plumb_declared_specials(
                Stubborn(),
                DeclaredSpecials(
                    roles={"eos_token": "[EOS]"},
                    extra=[],
                    model_specific=[],
                    added_tokens=[],
                ),
            )
        self.assertEqual(str(ctx.exception), "special_tokens_unplumbable")

        class NoExtra:
            def __init__(self):
                self.all_special_tokens = []

            def add_special_tokens(self, _registration):
                return 0

        with self.assertRaises(ValueError) as ctx:
            plumb_declared_specials(
                NoExtra(),
                DeclaredSpecials(roles={}, extra=["[EXTRA]"], model_specific=[], added_tokens=[]),
            )
        self.assertEqual(str(ctx.exception), "special_tokens_unplumbable")

    def test_jinja_unreadable_and_too_large(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_checkpoint(Path(tmp) / "ckpt")
            (root / "chat_template.jinja").write_bytes(b"\xff\xfe invalid")
            out = template_firewall(root)
        self.assertEqual(out["status"], "unavailable")
        self.assertEqual(out["detail"], "chat_template_unreadable")
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_checkpoint(Path(tmp) / "ckpt", jinja="x" * 1_000_001)
            out = template_firewall(root)
        self.assertEqual(out["status"], "unavailable")
        self.assertEqual(out["detail"], "chat_template_too_large")

    def test_firewall_broken_config_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_checkpoint(Path(tmp) / "ckpt")
            (root / "tokenizer_config.json").write_text("{broken", encoding="utf-8")
            out = template_firewall(root)
        self.assertEqual(out["status"], "unavailable")
        self.assertEqual(out["detail"], "tokenizer_config_unreadable")

    def test_blank_jinja_is_verbatim_not_config_fallback(self):
        # BH18-1 correction: serving renders a whitespace
        # chat_template.jinja verbatim; the pre-fix fallback
        # rendered the config template serving never produces.
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_checkpoint(
                Path(tmp) / "ckpt",
                template="CFG{% for m in messages %}{{ m.content }}{% endfor %}",
                jinja="   ",
            )
            tok = _build_primary_tokenizer(root)
            out = tok.apply_chat_template(
                [{"role": "user", "content": "hello"}], tokenize=False, add_generation_prompt=False
            )
        self.assertEqual(out, "   ")

    def test_symlinked_config_fails_closed(self):
        import os

        with tempfile.TemporaryDirectory() as tmp:
            root = _write_checkpoint(Path(tmp) / "ckpt")
            target = Path(tmp) / "elsewhere.json"
            target.write_text('{"eos_token": "[E]"}', encoding="utf-8")
            os.symlink(target, root / "tokenizer_config.json")
            with self.assertRaises(ValueError) as ctx:
                _build_primary_tokenizer(root)
        self.assertEqual(str(ctx.exception), "tokenizer_config_unreadable")

    def test_first_position_accepts_id_set(self):
        from model_protocol_lab.stopcause import first_position

        self.assertEqual(first_position((5, 24, 7), (19, 24)), 1)
        self.assertIsNone(first_position((5, 7), (19, 24)))
        with self.assertRaises(ValueError):
            first_position((5, 7), 5.5)
        with self.assertRaises(ValueError):
            first_position((5, 7), (19, -1))

    def test_non_dict_documents_rejected(self):
        from model_protocol_lab.render_worker import declared_specials_from_docs

        for config_doc, map_doc in (([], None), (None, "x"), (7, {})):
            with self.subTest(config=config_doc, map=map_doc):
                with self.assertRaises(ValueError) as ctx:
                    declared_specials_from_docs(config_doc, map_doc)
                self.assertEqual(str(ctx.exception), "special_tokens_unplumbable")

    def test_declared_special_single_document_accessor(self):
        from model_protocol_lab.doctor import _declared_special

        self.assertEqual(_declared_special({"eos_token": "[E]"}, "eos_token"), "[E]")
        self.assertEqual(_declared_special({"eos_token": ""}, "eos_token"), "")
        self.assertIsNone(_declared_special({"eos_token": {"content": "[E]"}}, "eos_token"))
        self.assertIsNone(_declared_special({}, "eos_token"))

    def test_symlinked_jinja_unreadable(self):
        import os

        with tempfile.TemporaryDirectory() as tmp:
            root = _write_checkpoint(Path(tmp) / "ckpt")
            target = Path(tmp) / "elsewhere.jinja"
            target.write_text("{{ 'x' }}", encoding="utf-8")
            os.symlink(target, root / "chat_template.jinja")
            out = template_firewall(root)
        self.assertEqual(out["status"], "unavailable")
        self.assertEqual(out["detail"], "chat_template_unreadable")

    def test_build_primary_tokenizer_jinja_failure_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_checkpoint(Path(tmp) / "ckpt")
            (root / "chat_template.jinja").write_bytes(b"\xff\xfe invalid")
            with self.assertRaises(ValueError) as ctx:
                _build_primary_tokenizer(root)
        self.assertEqual(str(ctx.exception), "chat_template_unreadable")

    def test_init_worker_malformed_frame_rejected(self):
        from model_protocol_lab.render_worker import _init_worker

        with tempfile.TemporaryDirectory() as tmp:
            root = _write_checkpoint(Path(tmp) / "ckpt")
            base = {
                "tokenizer_file": str(root / "tokenizer.json"),
                "template": "{{ 'x' }}",
            }
            tokenizer, reply = _init_worker({**base, "eos_token": 7})
            self.assertIsNone(tokenizer)
            self.assertEqual(reply, {"status": "init_error", "code": "tokenizer_load_failed"})
            tokenizer, reply = _init_worker({**base, "extra_special_tokens": "x"})
            self.assertIsNone(tokenizer)
            self.assertEqual(reply, {"status": "init_error", "code": "tokenizer_load_failed"})

    def test_eos_primary_edges(self):
        from model_protocol_lab.experiments_core import _eos_id_set, _eos_primary

        self.assertIsNone(_eos_primary(None))
        self.assertIsNone(_eos_primary((None, "x")))
        self.assertEqual(_eos_primary((None, 7)), 7)
        self.assertEqual(_eos_id_set(True), frozenset())
        self.assertEqual(_eos_id_set((3, True, 5)), frozenset((3, 5)))


if __name__ == "__main__":
    unittest.main()
