"""Target-template artifact admission and installed-runtime parity checks.

Spec: ``model_protocol_lab/template_contract.py`` -- a contract
is admitted only when its schema version, format, tokenizer
digest, EOS, and runtime versions recompute exactly
(``_load_contract``), and an export/verify succeeds only when
the target tokenizer renders every case byte- and token-
identically to the lab format (``_prove_prompt_pairs``).
Every refusal carries one fixed ``template_*`` code; the CLI
prints it and returns 1. Expected template bytes in
``ContractTests`` are derived from the Format fields by hand,
never transcribed from producer output.
"""

from __future__ import annotations

import importlib.util
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from model_protocol_lab.cli import main
from model_protocol_lab.core import Format
from model_protocol_lab.template_contract import (
    _contract,
    _load_contract,
    _write_contract,
    render_template,
)


class ContractTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "template.json"
        self.fmt = Format("literal", "🙂", "{{user}}", '"assistant"', "\r\n", True, "", " β ", "")
        self.versions = {"transformers": "5", "tokenizers": "0.23", "jinja2": "3"}
        self.data = _contract(self.fmt, 7, "a" * 64, self.versions)

    def test_explicit_empty_overrides_survive_the_serialized_contract(self) -> None:
        _write_contract(self.path, self.data)
        fmt, data = _load_contract(self.path)
        self.assertEqual(fmt, self.fmt)
        self.assertEqual(data, self.data)
        self.assertEqual(data["chat_template"], render_template(fmt))

    def test_rendered_template_matches_the_spec_literal(self) -> None:
        """The Jinja source is pinned as a literal derived from
        the Format fields, not from the producer (lane F F1):
        comparing producer output to producer output cannot
        catch a swapped prefix. Derivation: bos literal first;
        repeat_bos re-emits it before non-first turns and the
        suffix; the user branch carries user_prefix, content,
        and the empty user_turn_end override; the assistant
        branch carries assistant_prefix, content, and the
        " β " assistant_turn_end; the trailing suffix is the
        empty open_suffix override."""
        expected = (
            "{% if not add_generation_prompt or not messages or messages[-1].role != 'user' %}"
            "{{ raise_exception('An open assistant prompt must follow a user turn') }}"
            "{% endif %}"
            '{{ "🙂" }}'
            "{% for message in messages %}"
            "{% if message.role != ('user' if loop.index0 is even else 'assistant') "
            "or message.content is not string %}"
            "{{ raise_exception('User and assistant text turns must alternate') }}"
            "{% endif %}"
            "{% if not loop.first %}"
            '{{ "🙂" }}'
            "{% endif %}"
            "{% if message.role == 'user' %}"
            '{{ "{{user}}" }}'
            "{{ message.content }}"
            '{{ "" }}'
            "{% else %}"
            '{{ "\\"assistant\\"" }}'
            "{{ message.content }}"
            '{{ " β " }}'
            "{% endif %}{% endfor %}"
            '{{ "🙂" }}'
            '{{ "" }}'
        )
        self.assertEqual(render_template(self.fmt), expected)
        self.assertEqual(self.data["chat_template"], expected)

    def test_rejects_an_unsupported_version_and_modified_generated_template(self) -> None:
        for field, value, reason in (
            ("schema_version", 2, "template_schema_version_unsupported"),
            ("schema_version", True, "template_schema_version_unsupported"),
            ("chat_template", "{{ unverified }}", "template_contract_inconsistent"),
            ("eos_token_id", [7], "template_scalar_eos_required"),
            ("eos_token_id", True, "template_scalar_eos_required"),
            ("tokenizer_sha256", "", "template_tokenizer_digest_invalid"),
            ("runtime_versions", {"transformers": "5"}, "template_runtime_versions_invalid"),
        ):
            with self.subTest(field=field, value=value):
                self.path.write_text(json.dumps({**self.data, field: value}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, reason):
                    _load_contract(self.path)

    def test_existing_output_bytes_are_preserved(self) -> None:
        self.path.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            _write_contract(self.path, self.data)
        self.assertEqual(self.path.read_bytes(), b"existing")

    def test_output_is_removed_when_the_writer_fails_before_open(self) -> None:
        with (
            mock.patch("model_protocol_lab.template_contract.os.fdopen", side_effect=OSError),
            self.assertRaises(OSError),
        ):
            _write_contract(self.path, self.data)
        self.assertFalse(self.path.exists())


class ErrorPathTests(unittest.TestCase):
    """Every fixed diagnostic in the admission cluster, driven by
    execution (movement test-integrity audit: the 132-215 error
    paths were the thinnest new-module coverage). Spec: each
    ``_ContractError`` code names exactly one refusal in
    template_contract.py; run_template prints it and returns 1."""

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.fmt = Format("literal", "🙂", "{{user}}", '"assistant"', "\r\n", True, "", " β ", "")
        self.versions = {"transformers": "5", "tokenizers": "0.23", "jinja2": "3"}
        self.data = _contract(self.fmt, 7, "a" * 64, self.versions)

    def _checkpoint(self, *, eos: int = 7, dropout: object = None) -> Path:
        (self.root / "tokenizer.json").write_text(
            json.dumps({"model": {"type": "WordLevel", "dropout": dropout}}),
            encoding="utf-8",
        )
        (self.root / "config.json").write_text(
            json.dumps({"model_type": "llama", "eos_token_id": eos}), encoding="utf-8"
        )
        return self.root

    def test_missing_runtime_is_named(self) -> None:
        from importlib import metadata

        from model_protocol_lab.template_contract import _target_versions

        with (
            mock.patch.object(
                metadata, "version", side_effect=metadata.PackageNotFoundError("transformers")
            ),
            self.assertRaisesRegex(ValueError, "template_runtime_not_installed"),
        ):
            _target_versions()

    def test_symlinked_contract_is_refused(self) -> None:
        real = self.root / "real.json"
        real.write_text(json.dumps(self.data), encoding="utf-8")
        link = self.root / "link.json"
        link.symlink_to(real)
        with self.assertRaisesRegex(ValueError, "template_contract_symlink"):
            _load_contract(link)

    def test_non_dict_and_malformed_format_are_refused(self) -> None:
        path = self.root / "c.json"
        for fmt_value in ("chatml", {"name": "x", "bogus_field": 1}, {"name": 3}):
            with self.subTest(fmt=fmt_value):
                path.write_text(json.dumps({**self.data, "format": fmt_value}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "template_format_invalid"):
                    _load_contract(path)

    def test_oversized_contract_is_refused_before_writing(self) -> None:
        huge = {**self.data, "chat_template": "x" * (300 * 1024)}
        with self.assertRaisesRegex(ValueError, "template_contract_too_large"):
            _write_contract(self.root / "big.json", huge)
        self.assertFalse((self.root / "big.json").exists())

    def test_generation_config_eos_disagreement_is_refused(self) -> None:
        from model_protocol_lab.template_contract import _scalar_checkpoint_eos

        self._checkpoint(eos=7)
        (self.root / "generation_config.json").write_text(
            json.dumps({"eos_token_id": 9}), encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "template_inconsistent_checkpoint_eos"):
            _scalar_checkpoint_eos(self.root, True)
        (self.root / "generation_config.json").write_text(
            json.dumps({"eos_token_id": [7]}), encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "template_inconsistent_checkpoint_eos"):
            _scalar_checkpoint_eos(self.root, True)
        (self.root / "generation_config.json").write_text(
            json.dumps({"eos_token_id": 7}), encoding="utf-8"
        )
        self.assertEqual(_scalar_checkpoint_eos(self.root, True), 7)

    def test_prompt_and_token_mismatches_are_named_per_case(self) -> None:
        from model_protocol_lab.core import Message
        from model_protocol_lab.template_contract import _prove_prompt_pairs

        cases = ((Message("user", "hi"),),)

        class WrongText:
            def apply_chat_template(self, conversation, tokenize, **options):
                return "not the prompt"

            def encode(self, text, add_special_tokens=False):
                return [1]

        with self.assertRaisesRegex(ValueError, "template_prompt_mismatch_case_1"):
            _prove_prompt_pairs(self.fmt, self.data, WrongText(), cases)

        expected = self.fmt.render(cases[0])

        class WrongIds:
            def apply_chat_template(self, conversation, tokenize, **options):
                return expected if not tokenize else [9, 9]

            def encode(self, text, add_special_tokens=False):
                return [1]

        with self.assertRaisesRegex(ValueError, "template_token_ids_mismatch_case_1"):
            _prove_prompt_pairs(self.fmt, self.data, WrongIds(), cases)

        class NonIntIds(WrongIds):
            def apply_chat_template(self, conversation, tokenize, **options):
                return expected if not tokenize else [True]

        with self.assertRaisesRegex(ValueError, "template_token_ids_mismatch_case_1"):
            _prove_prompt_pairs(self.fmt, self.data, NonIntIds(), cases)

    def test_export_boundary_and_checkpoint_eos_mismatch(self) -> None:
        from model_protocol_lab.template_contract import _validate

        self._checkpoint(eos=7)
        with mock.patch(
            "model_protocol_lab.template_contract._target_versions",
            return_value=self.versions,
        ):
            with self.assertRaisesRegex(ValueError, "template_checkpoint_eos_mismatch"):
                _validate(self.fmt, None, self.root, (), boundary_id=8)
            with self.assertRaisesRegex(ValueError, "template_checkpoint_eos_mismatch"):
                _validate(self.fmt, {**self.data, "eos_token_id": 9}, self.root, ())

    def test_dropout_tokenizer_is_refused(self) -> None:
        from model_protocol_lab.template_contract import _validate

        self._checkpoint(eos=7, dropout=0.1)
        with (
            mock.patch(
                "model_protocol_lab.template_contract._target_versions",
                return_value=self.versions,
            ),
            self.assertRaisesRegex(ValueError, "template_deterministic_tokenizer_required"),
        ):
            _validate(self.fmt, None, self.root, (), boundary_id=7)

    def test_eos_outside_tokenizer_and_render_failure_and_mid_run_change(self) -> None:
        from jinja2 import TemplateError

        from model_protocol_lab import template_contract as tc

        self._checkpoint(eos=7)
        small = mock.Mock()
        small.__len__ = mock.Mock(return_value=3)
        with (
            mock.patch.object(tc, "_target_versions", return_value=self.versions),
            mock.patch.object(tc, "_build_primary_tokenizer", return_value=small),
            self.assertRaisesRegex(ValueError, "template_eos_outside_tokenizer"),
        ):
            tc._validate(self.fmt, None, self.root, (), boundary_id=7)

        big = mock.Mock()
        big.__len__ = mock.Mock(return_value=100)
        with (
            mock.patch.object(tc, "_target_versions", return_value=self.versions),
            mock.patch.object(tc, "_build_primary_tokenizer", return_value=big),
            mock.patch.object(tc, "_prove_prompt_pairs", side_effect=TemplateError("boom")),
            self.assertRaisesRegex(ValueError, "template_target_render_failed"),
        ):
            tc._validate(self.fmt, None, self.root, (), boundary_id=7)

        def appear_mid_run(root, filenames, fingerprints):
            (root / "generation_config.json").write_text("{}", encoding="utf-8")

        with (
            mock.patch.object(tc, "_target_versions", return_value=self.versions),
            mock.patch.object(tc, "_build_primary_tokenizer", return_value=big),
            mock.patch.object(tc, "_prove_prompt_pairs", return_value=None),
            mock.patch.object(tc, "_verify_manifest_fingerprints", side_effect=appear_mid_run),
            self.assertRaisesRegex(ValueError, "template_checkpoint_changed"),
        ):
            tc._validate(self.fmt, None, self.root, (), boundary_id=7)

    def test_verify_digest_mismatch_is_named(self) -> None:
        from model_protocol_lab.template_contract import _validate

        self._checkpoint(eos=7)
        with (
            mock.patch(
                "model_protocol_lab.template_contract._target_versions",
                return_value=self.versions,
            ),
            self.assertRaisesRegex(ValueError, "template_tokenizer_digest_mismatch"),
        ):
            _validate(self.fmt, self.data, self.root, ())

    def test_missing_checkpoint_and_dataset_paths_fail_closed(self) -> None:
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(
                [
                    "template",
                    "export",
                    "--family",
                    "chatml",
                    "--boundary-id",
                    "1",
                    "--output",
                    str(self.root / "out.json"),
                    "--model",
                    str(self.root / "absent"),
                ]
            )
        self.assertEqual(code, 1)
        self.assertIn("local input, output or tokenizer runtime failed", stderr.getvalue())

        dataset = self.root / "fixtures.json"
        dataset.write_text(
            json.dumps(
                {
                    "search": [
                        {
                            "id": "s1",
                            "group": "g-search",
                            "messages": [{"role": "user", "content": "q"}],
                            "expected": "a",
                        }
                    ],
                    "held_out": [
                        {
                            "id": "h1",
                            "group": "g-held",
                            "messages": [{"role": "user", "content": "q2"}],
                            "expected": "a2",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        self._checkpoint(eos=1)
        with (
            mock.patch(
                "model_protocol_lab.template_contract._target_versions",
                return_value=self.versions,
            ),
            mock.patch(
                "model_protocol_lab.template_contract._build_primary_tokenizer",
                return_value=mock.Mock(__len__=mock.Mock(return_value=100)),
            ),
            mock.patch(
                "model_protocol_lab.template_contract._prove_prompt_pairs",
                return_value=None,
            ),
        ):
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(
                    [
                        "template",
                        "export",
                        "--family",
                        "chatml",
                        "--boundary-id",
                        "1",
                        "--dataset",
                        str(dataset),
                        "--output",
                        str(self.root / "out.json"),
                        "--model",
                        str(self.root),
                    ]
                )
        self.assertEqual(code, 0, stderr.getvalue())
        result = json.loads(stdout.getvalue())
        # 3 golden cases + 1 search + 1 held-out fixture.
        self.assertEqual(result["prompt_bytes_matched"], 5)
        self.assertTrue((self.root / "out.json").exists())

    def test_generation_config_present_validates_and_returns(self) -> None:
        from model_protocol_lab import template_contract as tc

        self._checkpoint(eos=7)
        (self.root / "generation_config.json").write_text(
            json.dumps({"eos_token_id": 7}), encoding="utf-8"
        )
        big = mock.Mock()
        big.__len__ = mock.Mock(return_value=100)
        with (
            mock.patch.object(tc, "_target_versions", return_value=self.versions),
            mock.patch.object(tc, "_build_primary_tokenizer", return_value=big),
            mock.patch.object(tc, "_prove_prompt_pairs", return_value=None),
        ):
            data, result = tc._validate(self.fmt, None, self.root, (), boundary_id=7)
        self.assertEqual(data["eos_token_id"], 7)
        self.assertEqual(result["eos_token_id"], 7)
        self.assertEqual(result["prompt_bytes_matched"], 0)

    def test_unknown_candidate_is_named_by_the_cli(self) -> None:
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(
                [
                    "template",
                    "export",
                    "--family",
                    "chatml",
                    "--candidate",
                    "no-such-candidate",
                    "--boundary-id",
                    "1",
                    "--output",
                    str(self.root / "out.json"),
                    "--model",
                    str(self.root),
                ]
            )
        self.assertEqual(code, 1)
        self.assertIn("template_candidate_unknown", stderr.getvalue())
        self.assertFalse((self.root / "out.json").exists())


@unittest.skipUnless(
    all(
        importlib.util.find_spec(name) is not None
        for name in ("transformers", "tokenizers", "jinja2")
    ),
    "the target tokenizer runtime is optional",
)
class InstalledRuntimeTests(unittest.TestCase):
    def run_cli(self, args: list[str]) -> tuple[int, str, str]:
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(args)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_export_and_verify_round_trip_matches_the_target_tokenizer(self) -> None:
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace

        with TemporaryDirectory() as directory:
            root = Path(directory)
            tokenizer_path = root / "tokenizer.json"
            unknown = "[UNK]"
            tokenizer = Tokenizer(WordLevel({unknown: 0, "[EOS]": 1}, unk_token=unknown))
            tokenizer.pre_tokenizer = Whitespace()
            tokenizer.add_special_tokens(["[EOS]"])
            tokenizer.save(str(tokenizer_path))
            config = root / "config.json"
            config.write_text('{"model_type":"llama","eos_token_id":1}', encoding="utf-8")
            contract = root / "export.json"
            flags = ["--model", str(root)]
            export = [
                "template",
                "export",
                "--family",
                "chatml",
                "--boundary-id",
                "1",
                "--output",
                str(contract),
                *flags,
            ]
            verify = ["template", "verify", str(contract), *flags]
            first = self.run_cli(export)
            self.assertEqual(first[0], 0, first[2])
            result = json.loads(first[1])
            self.assertEqual(result["prompt_bytes_matched"], 3)
            self.assertEqual(result["input_token_ids_matched"], 3)
            self.assertEqual(self.run_cli(verify), first)
            self.assertNotIn(str(root), contract.read_text(encoding="utf-8"))

            original = contract.read_bytes()
            modified = json.loads(original)
            modified["runtime_versions"]["transformers"] = "different"
            contract.write_text(json.dumps(modified), encoding="utf-8")
            refused = self.run_cli(verify)
            self.assertEqual(refused[0], 1)
            self.assertIn("template_runtime_version_mismatch", refused[2])
            contract.write_bytes(original)

            config.write_text('{"model_type":"llama","eos_token_id":[1]}', encoding="utf-8")
            refused = self.run_cli(verify)
            self.assertEqual(refused[0], 1)
            self.assertIn("template_scalar_eos_required", refused[2])
            config.write_text('{"model_type":"llama","eos_token_id":1}', encoding="utf-8")
            with tokenizer_path.open("ab") as stream:
                stream.write(b"\n")
            refused = self.run_cli(verify)
            self.assertEqual(refused[0], 1)
            self.assertIn("template_tokenizer_digest_mismatch", refused[2])
