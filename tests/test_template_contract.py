"""Target-template artifact admission and installed-runtime parity checks."""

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
