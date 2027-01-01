"""Wave-29 wiring regressions (BH29-20).

BH29-20: a malformed workflow crashed ``_load_docs`` (the hunt's
``workflow_truncated`` plant raised ``yaml.parser.ParserError`` out
of ``yaml.safe_load``) instead of producing a named violation.
BH28-23 had already made the raw layer total over the same bytes;
the Layer A loader was the unswept sibling. ``_load_docs`` is now
total: unreadable bytes, YAML syntax errors, strict-YAML problems
(duplicate keys, anchors/aliases, merge keys, scalar spellings),
and non-mapping documents each become a named
``<file>: malformed workflow: <detail>`` violation through
``layer_a_violations``, and one malformed file never drops its
siblings. Valid workflows parse exactly as before (green controls
below; the wiring golden does not move).

Named mutants these plants kill: restore the raising read/parse,
ignore strict-YAML problems (duplicate keys parse clean again),
return non-mapping documents unwrapped, drop the Layer A malformed
branch, and skip/swallow a malformed file instead of naming it.
"""

from __future__ import annotations

import pathlib
import shutil
import tempfile
import unittest

from tests.test_wave21_wiring_pins import ROOT, _load_docs, layer_a_violations


def _root_with(data: bytes, name: str = "ci.yml") -> tempfile.TemporaryDirectory[str]:
    tmp = tempfile.TemporaryDirectory()
    workflows = pathlib.Path(tmp.name) / ".github/workflows"
    workflows.mkdir(parents=True)
    (workflows / name).write_bytes(data)
    return tmp


class MalformedWorkflowTests(unittest.TestCase):
    """BH29-20: malformed workflow YAML is a named violation."""

    def test_malformed_shapes_named_never_raise(self) -> None:
        cases = [
            # Syntax error: the hunt's workflow_truncated plant.
            (b"name: [unclosed CI\n", "ci.yml: malformed workflow: yaml-error:ParserError"),
            (b"name:\n\tjobs: {}\n", "ci.yml: malformed workflow: yaml-error:ScannerError"),
            (
                b"---\nname: a\n---\nname: b\n",
                "ci.yml: malformed workflow: yaml-error:ComposerError",
            ),
            # Binary / invalid UTF-8 / NUL bytes.
            (
                b"\xff\xfe\x00\x01binary",
                "ci.yml: malformed workflow: unreadable:UnicodeDecodeError",
            ),
            (b"name: \xc3\x28\n", "ci.yml: malformed workflow: unreadable:UnicodeDecodeError"),
            (b"name: x\x00y\n", "ci.yml: malformed workflow: yaml-error:ReaderError"),
            # Duplicate keys: safe_load silently keeps the last value,
            # so only the strict pass can name these.
            (
                b"name: a\nname: b\n",
                "ci.yml: malformed workflow: duplicate-key:('str', 'name')",
            ),
            (
                b"jobs:\n  a: {x: 1, x: 2}\n",
                "ci.yml: malformed workflow: duplicate-key:('str', 'x')",
            ),
            # Anchors/aliases: parse clean, refused by the strict pass.
            (
                b"name: &a x\nother: *a\n",
                "ci.yml: malformed workflow: anchor:a, alias:a",
            ),
            # Non-mapping top levels.
            (b"- a\n- b\n", "ci.yml: malformed workflow: not a mapping:list"),
            (b"hello\n", "ci.yml: malformed workflow: not a mapping:str"),
            (b"42\n", "ci.yml: malformed workflow: not a mapping:int"),
            (b"", "ci.yml: malformed workflow: not a mapping:NoneType"),
        ]
        for data, expected in cases:
            with self.subTest(expected=expected), _root_with(data) as tmp:
                docs = _load_docs(pathlib.Path(tmp))
                self.assertEqual(sorted(docs), ["ci.yml"])
                self.assertIn(expected, layer_a_violations(docs))

    def test_missing_workflows_dir_named_never_raise(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            docs = _load_docs(pathlib.Path(tmp))
            self.assertIn(
                ".github/workflows: malformed workflow: unreadable:FileNotFoundError",
                layer_a_violations(docs),
            )

    def test_one_malformed_file_does_not_drop_siblings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            shutil.copytree(ROOT / ".github/workflows", root / ".github/workflows")
            (root / ".github/workflows/ci.yml").write_bytes(b"name: [unclosed CI\n")
            docs = _load_docs(root)
            self.assertEqual(len(docs), 13)
            self.assertIsInstance(docs["docs.yml"], dict)
            malformed = [v for v in layer_a_violations(docs) if "malformed workflow" in v]
            self.assertEqual(malformed, ["ci.yml: malformed workflow: yaml-error:ParserError"])

    def test_valid_workflows_unchanged_green_control(self) -> None:
        docs = _load_docs(ROOT)
        self.assertEqual(len(docs), 13)
        self.assertTrue(all(isinstance(doc, dict) for doc in docs.values()))
        self.assertEqual(layer_a_violations(docs), [])
        with _root_with(b"name: x\njobs: {}\n") as tmp:
            planted = _load_docs(pathlib.Path(tmp))
            self.assertEqual(planted, {"ci.yml": {"name": "x", "jobs": {}}})
            self.assertFalse(any("malformed workflow" in v for v in layer_a_violations(planted)))

    def test_manually_built_non_mapping_still_named(self) -> None:
        self.assertIn("ci.yml: not a mapping", layer_a_violations({"ci.yml": ["a"]}))


if __name__ == "__main__":
    unittest.main()
