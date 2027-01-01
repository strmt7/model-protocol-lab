"""Diff-gate/canonical wave-23 plants (BH23-6/7/13/14/18/22/23/24).

TYPE_CHECKING proof respects class-scope lookup and dynamic
mutation, context signatures carry a guard fingerprint, literal
guards fold beyond bare constants, PEP 696 defaults are charged
and canonicalised, the local_ci census binds comments, call-free
lazy type syntax pays nothing, genuine ``while True: ... else:``
coverage is not an evidence error, and entry-proven semicolon
packing pays the candidate rate. Denominators exact; every plant
is paired with a control that must keep passing.
"""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests.test_wave21_wiring_pins import _argv_census, _canonical_ast
from tools import diff_coverage_gate

_BRANCHY = "if True:\n    A = 1\nelse:\n    A = 2\n"
Record = tuple[list[int], list[int], list[list[int]], list[list[int]]]


def _coverage(records: dict[str, Record]) -> bytes:
    files = {}
    totals = [0, 0, 0, 0]
    for path, (executed, missing, arcs_e, arcs_m) in records.items():
        files[path] = {
            "executed_lines": executed,
            "missing_lines": missing,
            "executed_branches": arcs_e,
            "missing_branches": arcs_m,
        }
        totals[0] += len(executed)
        totals[1] += len(executed) + len(missing)
        totals[2] += len(arcs_e)
        totals[3] += len(arcs_e) + len(arcs_m)
    return json.dumps(
        {
            "meta": {"branch_coverage": True},
            "files": files,
            "totals": {
                "covered_lines": totals[0],
                "num_statements": totals[1],
                "covered_branches": totals[2],
                "num_branches": totals[3],
            },
        }
    ).encode()


class Wave23PlantTests(unittest.TestCase):
    """Exact-denominator plants for the wave-23 diff-gate repairs."""

    def _evaluate(self, before, after, record, extra=None):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        repo = Path(directory.name)

        def git(*args):
            return subprocess.run(
                [shutil.which("git") or "git", "-C", str(repo), *args],
                check=True,
                capture_output=True,
                text=True,
                timeout=60,
            ).stdout

        def write(path, content):
            target = repo / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

        def commit():
            git("add", "-A")
            git("commit", "-qm", "c")
            return git("rev-parse", "HEAD").strip()

        git("init", "-q")
        git("config", "user.email", "gate@example.invalid")
        git("config", "user.name", "Gate Plant")
        write("model_protocol_lab/__init__.py", "")
        write("model_protocol_lab/branchy.py", _BRANCHY)
        write("model_protocol_lab/example.py", before)
        base = commit()
        records = {"model_protocol_lab/example.py": record}
        for path, content in (extra or {}).items():
            write(path, content)
            records[path] = ([1], [], [], [])
        write("model_protocol_lab/example.py", after)
        head = commit()
        records.setdefault("model_protocol_lab/__init__.py", ([], [], [], []))
        records.setdefault("model_protocol_lab/branchy.py", ([1, 2], [4], [[1, 2]], [[1, 4]]))
        return diff_coverage_gate.evaluate(repo, base, head, _coverage(records))

    def _check(self, cases) -> None:
        for name, before, after, record, expected in cases:
            with self.subTest(case=name):
                result = self._evaluate(before, after, record)
                self.assertEqual((result.passes, result.covered, result.total), expected, name)

    def test_type_checking_class_scopes(self) -> None:
        """BH23-6: nested/use-before-import class bodies run; direct proof stands."""
        self._check(
            [
                (
                    "6-nested-class",
                    "X=1\n",
                    "TYPE_CHECKING = True\nclass Outer:\n"
                    "    from typing import TYPE_CHECKING\n    class Inner:\n"
                    "        if TYPE_CHECKING:\n            Y = evil()\n",
                    ([1, 2, 3, 4, 5], [6], [], []),
                    (False, 5, 6),
                ),
                (
                    "6-use-before-import",
                    "X=1\n",
                    "TYPE_CHECKING = True\nclass C:\n    if TYPE_CHECKING:\n"
                    "        Y = evil()\n    from typing import TYPE_CHECKING\n",
                    ([1, 2, 3, 5], [4], [], []),
                    (False, 4, 5),
                ),
                (
                    "6-ctrl-direct",
                    "X=1\n",
                    "class C:\n    from typing import TYPE_CHECKING\n"
                    "    if TYPE_CHECKING:\n        Y = evil()\n",
                    ([1, 2, 3], [4], [], []),
                    (True, 2, 2),
                ),
                (
                    "6-ctrl-method-module-tc",
                    "X=1\n",
                    "from typing import TYPE_CHECKING\nclass C:\n"
                    "    def m(self):\n        if TYPE_CHECKING:\n"
                    "            Y = evil()\n        return 1\n",
                    ([1, 2, 3, 4, 6], [5], [], []),
                    (True, 4, 4),
                ),
            ]
        )

    def test_type_checking_dynamic_mutation(self) -> None:
        """BH23-13: mutation voids the proof; later/unrelated mutation does not."""
        plants = [
            (
                "13-attr",
                "import typing\ntyping.TYPE_CHECKING = True\n"
                "if typing.TYPE_CHECKING:\n    Y = evil()\n",
                ([1, 2, 3], [4], [], []),
                (False, 3, 4),
            ),
            (
                "13-globals",
                "from typing import TYPE_CHECKING\nglobals()['TYPE_CHECKING'] = True\n"
                "if TYPE_CHECKING:\n    Y = evil()\n",
                ([1, 2, 3], [4], [], []),
                (False, 3, 4),
            ),
            (
                "13-exec",
                "from typing import TYPE_CHECKING\nexec('TYPE_CHECKING = True')\n"
                "if TYPE_CHECKING:\n    Y = evil()\n",
                ([1, 2, 3], [4], [], []),
                (False, 3, 4),
            ),
            (
                "13-setattr",
                "import typing\nsetattr(typing, 'TYPE_CHECKING', True)\n"
                "if typing.TYPE_CHECKING:\n    Y = evil()\n",
                ([1, 2, 3], [4], [], []),
                (False, 3, 4),
            ),
            (
                "13-sys-modules",
                "import sys, types\n"
                "sys.modules['typing'] = types.SimpleNamespace(TYPE_CHECKING=True)\n"
                "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    Y = evil()\n",
                ([1, 2, 3, 4], [5], [], []),
                (False, 4, 5),
            ),
            (
                "13-exec-in-function",
                "from typing import TYPE_CHECKING\ndef f():\n"
                "    exec('TYPE_CHECKING = True')\nif TYPE_CHECKING:\n    Y = evil()\n",
                ([1, 2, 4], [3, 5], [], []),
                (False, 3, 5),
            ),
        ]
        self._check(
            [(name, "X=1\n", after, record, expected) for name, after, record, expected in plants]
        )
        self._check(
            [
                (
                    "13-ctrl-mutation-after",
                    "X=1\n",
                    "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n"
                    "    Y = evil()\nexec('pass')\n",
                    ([1, 2, 4], [3], [], []),
                    (True, 2, 2),
                ),
                (
                    "13-ctrl-unrelated-setattr",
                    "X=1\n",
                    "from typing import TYPE_CHECKING\nsetattr(obj, 'x', 1)\n"
                    "if TYPE_CHECKING:\n    Y = evil()\n",
                    ([1, 2, 3], [4], [], []),
                    (True, 2, 2),
                ),
            ]
        )

    def test_context_guard_fingerprint(self) -> None:
        """BH23-7: header strengthening within level 1 charges; renames pass."""
        self._check(
            [
                (
                    "7-match-subject",
                    "match x:\n    case [1]:\n        Y = evil()\n",
                    "match (x if FLAG else []):\n    case [1]:\n        Y = evil()\n",
                    ([1, 2], [3], [[2, 3]], [[2, -1]]),
                    (False, 1, 2),
                ),
                (
                    # BH28-10: the match subject identity is exact
                    # (no arc leaves the subject line), so this
                    # rename now charges context like a handler
                    # rename; it is no longer a passing control.
                    "7-ctrl-match-rename",
                    "match x:\n    case [1]:\n        Y = evil()\n",
                    "match y:\n    case [1]:\n        Y = evil()\n",
                    ([1, 2], [3], [[2, 3]], [[2, -1]]),
                    (False, 1, 2),
                ),
                (
                    "7-decorator-add",
                    "def f():\n    return evil()\n",
                    "@skip\ndef f():\n    return evil()\n",
                    ([1, 2], [3], [], []),
                    (False, 1, 2),
                ),
                (
                    "7-decorator-change",
                    "@deco\ndef f():\n    return evil()\n",
                    "@skip\ndef f():\n    return evil()\n",
                    ([1, 2], [3], [], []),
                    (False, 1, 2),
                ),
                (
                    "7-ctrl-decorator-executed",
                    "def f():\n    return evil()\n",
                    "@skip\ndef f():\n    return evil()\n",
                    ([1, 2, 3], [], [], []),
                    (True, 1, 1),
                ),
                (
                    "7-comp-iterable",
                    "Y = [evil()\n     for _ in ITEMS]\n",
                    "Y = [evil()\n     for _ in (ITEMS if FLAG else [])]\n",
                    ([2], [], [], []),
                    (False, 1, 2),
                ),
                (
                    "7-ctrl-comp-rename",
                    "Y = [evil()\n     for _ in ITEMS]\n",
                    "Y = [evil()\n     for _ in ITEMS2]\n",
                    ([2], [], [], []),
                    (True, 1, 1),
                ),
                (
                    "7-boolop-insert",
                    "Y = (FLAG or\n     evil())\n",
                    "Y = (FLAG or True or\n     evil())\n",
                    ([1], [], [], []),
                    (False, 1, 2),
                ),
                (
                    "7-ctrl-boolop-rename",
                    "Y = (FLAG or\n     evil())\n",
                    "Y = (FLAG2 or\n     evil())\n",
                    ([1], [], [], []),
                    (True, 1, 1),
                ),
                (
                    "7-handler-type",
                    "try:\n    x()\nexcept ValueError:\n    evil()\n",
                    "try:\n    x()\nexcept KeyError:\n    evil()\n",
                    ([1, 2, 3], [4], [], []),
                    (False, 1, 2),
                ),
                (
                    "7-class-base",
                    "class C(Base):\n    Y = evil()\n",
                    "class C(Other):\n    Y = evil()\n",
                    ([1], [2], [], []),
                    (False, 1, 2),
                ),
                (
                    "7-ctrl-if-rename",
                    "if FLAG:\n    evil()\n",
                    "if FLAG2:\n    evil()\n",
                    ([1], [2], [[1, 2], [1, -1]], []),
                    (True, 3, 3),
                ),
            ]
        )

    def test_literal_guard_folding(self) -> None:
        """BH23-14: container/signed guards decide; empty views never yield."""
        pack = ", ".join(f"evil{i}()" for i in range(20))
        cov9 = "".join(f"C{i} = {i}\n" for i in range(9))
        self._check(
            [
                (
                    "14-list-or-pack",
                    "X=1\n",
                    f"Y = [1] or ({pack})\n" + cov9,
                    (list(range(1, 11)), [], [], []),
                    (False, 10, 30),
                ),
                ("14-neg-or", "X=1\n", "Y = -1 or evil()\n", ([1], [], [], []), (False, 1, 2)),
                (
                    "14-empty-list-and",
                    "X=1\n",
                    "Y = [] and evil()\n",
                    ([1], [], [], []),
                    (False, 1, 2),
                ),
                (
                    "14-not-empty-or",
                    "X=1\n",
                    "Y = (not []) or evil()\n",
                    ([1], [], [], []),
                    (False, 1, 2),
                ),
                (
                    "14-ifexp-list",
                    "X=1\n",
                    "Y = evil() if [] else 1\n",
                    ([1], [], [], []),
                    (False, 1, 2),
                ),
                (
                    "14-compare-neg",
                    "X=1\n",
                    "Y = 1 < -1 < evil()\n",
                    ([1], [], [], []),
                    (False, 1, 2),
                ),
                (
                    "14-ctrl-starred",
                    "X=1\n",
                    "Y = [*ITEMS] or evil()\n" + cov9,
                    (list(range(1, 11)), [], [], []),
                    (True, 10, 11),
                ),
                (
                    "14-ctrl-shadowed-zip",
                    "X=1\n",
                    "def zip(a):\n    return [1]\nY = [evil() for _ in zip([])]\n" + cov9,
                    (list(range(1, 13)), [], [], []),
                    (True, 12, 13),
                ),
            ]
        )
        for name, iterable in [
            ("zip", "zip([])"),
            ("enumerate", "enumerate([])"),
            ("slice", "[][ : ]"),
            ("keys", "{}.keys()"),
            ("zip-mixed", "zip([1], [])"),
        ]:
            with self.subTest(case=f"14-empty-{name}"):
                result = self._evaluate(
                    "X=1\n", f"Y = [evil() for _ in {iterable}]\n", ([1], [], [], [])
                )
                self.assertEqual((result.passes, result.covered, result.total), (False, 1, 2))

    def test_false_refusals(self) -> None:
        """BH23-23: call-free lazy type syntax and while-true-else evidence."""
        cases = []
        if sys.version_info >= (3, 12):
            cases += [
                ("23-typealias", "X=1\n", "type X = int\n", ([1], [], [], []), (True, 1, 1)),
                (
                    "23-generic-bound",
                    "X=1\n",
                    "def f[T: int](x):\n    return x\n",
                    ([1, 2], [], [], []),
                    (True, 2, 2),
                ),
                (
                    "23-typealias-call",
                    "X=1\n",
                    "type X = evil()\n",
                    ([1], [], [], []),
                    (False, 1, 2),
                ),
                (
                    "23-generic-bound-call",
                    "X=1\n",
                    "def f[T: evil()](x):\n    return x\n",
                    ([1, 2], [], [], []),
                    (False, 2, 3),
                ),
            ]
        cases += [
            (
                "23-while-true-else",
                "X=1\n",
                "while True:\n    break\nelse:\n    Y = 2\n"
                + "".join(f"C{i} = {i}\n" for i in range(18)),
                ([1, 2] + list(range(5, 23)), [4], [[1, 2]], []),
                (True, 21, 23),
            ),
        ]
        self._check(cases)

    def test_entry_semi_packing(self) -> None:
        """BH23-24: semicolon packing pays candidate rate; call-free passes."""
        cov9 = "".join(f"C{i} = {i}\n" for i in range(9))
        packed = "; ".join(f"Y{i} = evil{i}()" for i in range(20))
        self._check(
            [
                (
                    "24-class-pack",
                    "X=1\n",
                    f"class C: x = 1; {packed}\n",
                    ([1], [], [], []),
                    (False, 1, 8),
                ),
                (
                    "24-try-pack",
                    "X=1\n",
                    f"try: x = 1; {packed}\nexcept Exception:\n    pass\n",
                    ([1, 2, 3], [], [], []),
                    (False, 3, 10),
                ),
                (
                    "24-ctrl-call-free",
                    "X=1\n",
                    "class C: x = 1; y = 2\n",
                    ([1], [], [], []),
                    (True, 1, 1),
                ),
                (
                    "24-ctrl-single-call",
                    "X=1\n",
                    "class C: x = 1; y = evil()\n" + cov9,
                    (list(range(1, 11)), [], [], []),
                    (True, 10, 11),
                ),
            ]
        )

    def test_pep696_default_value(self) -> None:
        """BH23-18: default_value charged by gate, skipped when None canonically."""

        class FakeTypeVar(ast.AST):
            _fields = ("name", "bound", "default_value")

            def __init__(self, default_value):
                self.name = "T"
                self.bound = None
                self.default_value = default_value

        self.assertEqual(_canonical_ast(FakeTypeVar(None)), "FakeTypeVar(name='T', bound=None)")
        statement = ast.parse("evil()").body[0]
        assert isinstance(statement, ast.Expr)
        present = statement.value
        self.assertIn("default_value=Call", _canonical_ast(FakeTypeVar(present)))

        if sys.version_info < (3, 12):
            return  # PEP 695 syntax does not parse on 3.11; canonical half above ran
        real_parse = ast.parse

        def parse_with_default(text, *args, **kwargs):
            tree = real_parse(text, *args, **kwargs)
            for node in ast.walk(tree):
                for type_param in getattr(node, "type_params", None) or []:
                    type_param.default_value = real_parse("evil()").body[0].value
            return tree

        with mock.patch.object(diff_coverage_gate.ast, "parse", parse_with_default):
            result = diff_coverage_gate._classify_added(
                "model_protocol_lab/example.py",
                b"def f[T](x):\n    return x\n",
                {1, 2},
                {1, 2},
                set(),
            )
        self.assertEqual(result.same_line_units, ((1, "pep695", 1),))

    def test_canonical_comment_census(self) -> None:
        """BH23-22: comments/type-comments/shebang/encoding bind in census."""
        base = _argv_census("x = 1  # hello\n")
        self.assertEqual(base, _argv_census("x = 1  # hello\n"))
        self.assertNotEqual(base, _argv_census("x = 1  # bye\n"))
        self.assertNotEqual(
            _argv_census("x = 1  # type: int\n"), _argv_census("x = 1  # type: str\n")
        )
        self.assertNotEqual(
            _argv_census("#!/usr/bin/env python\nx = 1\n"),
            _argv_census("#!/bin/sh\nx = 1\n"),
        )
        self.assertNotEqual(
            _argv_census("# coding: utf-8\nx = 1\n"),
            _argv_census("# coding: latin-1\nx = 1\n"),
        )
        self.assertNotEqual(
            _argv_census("x = 1  # note\ny = 2\n"),
            _argv_census("x = 1\ny = 2  # note\n"),
        )


if __name__ == "__main__":
    unittest.main()
