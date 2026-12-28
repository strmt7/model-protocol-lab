"""Diff-coverage gate wave-22 plants (BH22-7/8/18/19/20, A22-6..9).

Relative imports no longer prove TYPE_CHECKING/future bindings,
header-only conditionalization of untouched lines charges context
units, call-bearing lazy annotations and provably-dead regions are
charged at call weight, packing cannot dilute below the threshold,
and the A22-9 false-refusal shapes pass. Denominators exact; each
case names the mutant it kills in the design record
(agents_out/bughunt22/design_diffgate.md).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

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


class Wave22PlantTests(unittest.TestCase):
    """Exact-denominator plants for the wave-22 diff-gate repairs."""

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

    def test_plants_exact_denominators(self) -> None:
        """Every evil plant fails and every control passes, exactly."""
        for name, before, after, record, extra, expected in _CASES:
            with self.subTest(case=name):
                result = self._evaluate(before, after, record, extra)
                self.assertEqual((result.passes, result.covered, result.total), expected, name)

    def test_dead_packing_and_cap(self) -> None:
        """BH22-19/20: dead regions weigh by calls, cap cannot dilute."""
        cov9 = "".join(f"C{i} = {i}\n" for i in range(9))
        dead = "".join(f"Y{i} = [evil{i}() for _ in ITEMS if False]\n" for i in range(3))
        result = self._evaluate("X=1\n", dead + cov9, (list(range(1, 13)), [], [], []))
        self.assertEqual((result.passes, result.covered, result.total), (False, 12, 15))
        pack = ", ".join(f"evil{i}()" for i in range(20))
        result = self._evaluate(
            "X=1\n",
            "Y = True or (" + pack + ")\n" + cov9,
            (list(range(1, 11)), [], [], []),
        )
        self.assertEqual((result.passes, result.covered, result.total), (False, 10, 30))
        body = "\n".join(f"    + evil{i}()" for i in range(100))
        result = self._evaluate(
            "X=1\n",
            "f = lambda: (\n" + body + "\n)\n" + "".join(f"C{i} = {i}\n" for i in range(87)),
            ([1, 2] + list(range(103, 190)), [], [], []),
        )
        self.assertEqual((result.passes, result.covered, result.total), (False, 90, 124))

    def test_context_cap_hundred_lines(self) -> None:
        """BH22-8: 100 conditionalized lines charge the capped tenth."""
        before = "if FLAG:\n" + "".join(f"    evil{i}()\n" for i in range(100))
        after = "if False:\n" + "".join(f"    evil{i}()\n" for i in range(100))
        result = self._evaluate(before, after, ([1], list(range(2, 102)), [], []))
        self.assertEqual((result.passes, result.covered, result.total), (False, 1, 11))
        self.assertTrue(any("conditionalized context" in item for item in result.missing))


_CASES = [
    (
        "7-rel-tc",
        "X=1\n",
        "from .typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    Y = evil()\n",
        ([1, 2], [3], [], []),
        {"model_protocol_lab/typing.py": "TYPE_CHECKING = True\n"},
        (False, 3, 4),
    ),
    (
        "7-rel-star",
        "X=1\n",
        "from .typing import *\nif TYPE_CHECKING:\n    Y = evil()\n",
        ([1, 2], [3], [], []),
        {"model_protocol_lab/typing.py": "TYPE_CHECKING = True\n"},
        (False, 3, 4),
    ),
    (
        "7-rel-future",
        "X=1\n",
        "from .__future__ import annotations\nx: evil()\nY = 1\n",
        ([1, 3], [2], [], []),
        {"model_protocol_lab/__future__.py": "annotations = 1\n"},
        (False, 3, 4),
    ),
    (
        "7-ctrl-abs-tc",
        "X=1\n",
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    Y = evil()\n",
        ([1, 2], [3], [], []),
        None,
        (True, 1, 1),
    ),
    (
        "8-boolop",
        "Y = (\n    evil()\n)\n",
        "Y = FLAG or (\n    evil()\n)\n",
        ([1], [], [], []),
        None,
        (False, 1, 2),
    ),
    (
        "8-lambda",
        "Y = (\n    evil()\n)\n",
        "f = lambda: (\n    evil()\n)\n",
        ([1], [], [], []),
        None,
        (False, 1, 2),
    ),
    (
        "8-if-false",
        "if FLAG:\n    evil()\n",
        "if False:\n    evil()\n",
        ([1], [2], [], []),
        None,
        (False, 1, 2),
    ),
    (
        "8-if-tc",
        "from typing import TYPE_CHECKING\nif FLAG:\n    evil()\n",
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    evil()\n",
        ([1, 2], [3], [], []),
        None,
        (False, 0, 1),
    ),
    (
        "8-comp-empty",
        "Y = [\n    evil()\n    for _ in ITEMS\n]\n",
        "Y = [\n    evil()\n    for _ in []\n]\n",
        ([1, 3], [], [], []),
        None,
        (False, 1, 2),
    ),
    (
        "8-rev-decond",
        "Y = True or (\n    evil()\n)\n",
        "Y = FLAG or (\n    evil()\n)\n",
        ([1], [], [], []),
        None,
        (False, 1, 2),
    ),
    (
        "8-ctrl-rename-boolop",
        "Y = FLAG or (\n    evil()\n)\n",
        "Y = FLAG2 or (\n    evil()\n)\n",
        ([1], [], [], []),
        None,
        (True, 1, 1),
    ),
    (
        "8-ctrl-tc-sibling",
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    Y = 1\n",
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    Y = 1\n    Z = 2\n",
        ([1, 2], [3, 4], [], []),
        None,
        (True, 0, 0),
    ),
    (
        "8-ctrl-boolop-executed",
        "Y = (\n    evil()\n)\n",
        "Y = FLAG or (\n    evil()\n)\n",
        ([1, 2], [], [], []),
        None,
        (True, 1, 1),
    ),
    (
        "18-future-ann",
        "X=1\n",
        "from __future__ import annotations\nx: evil() = 1\n",
        ([1, 2], [], [], []),
        None,
        (False, 2, 3),
    ),
    (
        "18-local-ann",
        "X=1\n",
        "def f():\n    x: evil() = 1\n    return x\n",
        ([1, 2, 3], [], [], []),
        None,
        (False, 3, 4),
    ),
    (
        "18-def-ann",
        "X=1\n",
        "from __future__ import annotations\ndef f(y: evil()) -> evil2():\n    return y\n",
        ([1, 2, 3], [], [], []),
        None,
        (False, 3, 5),
    ),
    (
        "18-ctrl-plain-ann",
        "X=1\n",
        "from __future__ import annotations\n"
        "x: dict[str, int] = {}\ndef f(y: int) -> str:\n    return str(y)\n",
        ([1, 2, 3, 4], [], [], []),
        None,
        (True, 4, 4),
    ),
    (
        "18-ctrl-multiline-ann",
        "X=1\n",
        "from __future__ import annotations\nx: dict[\n    str, int] = {}\n",
        ([1, 2], [], [], []),
        None,
        (True, 2, 2),
    ),
    (
        "A6-tuple-nocall",
        "X=1\n",
        "Y0 = (1,\n     FLAG or obj.evil0)\n"
        "Y1 = (1,\n     FLAG or obj.evil1)\nY2 = (1,\n     FLAG or obj.evil2)\n",
        ([1, 3, 5], [], [], []),
        None,
        (False, 3, 6),
    ),
    (
        "A7-map",
        "X=1\n",
        "X=1\nY = list(map(evil, []))\n",
        ([1, 2], [], [], []),
        None,
        (False, 1, 2),
    ),
    (
        "A7-filter",
        "X=1\n",
        "X=1\nY = list(filter(evil, []))\n",
        ([1, 2], [], [], []),
        None,
        (False, 1, 2),
    ),
    (
        "A7-sorted",
        "X=1\n",
        "X=1\nY = sorted([], key=evil)\n",
        ([1, 2], [], [], []),
        None,
        (False, 1, 2),
    ),
    (
        "A7-ctrl-shadowed-map",
        "X=1\n",
        "def map(f, xs):\n    return [f(1)]\nY = list(map(evil, []))\n",
        ([1, 2, 3], [], [], []),
        None,
        (True, 3, 3),
    ),
    (
        "A9-with",
        "X=1\n",
        "import contextlib\nwith contextlib.nullcontext(): evil()\n",
        ([1, 2], [], [], []),
        None,
        (True, 2, 2),
    ),
    ("A9-iife", "X=1\n", "Y = (lambda: evil())()\n", ([1], [], [], []), None, (True, 1, 1)),
    (
        "A9-notnot-tc",
        "X=1\n",
        "from typing import TYPE_CHECKING\nif not not TYPE_CHECKING:\n    Y = 1\n",
        ([1, 2], [3], [], []),
        None,
        (True, 1, 1),
    ),
    (
        "A9-bool-tc",
        "X=1\n",
        "from typing import TYPE_CHECKING\nif bool(TYPE_CHECKING):\n    Y = 1\n",
        ([1, 2], [3], [], []),
        None,
        (True, 1, 1),
    ),
    (
        "A9-while-not-tc-else",
        "X=1\n",
        "from typing import TYPE_CHECKING\nwhile not TYPE_CHECKING:\n    break\nelse:\n    Y = 1\n",
        ([1, 2, 3], [5], [], []),
        None,
        (True, 3, 3),
    ),
    (
        "A9-global-import-tc",
        "X=1\n",
        "def f():\n    global TYPE_CHECKING\n"
        "    from typing import TYPE_CHECKING\n    if TYPE_CHECKING:\n"
        "        Y = 1\n    return 2\n",
        ([1, 2, 3, 4, 6], [5], [], []),
        None,
        (True, 3, 3),
    ),
    (
        "A9-unicode-docstring",
        "X=1\n",
        "def f():\n    'éééééé'; evil()\n    return 1\n",
        ([1, 2, 3], [], [], []),
        None,
        (True, 3, 3),
    ),
    (
        "A9-ctrl-ascii-docstring",
        "X=1\n",
        "def f():\n    'aaaaaa'; evil()\n    return 1\n",
        ([1, 2, 3], [], [], []),
        None,
        (True, 3, 3),
    ),
]
