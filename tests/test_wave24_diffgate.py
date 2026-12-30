"""Wave-24 diff-gate/canonical plants (BH24-2/3/4/5/10/15/16/17).

Regression-first design prototype: terminator insertion, continuation
packing, TYPE_CHECKING taint evasion and false charges, async
fingerprints, literal-fold residuals, canonical CRLF blindness, and
canonical/gate recursion refusal. Denominators exact; plants paired
with legitimate-diff controls that must keep passing.
"""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests.test_wave21_wiring_pins import _argv_census, _canonical_ast
from tools import diff_coverage_gate

_BRANCHY = "if True:\n    A = 1\nelse:\n    A = 2\n"
Record = tuple[list[int], list[int], list[list[int]], list[list[int]]]
_PACK20 = "(" + ", ".join(f"evil{i}()" for i in range(20)) + ")"
_COV9 = "".join(f"C{i} = {i}\n" for i in range(9))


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


class Wave24DiffGateTests(unittest.TestCase):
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

    def test_bh24_2_terminator_insertion(self) -> None:
        evil20 = "".join(f"    evil{i}()\n" for i in range(20))
        evil10 = "".join(f"    evil{i}()\n" for i in range(10))
        self._check(
            [
                (
                    "2-return-pack20",
                    f"def f():\n{evil20}f()\n",
                    f"def f():\n    return 0\n{evil20}f()\n",
                    ([1, 2, 23], [], [[1, 2]], [[1, -1]]),
                    (False, 1, 3),  # added return + 2 context units (20/10)
                ),
                (
                    "2-raise-pack10",
                    f"def f():\n{evil10}f()\n",
                    f"def f():\n    raise SystemExit\n{evil10}f()\n",
                    ([1, 2, 13], [], [[1, 2]], [[1, -1]]),
                    (False, 1, 2),
                ),
                (
                    "2-break-pack10",
                    f"while True:\n{evil10}",
                    f"while True:\n    break\n{evil10}",
                    ([1, 2], [], [[1, 2]], [[1, -1]]),
                    (False, 1, 2),
                ),
                (
                    "2-ctrl-already-dead",
                    f"def f():\n    return 0\n{evil10}f()\n",
                    f"def f():\n    return 1\n{evil10}f()\n",
                    ([1, 2, 13], [], [[1, 2]], [[1, -1]]),
                    (True, 1, 1),  # signature already after-terminator
                ),
                (
                    "2-ctrl-executed-context",
                    "def f():\n    return evil()\nf()\n",
                    "def f():\n    x = 1\n    return evil()\nf()\n",
                    ([1, 2, 3, 4], [], [[1, 2]], [[1, -1]]),
                    (True, 1, 1),
                ),
            ]
        )

    def test_bh24_3_continuation_packing(self) -> None:
        self._check(
            [
                (
                    "3-dead-continuation-pack20",
                    "X = 0\n",
                    f"Y = [1] or (\n    {_PACK20})\n{_COV9}",
                    ([1, *range(3, 12)], [], [], []),
                    (False, 10, 17),  # 10 covered + line + 6 pack overflow (7 units)
                ),
                (
                    "3-candidate-continuation-pack20",
                    "X = 0\n",
                    f"Y = FLAG or (\n    {_PACK20})\n{_COV9}",
                    ([1, *range(3, 12)], [], [], []),
                    (False, 10, 17),
                ),
                (
                    "3-lambda-continuation-pack20",
                    "X = 0\n",
                    f"f = lambda: (\n    {_PACK20})\n{_COV9}",
                    ([1, *range(3, 12)], [], [], []),
                    (False, 10, 17),
                ),
                (
                    "3-ctrl-wrapped-comp",
                    "X = 0\n",
                    f"Y = [\n    evil() for _ in ITEMS]\n{_COV9}",
                    ([1, *range(3, 12)], [], [], []),
                    (True, 10, 11),  # one candidate unit, as before
                ),
                (
                    "3-ctrl-dead-pack3-continuation",
                    "X = 0\n",
                    f"Y = [1] or (\n    (evil0(), evil1(), evil2()))\n{_COV9}",
                    ([1, *range(3, 12)], [], [], []),
                    (True, 10, 11),  # ceil(3/3) = 1 unit fits the line
                ),
            ]
        )

    def test_bh24_4_tc_taint_evasion(self) -> None:
        plants = [
            (
                "4-builtins-exec",
                "from typing import TYPE_CHECKING\nimport builtins\n"
                "builtins.exec('TYPE_CHECKING = True')\nif TYPE_CHECKING:\n    Y = evil()\n",
                ([1, 2, 3, 4], [5], [], []),
                (False, 4, 5),
            ),
            (
                "4-eval-alias",
                "from typing import TYPE_CHECKING\ne = eval\n"
                "e('globals().__setitem__(\"TYPE_CHECKING\", True)')\n"
                "if TYPE_CHECKING:\n    Y = evil()\n",
                ([1, 2, 3, 4], [5], [], []),
                (False, 4, 5),
            ),
            (
                "4-getattr-builtins-exec",
                "from typing import TYPE_CHECKING\nimport builtins\n"
                "getattr(builtins, 'exec')('TYPE_CHECKING = True')\n"
                "if TYPE_CHECKING:\n    Y = evil()\n",
                ([1, 2, 3, 4], [5], [], []),
                (False, 4, 5),
            ),
            (
                "4-typing-dict-update",
                "import typing\ntyping.__dict__.update({'TYPE_CHECKING': True})\n"
                "if typing.TYPE_CHECKING:\n    Y = evil()\n",
                ([1, 2, 3], [4], [], []),
                (False, 3, 4),
            ),
            (
                "4-setattr-sys-modules-concat",
                "import sys\nimport typing\n"
                "setattr(sys.modules['typing'], 'TYPE_' + 'CHECKING', True)\n"
                "if typing.TYPE_CHECKING:\n    Y = evil()\n",
                ([1, 2, 3, 4], [5], [], []),
                (False, 4, 5),
            ),
            (
                "4-global-rebind",
                "from typing import TYPE_CHECKING\ndef f():\n"
                "    global TYPE_CHECKING\n    TYPE_CHECKING = True\nf()\n"
                "if TYPE_CHECKING:\n    Y = evil()\n",
                ([1, 2, 3, 4, 5, 6], [7], [], []),
                (False, 5, 6),
            ),
            (
                "4-nonlocal-rebind",
                "def outer():\n    from typing import TYPE_CHECKING\n"
                "    def inner():\n        nonlocal TYPE_CHECKING\n"
                "        TYPE_CHECKING = True\n    inner()\n"
                "    if TYPE_CHECKING:\n        Y = evil()\n    return 1\nouter()\n",
                ([1, 2, 3, 4, 5, 6, 7, 9, 10], [8], [], []),
                (False, 8, 9),
            ),
            (
                "4-builtins-dunder-subscript",
                "from typing import TYPE_CHECKING\n"
                "__builtins__['exec']('TYPE_CHECKING = True')\n"
                "if TYPE_CHECKING:\n    Y = evil()\n",
                ([1, 2, 3], [4], [], []),
                (False, 3, 4),
            ),
            (
                "4-ctrl-legit-tc",
                "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    Y = evil()\n",
                ([1, 2], [3], [], []),
                (True, 1, 1),
            ),
        ]
        self._check(
            [(name, "X = 1\n", after, record, expected) for name, after, record, expected in plants]
        )

    def test_bh24_5_async_fingerprint(self) -> None:
        self._check(
            [
                (
                    "5-async-def",
                    "def f():\n    return evil()\nf()\n",
                    "async def f():\n    return evil()\nf()\n",
                    ([1, 3], [2], [], []),
                    (False, 1, 2),
                ),
                (
                    "5-async-for",
                    "async def f():\n    for _ in ITEMS:\n        evil()\n",
                    "async def f():\n    async for _ in ITEMS:\n        evil()\n",
                    ([1, 2], [3], [[1, 2], [2, -1]], []),
                    (False, 2, 3),
                ),
                (
                    "5-async-with",
                    "async def f():\n    with ctx():\n        evil()\n",
                    "async def f():\n    async with ctx():\n        evil()\n",
                    ([1, 2], [3], [[1, 2]], []),
                    (False, 1, 2),
                ),
                (
                    "5-async-comp",
                    "async def f():\n    return [evil()\n            for _ in ITEMS]\n",
                    "async def f():\n    return [evil()\n            async for _ in ITEMS]\n",
                    ([1, 3], [], [[1, 2]], []),
                    (False, 1, 2),
                ),
                (
                    "5-ctrl-async-executed",
                    "def f():\n    return evil()\n",
                    "async def f():\n    return evil()\n",
                    ([1, 2], [], [[1, 2]], []),
                    (True, 2, 2),  # body proven executed: no context charge
                ),
            ]
        )

    def test_bh24_10_literal_fold_residuals(self) -> None:
        self._check(
            [
                (
                    "10-str-ordering-chain",
                    "X = 0\n",
                    f"Y = 'b' < 'a' < {_PACK20}\n{_COV9}",
                    ([*range(1, 11)], [], [], []),
                    (False, 10, 30),  # dead: one unit per packed call
                ),
                (
                    "10-repetition-empty-iter",
                    "X = 0\n",
                    f"Y = [{_PACK20} for _ in [1] * 0]\n{_COV9}",
                    ([*range(1, 11)], [], [], []),
                    (False, 10, 30),
                ),
                (
                    "10-repetition-str-guard",
                    "X = 0\n",
                    f"Y = ('' * 3) and {_PACK20}\n{_COV9}",
                    ([*range(1, 11)], [], [], []),
                    (False, 10, 30),
                ),
                (
                    "10-ctrl-str-ordering-live",
                    "X = 0\n",
                    f"Y = 'a' < 'b' < {_PACK20}\n{_COV9}",
                    ([*range(1, 11)], [], [], []),
                    (False, 10, 17),  # candidate rate ceil(20/3) = 7
                ),
                (
                    "10-ctrl-repetition-live",
                    "X = 0\n",
                    f"Y = [evil() for _ in [1] * 2]\n{_COV9}",
                    ([*range(1, 11)], [], [], []),
                    (True, 10, 11),
                ),
            ]
        )

    def test_bh24_15_false_charges(self) -> None:
        evil11 = "".join(f"        evil{i}()\n" for i in range(11))
        cov63 = "".join(f"C{i} = {i}\n" for i in range(63))
        self._check(
            [
                (
                    "15-tc-set-false",
                    "X = 1\n",
                    "import typing\ntyping.TYPE_CHECKING = False\n"
                    "if typing.TYPE_CHECKING:\n    Y = evil()\n",
                    ([1, 2, 3], [4], [], []),
                    (True, 2, 2),
                ),
                (
                    "15-unrelated-dict-tc-key",
                    "X = 1\n",
                    "from typing import TYPE_CHECKING\nd = {}\nd['TYPE_CHECKING'] = 1\n"
                    "if TYPE_CHECKING:\n    Y = evil()\n",
                    ([1, 2, 3, 4], [5], [], []),
                    (True, 3, 3),
                ),
                (
                    "15-unrelated-attr-tc",
                    "X = 1\n",
                    "from typing import TYPE_CHECKING\nimport types\n"
                    "o = types.SimpleNamespace()\no.TYPE_CHECKING = True\n"
                    "if TYPE_CHECKING:\n    Y = evil()\n",
                    ([1, 2, 3, 4, 5], [6], [], []),
                    (True, 4, 4),
                ),
                (
                    "15-exec-in-dead-branch",
                    "X = 1\n",
                    "from typing import TYPE_CHECKING\nif False:\n"
                    "    exec('TYPE_CHECKING = True')\nif TYPE_CHECKING:\n"
                    f"    Y = evil()\n{_COV9}",
                    ([1, 2, 4, *range(6, 15)], [3, 5], [], []),
                    (True, 11, 12),  # dead exec line itself still uncovered
                ),
                (
                    "15-shadowed-local-exec",
                    "X = 1\n",
                    "from typing import TYPE_CHECKING\ndef f(exec):\n"
                    "    exec('x')\n    if TYPE_CHECKING:\n        Y = evil()\n"
                    "    return 1\nf(print)\n",
                    ([1, 2, 3, 4, 6, 7], [5], [], []),
                    (True, 5, 5),
                ),
                (
                    "15-globals-update-unrelated",
                    "X = 1\n",
                    "from typing import TYPE_CHECKING\nglobals().update(x=1)\n"
                    "if TYPE_CHECKING:\n    Y = evil()\n",
                    ([1, 2, 3], [4], [], []),
                    (True, 2, 2),
                ),
                (
                    "15-sys-modules-other",
                    "X = 1\n",
                    "from typing import TYPE_CHECKING\nimport sys\n"
                    "sys.modules['other'] = None\nif TYPE_CHECKING:\n    Y = evil()\n",
                    ([1, 2, 3, 4], [5], [], []),
                    (True, 3, 3),
                ),
                (
                    "15-match-capture-rename",
                    f"match v:\n    case [a]:\n{evil11}",
                    f"match v:\n    case [b]:\n{evil11}",
                    ([1, 2], list(range(3, 14)), [[2, -1]], [[2, 3]]),
                    (False, 2, 3),  # arc charged; no extra context unit
                ),
                (
                    "15-handler-tuple-wrap",
                    "try:\n    pass\nexcept ValueError:\n"
                    + "".join(f"    evil{i}()\n" for i in range(11)),
                    "try:\n    pass\nexcept (ValueError,):\n"
                    + "".join(f"    evil{i}()\n" for i in range(11)),
                    ([1, 2, 3], list(range(4, 15)), [], []),
                    (True, 1, 1),
                ),
                (
                    "15-call-free-lambda",
                    "X = 0\n",
                    f"f = lambda: 1\n{_COV9}",
                    ([*range(1, 11)], [], [], []),
                    (True, 10, 10),
                ),
                (
                    "15-comp-triple-charge",
                    "X = 0\n",
                    f"Y = [evil() for a in [] for b in [1]]\n{_COV9}",
                    ([*range(1, 11)], [], [], []),
                    (True, 10, 11),  # one dead unit for one packed call
                ),
                (
                    "15-class-comp-tc-resolves-outward",
                    "X = 0\n",
                    "TYPE_CHECKING = True\nclass C:\n"
                    "    from typing import TYPE_CHECKING\n"
                    f"    Y = [{_PACK20} for _ in [1] if TYPE_CHECKING]\n{cov63}",
                    ([*range(1, 68)], [], [], []),
                    (True, 67, 74),  # candidate rate, not dead per-call
                ),
            ]
        )

    def test_bh24_16_canonical_crlf(self) -> None:
        base = _argv_census("#!/usr/bin/env python\nx = 1  # note\ny = 2\n")
        self.assertEqual(base, _argv_census("#!/usr/bin/env python\nx = 1  # note\ny = 2\n"))
        self.assertNotEqual(
            base, _argv_census("#!/usr/bin/env python\r\nx = 1  # note\r\ny = 2\r\n")
        )
        self.assertNotEqual(base, _argv_census("#!/usr/bin/env python\r\nx = 1  # note\ny = 2\n"))
        self.assertNotEqual(
            _argv_census("# coding: utf-8\nx = 1\n"),
            _argv_census("# coding: utf-8\r\nx = 1\n"),
        )
        # Standalone comment re-indent and relocation between
        # identical-code lines change the census.
        self.assertNotEqual(
            _argv_census("x = 1\n# note\ny = 2\n"), _argv_census("x = 1\n    # note\ny = 2\n")
        )
        self.assertNotEqual(
            _argv_census("x = 1  # note\nx = 1\n"), _argv_census("x = 1\nx = 1  # note\n")
        )

    def test_bh24_17_recursion_graceful(self) -> None:
        deep = "x = " + " + ".join(["1"] * 1500) + "\n"
        rendered = _canonical_ast(ast.parse(deep))  # iterative: no RecursionError
        self.assertIn("BinOp", rendered)
        self.assertIn("ast_sha256", _argv_census(deep))
        with self.assertRaises(ValueError):
            _argv_census("a[" + " + ".join(["1"] * 1500) + "] = 1\n")
        with self.assertRaises(ValueError):
            diff_coverage_gate._classify_added(
                "model_protocol_lab/example.py",
                ("if (" + " + ".join(["1"] * 1500) + "):\n    x = 1\n").encode(),
                {1, 2},
                {1},
                set(),
            )

    def test_legitimate_diffs_pass(self) -> None:
        self._check(
            [
                (
                    "legit-new-function-executed",
                    "X = 1\n",
                    "def f(a):\n    return a + 1\nY = f(1)\n",
                    ([1, 2, 3], [], [[1, 2]], []),
                    (True, 4, 4),
                ),
            ]
        )
        # A tools/tests-only change (this wave's own shape) has a
        # zero package denominator and passes stated as such.
        result = self._evaluate(
            "X = 1\n",
            "X = 1\n",
            ([1], [], [], []),
            extra={"tools/example_tool.py": "Y = 2\n", "tests/test_example.py": "Z = 3\n"},
        )
        self.assertEqual((result.passes, result.covered, result.total), (True, 0, 0))


if __name__ == "__main__":
    unittest.main()
