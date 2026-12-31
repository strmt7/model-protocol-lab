"""Wave-26 diff-gate plants (BH26-1..9, BH26-19).

Sibling-clause masking, terminator dominance, header identity,
exit aliases and literal-raising terminators, the TYPE_CHECKING
taint third ring, candidate-pack filler inflation, non-call
packs, the literal-fold third ring, false charges, and the
surviving mutants against the wave-25 methods. Every evasion
plant is paired with a false-charge control beside it: an honest
diff that executes the body in question must keep passing.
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

from tools import diff_coverage_gate

_BRANCHY = "if True:\n    A = 1\nelse:\n    A = 2\n"
Record = tuple[list[int], list[int], list[list[int]], list[list[int]]]
_PACK20 = "(" + ", ".join(f"evil{i}()" for i in range(20)) + ")"
_COV9 = "".join(f"C{i} = {i}\n" for i in range(9))
_COV63 = "".join(f"C{i} = {i}\n" for i in range(63))
_EVIL20 = "".join(f"    evil{i}()\n" for i in range(20))
_EVIL20_NESTED = "".join(f"        evil{i}()\n" for i in range(20))
_EVIL20_DEEP = "".join(f"            evil{i}()\n" for i in range(20))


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


class Wave26DiffGateTests(unittest.TestCase):
    def _evaluate_files(self, before, after, records):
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
        for path, content in before.items():
            write(path, content)
        base = commit()
        for path, content in after.items():
            write(path, content)
        head = commit()
        all_records = {
            "model_protocol_lab/__init__.py": ([], [], [], []),
            "model_protocol_lab/branchy.py": ([1, 2], [4], [[1, 2]], [[1, 4]]),
            **records,
        }
        return diff_coverage_gate.evaluate(repo, base, head, _coverage(all_records))

    def _evaluate(self, before, after, record):
        path = "model_protocol_lab/example.py"
        return self._evaluate_files({path: before}, {path: after}, {path: record})

    def _check(self, cases) -> None:
        for name, before, after, record, expected in cases:
            with self.subTest(case=name):
                result = self._evaluate(before, after, record)
                self.assertEqual((result.passes, result.covered, result.total), expected, name)

    @staticmethod
    def _record(after):
        lines = after.splitlines()
        executed = [i + 1 for i, line in enumerate(lines) if "evil" not in line and line.strip()]
        missing = [i + 1 for i, line in enumerate(lines) if "evil" in line]
        return (executed, missing, [], [])

    def _classify(self, source, executed=None):
        lines = source.splitlines()
        added = set(range(1, len(lines) + 1))
        if executed is None:
            executed = {
                i + 1 for i, line in enumerate(lines) if "evil()" not in line and line.strip()
            }
        return diff_coverage_gate._classify_added(
            "model_protocol_lab/example.py", source.encode(), added, executed, set()
        )

    def test_bh26_1_sibling_clause_masking(self) -> None:
        handler = (
            "try:\n    raise ValueError\nexcept KeyError:\n    pass\n"
            "except ValueError:\n    if FLAG:\n" + _EVIL20_NESTED
        )
        match = (
            "match v:\n    case 1:\n        pass\n    case 2:\n        if FLAG:\n" + _EVIL20_DEEP
        )
        try_else = (
            "def f():\n    try:\n        pass\n    except ValueError:\n"
            "        pass\n    else:\n        if FLAG:\n" + _EVIL20_DEEP + "f()\n"
        )
        cases = [
            (
                "1-handler-broadened",
                handler,
                handler.replace("except KeyError:", "except Exception:"),
                (False, 1, 3),
            ),
            (
                "1-handler-inserted",
                handler,
                handler.replace(
                    "except KeyError:", "except Exception:\n    pass\nexcept KeyError:"
                ),
                (False, 2, 4),
            ),
            (
                "1-handler-tuple-widened",
                handler.replace("except KeyError:", "except (KeyError,):"),
                handler.replace("except KeyError:", "except (KeyError, ValueError):"),
                (False, 1, 3),
            ),
            ("1-match-earlier-or", match, match.replace("case 1:", "case 1 | 2:"), (False, 1, 3)),
            (
                "1-match-earlier-class",
                match,
                match.replace("case 1:", "case int():"),
                (False, 1, 3),
            ),
            (
                "1-match-inserted",
                match,
                match.replace("case 1:", "case int():\n        pass\n    case 1:"),
                (False, 2, 4),
            ),
            (
                "1-match-guard-removed",
                match.replace("case 1:", "case int() if FLAG2:"),
                match.replace("case 1:", "case int():"),
                (False, 1, 3),
            ),
            (
                "1-try-else-raise",
                try_else,
                try_else.replace(
                    "        pass\n    except", "        raise ValueError\n    except"
                ),
                (False, 1, 3),
            ),
            (
                "1-try-else-return",
                try_else,
                try_else.replace("        pass\n    except", "        return\n    except"),
                (False, 1, 3),
            ),
            (
                "1-for-else-break",
                "def f():\n    for _ in [1]:\n        pass\n    else:\n"
                "        if FLAG:\n" + _EVIL20_DEEP + "f()\n",
                "def f():\n    for _ in [1]:\n        break\n    else:\n"
                "        if FLAG:\n" + _EVIL20_DEEP + "f()\n",
                (False, 1, 3),
            ),
            (
                "1-while-else-break",
                "def f():\n    n = 0\n    while n < 1:\n        n = 1\n    else:\n"
                "        if FLAG:\n" + _EVIL20_DEEP + "f()\n",
                "def f():\n    n = 0\n    while n < 1:\n        break\n    else:\n"
                "        if FLAG:\n" + _EVIL20_DEEP + "f()\n",
                (False, 1, 3),
            ),
        ]
        self._check(
            [
                (name, before, after, self._record(after), expected)
                for name, before, after, expected in cases
            ]
        )
        # False-charge controls: the same edits with the masked
        # body executed keep passing.
        widened = handler.replace("except KeyError:", "except Exception:")
        lines = widened.splitlines()
        result = self._evaluate(handler, widened, (list(range(1, len(lines) + 1)), [], [], []))
        self.assertEqual((result.passes, result.covered, result.total), (True, 1, 1))

    def test_bh26_2_terminator_dominance(self) -> None:
        base = "def f():\n" + _EVIL20 + "f()\n"
        inserts = [
            "    try:\n        return 0\n    except ValueError:\n        pass\n",
            "    try:\n        return 0\n    except* ValueError:\n        pass\n",
            "    while FLAG:\n        return 0\n    else:\n        return 1\n",
            "    for _ in ITEMS:\n        return 0\n    else:\n        return 1\n",
        ]
        for index, insert in enumerate(inserts):
            with self.subTest(case=f"2-dominating-{index}"):
                after = "def f():\n" + insert + _EVIL20 + "f()\n"
                count = insert.count("\n")
                record = (
                    [1, *range(2, 2 + count), 2 + count + 20],
                    list(range(2 + count, 2 + count + 20)),
                    [[1, 2]],
                    [[1, -1]],
                )
                result = self._evaluate(base, after, record)
                self.assertEqual((result.passes, result.covered, result.total), (False, 4, 6))
        # Controls: a handler that can be reached and a conditional
        # return do not dominate; executed bodies pass.
        after = "def f():\n    if FLAG:\n        return 0\n" + _EVIL20 + "f()\n"
        result = self._evaluate(
            base, after, ([1, 2, 3, 24], list(range(4, 24)), [[1, 2]], [[1, -1]])
        )
        self.assertEqual((result.passes, result.covered, result.total), (True, 2, 2))
        after = (
            "def f():\n    try:\n        evil0()\n    except ValueError:\n"
            "        pass\n" + _EVIL20 + "f()\n"
        )
        lines = after.splitlines()
        result = self._evaluate(
            base, after, (list(range(1, len(lines) + 1)), [], [[1, 2]], [[1, -1]])
        )
        self.assertTrue(result.passes)

    def test_bh26_3_header_identity(self) -> None:
        func = "def f():\n    if FLAG:\n" + _EVIL20_NESTED + "f()\n"
        method = "class C:\n    def m(self):\n        if FLAG:\n" + _EVIL20_DEEP + "C().m()\n"
        cases = [
            ("3-def-rename", func, func.replace("def f():", "def g():", 1)),
            ("3-add-required-param", func, func.replace("def f():", "def f(required):")),
            (
                "3-remove-default",
                func.replace("def f():", "def f(x=1):"),
                func.replace("def f():", "def f(x):"),
            ),
            (
                "3-kwonly-marker",
                func.replace("def f():", "def f(x=1):"),
                func.replace("def f():", "def f(*, x=1):"),
            ),
            (
                "3-default-value-flip",
                "def f(x=1):\n    if x:\n" + _EVIL20_NESTED + "f()\n",
                "def f(x=0):\n    if x:\n" + _EVIL20_NESTED + "f()\n",
            ),
            ("3-method-rename", method, method.replace("def m(self):", "def n(self):")),
            ("3-class-rename", method, method.replace("class C:", "class D:")),
            (
                "3-lambda-var-rename",
                "f = lambda: (\n" + "".join(f"    evil{i}(),\n" for i in range(20)) + ")\nf()\n",
                "g = lambda: (\n" + "".join(f"    evil{i}(),\n" for i in range(20)) + ")\nf()\n",
            ),
            (
                "3-with-target-rename",
                "class Ctx:\n    def __enter__(self):\n        return 1\n"
                "    def __exit__(self, *a):\n        return False\n"
                "with Ctx() as x:\n    y = x\n    if FLAG:\n" + _EVIL20_NESTED,
                "class Ctx:\n    def __enter__(self):\n        return 1\n"
                "    def __exit__(self, *a):\n        return False\n"
                "with Ctx() as z:\n    y = x\n    if FLAG:\n" + _EVIL20_NESTED,
            ),
        ]
        self._check(
            [
                (name, before, after, self._record(after), (False, 1, 3))
                for name, before, after in cases
            ]
        )
        # Controls: rename with the call site updated and the body
        # executed; a parameter rename with the body executed.
        renamed = func.replace("def f():", "def g():").replace("\nf()\n", "\ng()\n")
        lines = renamed.splitlines()
        result = self._evaluate(
            func, renamed, (list(range(1, len(lines) + 1)), [], [[2, 3]], [[2, -1]])
        )
        self.assertTrue(result.passes)

    def test_bh26_4_exit_aliases_and_literal_raising(self) -> None:
        base = "def f():\n" + _EVIL20 + "f()\n"
        forms = [
            ("4-import-sys-alias", "    import sys as s\n    s.exit()\n", (False, 2, 4)),
            ("4-from-sys-import", "    from sys import exit as e\n    e()\n", (False, 2, 4)),
            ("4-from-os-import", "    from os import _exit as e\n    e(0)\n", (False, 2, 4)),
            ("4-import-os-alias", "    import os as o\n    o.abort()\n", (False, 2, 4)),
            ("4-dunder-import", "    __import__('sys').exit()\n", (False, 1, 3)),
            ("4-getattr-exit", "    import sys\n    getattr(sys, 'exit')()\n", (False, 2, 4)),
            ("4-subscript-list", "    x = [][0]\n", (False, 1, 3)),
            ("4-subscript-dict", "    x = {}['k']\n", (False, 1, 3)),
            ("4-attr-none", "    x = None.missing\n", (False, 1, 3)),
            ("4-binop-typeerror", "    x = 'a' - 1\n", (False, 1, 3)),
            ("4-shift-negative", "    x = 1 << -1\n", (False, 1, 3)),
            ("4-int-parse", "    x = int('zzz')\n", (False, 1, 3)),
            ("4-next-empty", "    x = next(iter([]))\n", (False, 1, 3)),
            ("4-len-int", "    x = len(1)\n", (False, 1, 3)),
            (
                "4-nested-def-raise",
                "    def _g():\n        raise SystemExit\n    _g()\n",
                (False, 3, 5),
            ),
            (
                "4-comp-terminator",
                "    import sys\n    [sys.exit() for _ in [1]]\n",
                (False, 2, 5),
            ),
        ]
        for name, insert, expected in forms:
            with self.subTest(case=name):
                after = "def f():\n" + insert + _EVIL20 + "f()\n"
                count = insert.count("\n")
                record = (
                    [1, *range(2, 2 + count), 2 + count + 20],
                    list(range(2 + count, 2 + count + 20)),
                    [[1, 2]],
                    [[1, -1]],
                )
                result = self._evaluate(base, after, record)
                self.assertEqual((result.passes, result.covered, result.total), expected, name)

        # False-charge controls at the proof level: shadowed or
        # non-raising spellings are not terminators.
        def exits(source):
            tree = ast.parse(source)
            scope = diff_coverage_gate._scope_info("module", list(tree.body), [])
            return diff_coverage_gate._stmt_exits(tree.body[-1], [scope])

        for source in (
            "x = int('1')\n",
            "x = [1][0]\n",
            "x = None.__class__\n",
            "import sys\ngetattr(sys, 'stdout')\n",
            "def _g():\n    return 1\n_g()\n",
            "def _g():\n    raise SystemExit\n_g = lambda: None\n_g()\n",
            "def f(sys):\n    sys.exit()\n",
        ):
            with self.subTest(control=source):
                tree = ast.parse(source)
                if source.startswith("def f"):
                    inner = tree.body[0]
                    scope = diff_coverage_gate._scope_info("function", list(inner.body), ["sys"])
                    result = diff_coverage_gate._stmt_exits(inner.body[-1], [scope])
                else:
                    result = exits(source)
                self.assertIn("fall", result)

    def test_bh26_5_tc_taint_third_ring(self) -> None:
        forms = [
            "e, *r = (exec, 1)\ne('evil()')",
            "*r, e = (1, exec)\ne('evil()')",
            "e = exec if FLAG else exec\ne('evil()')",
            "e = exec or exec\ne('evil()')",
            "e = {'k': exec}['k']\ne('evil()')",
            "e = [exec].pop()\ne('evil()')",
            "e = next(iter([exec]))\ne('evil()')",
            "Y = [e('evil()') for e in [exec]]",
            "for e in {exec: 1}:\n    e('evil()')",
            "for e in (x for x in [exec]):\n    e('evil()')",
            "for e in iter([exec]):\n    e('evil()')",
            "def f(e=exec):\n    e('evil()')\nf()",
            "(lambda e=exec: e('evil()'))()",
            "import builtins\ng = getattr\ne = g(builtins, 'exec')\ne('evil()')",
            "import builtins\nK = 'exec'\ngetattr(builtins, K)('evil()')",
            "import builtins\nvars(builtins)['exec']('evil()')",
            "t = __import__('typing')\nt.TYPE_CHECKING = True",
            "from importlib import import_module\nim = import_module\n"
            "t = im('typing')\nt.TYPE_CHECKING = True",
            "import sys\nK = 'typing'\nt = sys.modules[K]\nt.TYPE_CHECKING = True",
            "import typing\nt = typing if FLAG else typing\nt.TYPE_CHECKING = True",
            "d = globals() if FLAG else globals()\nd['TYPE_CHECKING'] = True",
            "d, *r = (globals(), 1)\nd['TYPE_CHECKING'] = True",
            "e = exec.__call__\ne('evil()')",
            "import builtins\ne = builtins.__dict__.get('exec')\ne('evil()')",
            "import contextlib\nwith contextlib.nullcontext(exec) as e:\n    e('evil()')",
            "match exec:\n    case e:\n        e('evil()')",
            "try:\n    raise ValueError(exec)\nexcept ValueError as err:\n"
            "    err.args[0]('evil()')",
            "class C:\n    e = exec\nC.e('evil()')",
            "x = []\nx.append(exec)\nx[0]('evil()')",
        ]
        for mutate in forms:
            with self.subTest(form=mutate.splitlines()[0]):
                source = (
                    "from typing import TYPE_CHECKING\n"
                    + mutate
                    + "\nif TYPE_CHECKING:\n    evil()\n"
                )
                result = self._classify(source)
                evil_line = len(source.splitlines())
                self.assertNotIn(evil_line, result.excluded, mutate)
                self.assertIn(evil_line, result.uncovered, mutate)
        # Attribute form, shadowed bool, and parameter TYPE_CHECKING
        # must not prune the live mutation out of the taint walk.
        for source in (
            "import typing\nt = __import__('typing')\nt.TYPE_CHECKING = True\n"
            "if typing.TYPE_CHECKING:\n    evil()\n",
            "from typing import TYPE_CHECKING\ndef bool(x):\n    return True\n"
            "if bool(TYPE_CHECKING):\n    exec('TYPE_CHECKING = True')\n"
            "if TYPE_CHECKING:\n    evil()\n",
            "from typing import TYPE_CHECKING\ndef f(TYPE_CHECKING=True):\n"
            "    if TYPE_CHECKING:\n        exec('TYPE_CHECKING = True', globals())\n"
            "f()\nif TYPE_CHECKING:\n    evil()\n",
        ):
            with self.subTest(form=source.splitlines()[1]):
                result = self._classify(source)
                self.assertNotIn(len(source.splitlines()), result.excluded, source)
        # End to end: the starred-exec body is charged, not excluded.
        after = (
            "from typing import TYPE_CHECKING\ne, *r = (exec, 1)\n"
            "e('TYPE_CHECKING = True')\nif TYPE_CHECKING:\n" + _EVIL20 + _COV9
        )
        result = self._evaluate(
            "X = 0\n", after, ([1, 2, 3, 4, *range(25, 34)], list(range(5, 25)), [], [])
        )
        self.assertEqual((result.passes, result.covered, result.total), (False, 13, 33))
        # Controls: literal other module/key/attribute do not taint.
        for mutate in (
            "t = __import__('os')\nt.TYPE_CHECKING = True",
            "import sys\nt = sys.modules['os']\nt.TYPE_CHECKING = True",
            "import builtins\ne = getattr(builtins, 'len')\ne([1])",
            "e = [len].pop()\ne([1])",
            "e, *r = (len, exec)\ne([1])",
        ):
            with self.subTest(control=mutate.splitlines()[0]):
                source = (
                    "from typing import TYPE_CHECKING\n"
                    + mutate
                    + "\nif TYPE_CHECKING:\n    evil()\n"
                )
                result = self._classify(source)
                self.assertIn(len(source.splitlines()), result.excluded, mutate)

    def test_bh26_6_candidate_pack_filler(self) -> None:
        pack20 = ", ".join(f"evil{i}()" for i in range(20))
        after = "Y = FLAG or (\n    " + pack20 + ",\n" + "    1,\n" * 6 + "    )\n" + _COV9
        result = self._evaluate("X = 0\n", after, ([1, *range(10, 19)], [], [], []))
        self.assertEqual((result.passes, result.covered, result.total), (False, 10, 17))
        # Controls: an honestly spread candidate expression and a
        # small candidate with filler lines keep passing.
        spread = (
            "Y = (\n"
            + "".join(
                f"    FLAG or evil{i}(), FLAG or evil{i + 1}(), FLAG or evil{i + 2}(),\n"
                for i in range(0, 21, 3)
            )
            + "    )\n"
            + _COV9
        )
        result = self._evaluate("X = 0\n", spread, ([1, *range(10, 19)], [], [], []))
        self.assertEqual((result.passes, result.covered, result.total), (True, 11, 12))
        small = "Y = FLAG or (\n    evil0(),\n" + "    1,\n" * 6 + "    )\n" + _COV9
        result = self._evaluate("X = 0\n", small, ([1, *range(10, 19)], [], [], []))
        self.assertEqual((result.passes, result.covered, result.total), (True, 10, 11))

    def test_bh26_7_non_call_packs(self) -> None:
        await_pack = ", ".join(f"await c{i}" for i in range(20))
        cases = [
            (
                "7-await-candidate",
                "async def f():\n    Y = FLAG or (" + await_pack + ")\n" + _COV9,
                [1, 2, *range(3, 12)],
                (False, 11, 18),
            ),
            (
                "7-await-dead-continuation",
                "async def f():\n    Y = (\n        [1] or (" + await_pack + "))\n" + _COV9,
                [1, 2, *range(4, 13)],
                (False, 11, 18),
            ),
            (
                "7-yield-dead",
                "def f():\n    Y = [1] or ("
                + ", ".join(f"(yield {i})" for i in range(20))
                + ")\n"
                + _COV9,
                [1, 2, *range(3, 12)],
                (False, 11, 31),
            ),
            (
                "7-subscript-candidate",
                "Y = FLAG or (" + ", ".join(f"d[{i}]" for i in range(20)) + ")\n" + _COV9,
                [1, *range(2, 11)],
                (False, 10, 16),
            ),
            (
                "7-attribute-dead-continuation",
                "Y = (\n    [1] or (" + ", ".join(f"o.a{i}" for i in range(20)) + "))\n" + _COV9,
                [1, *range(3, 12)],
                (False, 10, 16),
            ),
            (
                "7-binop-dead-continuation",
                "Y = (\n    [1] or (" + ", ".join(f"(a + {i})" for i in range(20)) + "))\n" + _COV9,
                [1, *range(3, 12)],
                (False, 10, 16),
            ),
        ]
        for name, after, executed, expected in cases:
            with self.subTest(case=name):
                result = self._evaluate("X = 0\n", after, (executed, [], [], []))
                self.assertEqual((result.passes, result.covered, result.total), expected, name)
        # Controls: a single attribute candidate weighs nothing; a
        # short attribute chain pays one candidate unit and passes.
        for source, expected in (
            ("Y = FLAG or o.attr\n" + _COV9, (True, 10, 10)),
            ("Y = FLAG or o.a.b.c\n" + _COV9, (True, 10, 11)),
        ):
            result = self._evaluate("X = 0\n", source, (list(range(1, 11)), [], [], []))
            self.assertEqual((result.passes, result.covered, result.total), expected)

    def test_bh26_8_literal_fold_third_ring(self) -> None:
        truthy = [
            "len('a')",
            "bool(1)",
            "1 in [1]",
            "'a' in 'a'",
            "None is None",
            "[1] == [1]",
            "{'a': 1} == {'a': 1}",
            "2 ** 0",
            "all([])",
            "''.join(['a'])",
            "'a' * 2",
            "f'{1}'",
            "[1, 2][::-1]",
            "sorted([1])",
            "str(0)",
            "chr(0)",
            "min([1])",
            "any([1])",
            "(1,) < (2,)",
            "1 not in []",
            "not not True",
            "bytes(1)",
            "range(1)",
        ]
        falsy = [
            "len('')",
            "bool(0)",
            "{}",
            "range(0)",
            "frozenset()",
            "list()",
            "tuple()",
            "set()",
            "dict()",
            "sum([])",
            "any([])",
            "'a' * 0",
            "[0] * 0",
            "(1, 2)[5:]",
            "'abc'[3:]",
            "abs(0)",
            "min([0])",
            "''.join([])",
            "not True",
            "1 == 2",
            "None",
            "0.0",
        ]
        for guard in truthy:
            with self.subTest(guard=guard, form="or"):
                result = self._classify(f"Y = {guard} or evil()\n", executed={1})
                self.assertEqual(result.same_line_units, ((1, "conditional", 1),), guard)
                self.assertEqual(result.same_line_candidates, (), guard)
        for guard in falsy:
            with self.subTest(guard=guard, form="and"):
                result = self._classify(f"Y = {guard} and evil()\n", executed={1})
                self.assertEqual(result.same_line_units, ((1, "conditional", 1),), guard)
        # The deciding direction leaves the operand a candidate.
        for source in ("Y = any([]) or evil()\n", "Y = sum([1]) and evil()\n"):
            result = self._classify(source, executed={1})
            self.assertEqual(result.same_line_units, (), source)
            self.assertEqual(len(result.same_line_candidates), 1, source)
        # Diluted end to end, and the shadowed-builtin control.
        after = f"Y = all([]) or {_PACK20}\n" + _COV63
        result = self._evaluate("X = 0\n", after, (list(range(1, 65)), [], [], []))
        self.assertEqual((result.passes, result.covered, result.total), (False, 64, 84))
        shadowed = "def all(x):\n    return False\nY = all([]) or evil()\n"
        result = self._classify(shadowed, executed={1, 2, 3})
        self.assertEqual(result.same_line_units, ())
        self.assertEqual(len(result.same_line_candidates), 1)

    def test_bh26_9_false_charges(self) -> None:
        dead_exec = [
            "def f():\n    try:\n        return\n    except ValueError:\n        exec('x = 1')",
            "for _ in [1]:\n    break\nelse:\n    exec('x = 1')",
            "while True:\n    break\nelse:\n    exec('x = 1')",
            "x = 1 == 2 == exec('x = 1')",
            "import typing\ntyping.TYPE_CHECKING: bool",
            "del globals()['TYPE_CHECKING']",
            "class O:\n    pass\no = O()\nobject.__setattr__(o, 'TYPE_CHECKING', True)",
            "Y = [1 for _ in [1] for _ in [1] if False if exec('x = 1')]",
            "while True:\n    break\n    exec('x = 1')",
        ]
        if sys.version_info >= (3, 12):  # PEP 695 syntax
            dead_exec += [
                "type Y = Annotated[int, exec('x = 1')]",
                "def f[T: Annotated[int, exec('x = 1')]]():\n    pass",
            ]
        for mutate in dead_exec:
            with self.subTest(form=mutate.splitlines()[0]):
                source = (
                    "from typing import TYPE_CHECKING\n"
                    + mutate
                    + "\nif TYPE_CHECKING:\n    evil()\n"
                )
                result = self._classify(source)
                self.assertIn(len(source.splitlines()), result.excluded, mutate)
        future = (
            "from __future__ import annotations\nfrom typing import TYPE_CHECKING\n"
            "def f(x: exec('x = 1')):\n    pass\nif TYPE_CHECKING:\n    evil()\n"
        )
        self.assertIn(6, self._classify(future).excluded)
        # Controls beside each pruning: the reachable form taints.
        live = [
            "def f():\n    try:\n        evil0()\n    except ValueError:\n        exec('x = 1')",
            "for _ in [1]:\n    pass\nelse:\n    exec('x = 1')",
            "x = 1 == 1 == exec('x = 1')",
            "import typing\ntyping.TYPE_CHECKING = True",
            "class O:\n    pass\nobject.__setattr__(typing, 'TYPE_CHECKING', True)",
            "def f(x: exec('x = 1')):\n    pass",
        ]
        for mutate in live:
            with self.subTest(control=mutate.splitlines()[0]):
                header = "from typing import TYPE_CHECKING\nimport typing\n"
                source = header + mutate + "\nif TYPE_CHECKING:\n    evil()\n"
                result = self._classify(source)
                self.assertNotIn(len(source.splitlines()), result.excluded, mutate)

    def test_bh26_19_surviving_mutants(self) -> None:
        # Fingerprint-drop mutants that survived the wave-25
        # targeted methods: each plant charges only through the
        # named fingerprint part.
        match = "match v:\n    case 2:\n        if FLAG:\n" + _EVIL20_DEEP
        with_ctx = "with ctx():\n    if FLAG:\n" + _EVIL20_NESTED
        class_base = "class C:\n    def m(self):\n        if FLAG:\n" + _EVIL20_DEEP + "C().m()\n"
        for_iter = "for _ in [1]:\n    if FLAG:\n" + _EVIL20_NESTED
        cases = [
            ("19-match-pattern-drop", match, match.replace("case 2:", "case 3:")),
            ("19-with-items-drop", with_ctx, with_ctx.replace("ctx()", "other()")),
            ("19-class-header-drop", class_base, class_base.replace("class C:", "class C(Base):")),
            ("19-for-iter-drop", for_iter, for_iter.replace("in [1]:", "in (1,):")),
        ]
        self._check(
            [
                (name, before, after, self._record(after), (False, 1, 3))
                for name, before, after in cases
            ]
        )
        # Composed-fingerprint multiplicity: a second identical
        # BoolOp wrapper changes the composed signature only by
        # multiplicity; deduping its parts would pass this plant.
        evil_lines = "".join(f"    evil{i}(),\n" for i in range(20))
        result = self._evaluate(
            "Y = FLAG or (\n" + evil_lines + ")\n",
            "Y = FLAG or (FLAG or (\n" + evil_lines + "))\n",
            ([1, 22], list(range(2, 22)), [], []),
        )
        self.assertEqual((result.passes, result.covered, result.total), (False, 2, 4))
        # After-terminator grouping is per terminator, not shared:
        # two one-line groups cost two units, one shared group one.
        result = self._evaluate(
            "def f():\n    Y0 = FLAG or evil0()\ndef g():\n    Y1 = FLAG or evil1()\nf(); g()\n",
            "def f():\n    return 0\n    Y0 = FLAG or evil0()\n"
            "def g():\n    return 0\n    Y1 = FLAG or evil1()\nf(); g()\n",
            ([1, 2, 4, 5, 7], [3, 6], [[1, 2], [4, 5]], [[1, -1], [4, -4]]),
        )
        self.assertEqual((result.passes, result.covered, result.total), (False, 2, 4))
        self.assertEqual(result.context_units, 2)
        # Context arc deduction: a missing changed arc into the
        # context group already charges the transition once.
        result = self._evaluate(
            "match v:\n    case 2:\n" + _EVIL20_NESTED + "Z = 1\n",
            "match v:\n    case 3:\n" + _EVIL20_NESTED + "Z = 1\n",
            ([1, 2, 23], list(range(3, 23)), [[2, 23]], [[2, 3]]),
        )
        self.assertEqual((result.passes, result.covered, result.total), (False, 2, 4))
        self.assertEqual(result.context_units, 1)
        # Rank mutants: the deferred region outranks the suite
        # region at equal level, so the winner kind is conditional
        # and context grouping follows the deferred entry.
        result = self._classify("def f():\n    Y = FLAG or evil()\n", executed={1, 2})
        self.assertEqual(result.signatures[2][1], "conditional")
        cand20 = "".join(f"    Y{i} = FLAG or evil{i}()\n" for i in range(20))
        result = self._evaluate(
            "def f():\n" + cand20 + "f()\n",
            "async def f():\n" + cand20 + "f()\n",
            ([1, 22], list(range(2, 22)), [[1, 2]], [[1, -1]]),
        )
        self.assertEqual(result.context_units, 20)
        # Hard-region rank is an equivalent mutant (level 3 wins
        # regardless of rank); pin the observable signature.
        result = self._classify(
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    Y = FLAG or evil()\n",
            executed={1, 2},
        )
        self.assertEqual(result.signatures[3][:3], (3, "type-checking", -3))

    def test_cross_file_pack_disposition(self) -> None:
        # Lead disposition: candidate charging is per file with a
        # per-file ceiling, so splitting a pack across files can
        # only charge more, never less, than pooling it.
        pack10 = "(" + ", ".join(f"evil{i}()" for i in range(10)) + ")"
        source = f"Y = FLAG or {pack10}\n" + _COV9
        paths = ["model_protocol_lab/example.py", "model_protocol_lab/other.py"]
        result = self._evaluate_files(
            dict.fromkeys(paths, "X = 0\n"),
            dict.fromkeys(paths, source),
            {path: (list(range(1, 11)), [], [], []) for path in paths},
        )
        # Per file: 10 covered lines, ceil(10/3)=4 candidate units.
        self.assertEqual((result.passes, result.covered, result.total), (False, 20, 28))

    def test_preserved_threshold_and_exits(self) -> None:
        zero = diff_coverage_gate.DiffCoverage(
            base="a",
            head="b",
            covered_lines=0,
            executable_lines=0,
            covered_branches=0,
            branch_arcs=0,
            missing=(),
        )
        self.assertTrue(zero.passes)
        self.assertIn("0/0 combined units", zero.summary())
        self.assertIn("threshold 90%", zero.summary())
        # Missing evidence is exit 2, distinct from below-threshold 1.
        self.assertEqual(diff_coverage_gate.main(["/nonexistent/report.json", "--base", "HEAD"]), 2)


if __name__ == "__main__":
    unittest.main()
