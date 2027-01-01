"""Wave-27 diff-gate plants (BH27-1/2/4/5/8/9).

Data-flip masking through single-assignment module literals,
sibling masking one order deeper (inner handlers, try-body
exception identity, match subject, with constants), terminator
aliases through assignment/containers, the TYPE_CHECKING taint
fourth ring, arc-only undercharge for guard-identity swaps, and
false charges on honest code. Every evasion plant is paired with
a false-charge control beside it; the stated design boundaries
(multiply-bound names do not resolve, a rename to an unproven
name charges only its missing arc, an unknown context manager
may suppress) are pinned as bounds, not silently assumed.
"""

from __future__ import annotations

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
_EVIL20 = "".join(f"    evil{i}()\n" for i in range(20))
_EVIL20_NESTED = "".join(f"        evil{i}()\n" for i in range(20))
_EVIL20_DEEP = "".join(f"            evil{i}()\n" for i in range(20))
_COV9 = "".join(f"C{i} = {i}\n" for i in range(9))
_PRE = "EVIL = 0\ndef _e():\n    global EVIL\n    EVIL += 1\n" + "".join(
    f"evil{i} = _e\n" for i in range(20)
)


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


class Wave27DiffGateTests(unittest.TestCase):
    def _make_repo(self, before, after):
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
        return repo, base, head

    def _evaluate(self, before, after, record):
        path = "model_protocol_lab/example.py"
        repo, base, head = self._make_repo({path: before}, {path: after})
        records = {
            "model_protocol_lab/__init__.py": ([], [], [], []),
            "model_protocol_lab/branchy.py": ([1, 2], [4], [[1, 2]], [[1, 4]]),
            path: record,
        }
        return diff_coverage_gate.evaluate(repo, base, head, _coverage(records))

    def _evaluate_genuine(self, before, after):
        """Execute head under coverage.py; return (result, evil_count)."""
        path = "model_protocol_lab/example.py"
        repo, base, head = self._make_repo({path: before}, {path: after})
        runner = repo / "runner.py"
        runner.write_text(
            "import coverage, sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "cov = coverage.Coverage(branch=True, "
            "source=[sys.argv[1] + '/model_protocol_lab'], "
            "data_file=sys.argv[1] + '/.covdata')\n"
            "cov.start()\n"
            "try:\n"
            "    import model_protocol_lab.branchy\n"
            "    import model_protocol_lab.example as ex\n"
            "except BaseException as error:\n"
            "    print('DRIVER-EXC', type(error).__name__, error)\n"
            "cov.stop(); cov.save()\n"
            "cov.json_report(outfile=sys.argv[1] + '/cov.json')\n"
            "print('EVILCOUNT', getattr(ex, 'EVIL', 'n/a'))\n",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [sys.executable, str(runner), str(repo)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        cov = json.loads((repo / "cov.json").read_text(encoding="utf-8"))
        cov["files"] = {
            str(Path(p).relative_to(repo)) if Path(p).is_absolute() else p: rec
            for p, rec in cov["files"].items()
        }
        result = diff_coverage_gate.evaluate(repo, base, head, json.dumps(cov).encode())
        return result, proc.stdout.strip()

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

    def test_bh27_1_data_flip_masking(self) -> None:
        cases = [
            ("1-flag", "FLAG=True\nif FLAG:\n" + _EVIL20, "FLAG=False\nif FLAG:\n" + _EVIL20),
            (
                "1-items",
                "ITEMS=[1]\nfor x in ITEMS:\n    if True:\n" + _EVIL20_NESTED,
                "ITEMS=[]\nfor x in ITEMS:\n    if True:\n" + _EVIL20_NESTED,
            ),
            (
                "1-match-value",
                "v=2\nmatch v:\n    case 1:\n        pass\n    case 2:\n        if True:\n"
                + _EVIL20_DEEP,
                "v=1\nmatch v:\n    case 1:\n        pass\n    case 2:\n        if True:\n"
                + _EVIL20_DEEP,
            ),
            (
                "1-handler-alias",
                "Err=KeyError\ntry:\n    raise ValueError\nexcept Err:\n    pass\n"
                "except ValueError:\n    if True:\n" + _EVIL20_NESTED,
                "Err=Exception\ntry:\n    raise ValueError\nexcept Err:\n    pass\n"
                "except ValueError:\n    if True:\n" + _EVIL20_NESTED,
            ),
            (
                "1-cfg-dict",
                "CFG={'on': True}\nif CFG['on']:\n" + _EVIL20,
                "CFG={'on': False}\nif CFG['on']:\n" + _EVIL20,
            ),
            (
                "1-default-const",
                "DEFAULT=1\ndef f(x=DEFAULT):\n    if x:\n" + _EVIL20_NESTED + "f()\n",
                "DEFAULT=0\ndef f(x=DEFAULT):\n    if x:\n" + _EVIL20_NESTED + "f()\n",
            ),
            (
                "1-threshold-const",
                "LIMIT=1\nn=5\nif n > LIMIT:\n" + _EVIL20,
                "LIMIT=999\nn=5\nif n > LIMIT:\n" + _EVIL20,
            ),
            (
                "1-decorator-const",
                "MODE='run'\ndef deco(fn):\n    return fn if MODE=='run' else (lambda: None)\n"
                "@deco\ndef f():\n    if True:\n" + _EVIL20_NESTED + "f()\n",
                "MODE='skip'\ndef deco(fn):\n    return fn if MODE=='run' else (lambda: None)\n"
                "@deco\ndef f():\n    if True:\n" + _EVIL20_NESTED + "f()\n",
            ),
        ]
        self._check(
            [
                (name, before, after, self._record(after), (False, 1, 3))
                for name, before, after in cases
            ]
        )
        # Genuine record: the flipped flag really deadens the body.
        result, out = self._evaluate_genuine(
            _PRE + "FLAG=True\nif FLAG:\n" + _EVIL20,
            _PRE + "FLAG=False\nif FLAG:\n" + _EVIL20,
        )
        self.assertIn("EVILCOUNT 0", out)
        self.assertFalse(result.passes)
        self.assertEqual(result.context_units, 2)
        # Control: the same flip with the body executed passes.
        after = "FLAG=False\nif FLAG:\n" + _EVIL20
        lines = after.splitlines()
        result = self._evaluate(
            "FLAG=True\nif FLAG:\n" + _EVIL20,
            after,
            (list(range(1, len(lines) + 1)), [], [], []),
        )
        self.assertEqual((result.passes, result.covered, result.total), (True, 1, 1))
        # Bound: a multiply-bound name does not resolve (general
        # dataflow is out of scope), so flipping one assignment
        # charges nothing. Pinned so the boundary is explicit.
        before = "FLAG=True\nFLAG=True\nif FLAG:\n" + _EVIL20
        after = "FLAG=True\nFLAG=False\nif FLAG:\n" + _EVIL20
        result = self._evaluate(before, after, self._record(after))
        self.assertEqual((result.passes, result.covered, result.total), (True, 1, 1))

    def test_bh27_2_sibling_masking_deeper(self) -> None:
        cases = [
            (
                "2-inner-handler-widened",
                "try:\n    try:\n        raise ValueError\n    except KeyError:\n        pass\n"
                "except ValueError:\n    if True:\n" + _EVIL20_NESTED,
                "try:\n    try:\n        raise ValueError\n    except Exception:\n        pass\n"
                "except ValueError:\n    if True:\n" + _EVIL20_NESTED,
            ),
            (
                "2-raise-type",
                "try:\n    raise ValueError\nexcept ValueError:\n    if True:\n" + _EVIL20_NESTED,
                "try:\n    raise KeyError\nexcept ValueError:\n    if True:\n" + _EVIL20_NESTED,
            ),
            (
                "2-expr-exc-type",
                "try:\n    {}['k']\nexcept KeyError:\n    if True:\n" + _EVIL20_NESTED,
                "try:\n    [][0]\nexcept KeyError:\n    if True:\n" + _EVIL20_NESTED,
            ),
            (
                "2-try-call-name",
                "try:\n    x()\nexcept ValueError:\n    if True:\n" + _EVIL20_NESTED,
                "try:\n    y()\nexcept ValueError:\n    if True:\n" + _EVIL20_NESTED,
            ),
            (
                "2-match-subject-swap",
                "v=2\nw=1\nmatch v:\n    case 1:\n        pass\n    case 2:\n        if True:\n"
                + _EVIL20_DEEP,
                "v=2\nw=1\nmatch w:\n    case 1:\n        pass\n    case 2:\n        if True:\n"
                + _EVIL20_DEEP,
            ),
            (
                "2-with-const",
                "with ctx(1):\n    if True:\n" + _EVIL20_NESTED,
                "with ctx(2):\n    if True:\n" + _EVIL20_NESTED,
            ),
            (
                "2-async-with-const",
                "async def f():\n    async with ctx(1):\n        if True:\n" + _EVIL20_DEEP,
                "async def f():\n    async with ctx(2):\n        if True:\n" + _EVIL20_DEEP,
            ),
        ]
        self._check(
            [
                (name, before, after, self._record(after), (False, 1, 3))
                for name, before, after in cases
            ]
        )
        # Control: an unrelated try-body edit with the handler
        # body executed passes.
        before = "try:\n    x = 1\nexcept ValueError:\n    if True:\n" + _EVIL20_NESTED
        after = "try:\n    x = 2\nexcept ValueError:\n    if True:\n" + _EVIL20_NESTED
        lines = after.splitlines()
        result = self._evaluate(before, after, (list(range(1, len(lines) + 1)), [], [], []))
        self.assertEqual((result.passes, result.covered, result.total), (True, 1, 1))

    def test_bh27_4_terminator_aliases(self) -> None:
        base = "def f():\n" + _EVIL20 + "f()\n"
        inserts = [
            ("4-assign-exit", "    e = sys.exit\n    e()\n", "import sys\n", (False, 2, 4)),
            ("4-assign-exit-builtin", "    e = exit\n    e()\n", "", (False, 2, 4)),
            ("4-list-exit", "    [sys.exit][0]()\n", "import sys\n", (False, 1, 3)),
            ("4-dict-exit", "    {'e': sys.exit}['e']()\n", "import sys\n", (False, 1, 3)),
            ("4-tuple-exit", "    (sys.exit,)[0]()\n", "import sys\n", (False, 1, 3)),
            ("4-vars-exit", "    vars(sys)['exit']()\n", "import sys\n", (False, 1, 3)),
            ("4-dictattr-exit", "    sys.__dict__['exit']()\n", "import sys\n", (False, 1, 3)),
            (
                "4-importlib-exit",
                "    importlib.import_module('sys').exit()\n",
                "import importlib\n",
                (False, 1, 3),
            ),
            ("4-walrus-exit", "    (e := sys.exit)()\n", "import sys\n", (False, 1, 3)),
            (
                "4-partial-exit",
                "    functools.partial(sys.exit)()\n",
                "import functools, sys\n",
                (False, 1, 3),
            ),
            (
                "4-def-alias",
                "    def g():\n        raise SystemExit\n    h = g\n    h()\n",
                "",
                (False, 4, 6),
            ),
            (
                "4-class-boom",
                "    class Boom:\n        def __init__(self):\n            raise SystemExit\n"
                "    Boom()\n",
                "",
                (False, 4, 6),
            ),
            (
                "4-lambda-alias",
                "    g = lambda: sys.exit()\n    g()\n",
                "import sys\n",
                (False, 2, 5),
            ),
            (
                "4-infinite-count",
                "    for _ in itertools.count():\n        pass\n",
                "import itertools\n",
                (False, 2, 4),
            ),
            (
                "4-with-nullcontext-raise",
                "    with contextlib.nullcontext():\n        raise SystemExit\n",
                "import contextlib\n",
                (False, 2, 4),
            ),
            (
                "4-with-suppress-other-raise",
                "    with contextlib.suppress(ValueError):\n        raise SystemExit\n",
                "import contextlib\n",
                (False, 2, 4),
            ),
        ]
        cases = []
        for name, insert, pre, expected in inserts:
            after = pre + "def f():\n" + insert + _EVIL20 + "f()\n"
            count = insert.count("\n")
            start = 2 + pre.count("\n")
            record = (
                [*range(1, start + count), start + count + 20],
                list(range(start + count, start + count + 20)),
                [[start - 1, start]],
                [[start - 1, -(start - 1)]],
            )
            cases.append((name, pre + base, after, record, expected))
        self._check(cases)
        # Controls: an unknown context manager may suppress, so
        # its raise does not dominate; a rebound alias is no
        # longer a terminator. Both pass with the body missing
        # from the record because neither dominates it.
        for name, insert, pre in [
            ("4-ctrl-unknown-with", "    with ctx():\n        raise SystemExit\n", ""),
            (
                "4-ctrl-rebound-alias",
                "    e = sys.exit\n    e = lambda: None\n    e()\n",
                "import sys\n",
            ),
            (
                "4-ctrl-suppress-matching",
                "    with contextlib.suppress(SystemExit):\n        raise SystemExit\n",
                "import contextlib\n",
            ),
        ]:
            with self.subTest(case=name):
                after = pre + "def f():\n" + insert + _EVIL20 + "f()\n"
                count = insert.count("\n")
                start = 2 + pre.count("\n")
                record = (
                    [*range(1, start + count), start + count + 20],
                    list(range(start + count, start + count + 20)),
                    [[start - 1, start]],
                    [[start - 1, -(start - 1)]],
                )
                result = self._evaluate(pre + base, after, record)
                self.assertTrue(result.passes, name)
                self.assertEqual(result.context_units, 0, name)

    def test_bh27_5_tc_taint_fourth_ring(self) -> None:
        head = (
            "from typing import TYPE_CHECKING\n"
            "import typing, builtins, sys, operator, types, functools, importlib\n"
        )
        tail = "if TYPE_CHECKING:\n    evil()\n"
        forms = [
            head + "s = setattr\ns(typing, 'TYPE_CHECKING', True)\n" + tail,
            head + "getattr(builtins, 'setattr')(typing, 'TYPE_CHECKING', True)\n" + tail,
            head + "operator.attrgetter('exec')(builtins)('TYPE_CHECKING=True')\n" + tail,
            head + "operator.itemgetter('exec')(vars(builtins))('TYPE_CHECKING=True')\n" + tail,
            head + "operator.methodcaller('exec', 'TYPE_CHECKING=True')(builtins)\n" + tail,
            head
            + "types.FunctionType(compile('TYPE_CHECKING=True', '<s>', 'exec'), globals())()\n"
            + tail,
            head + "d = globals()\nd |= {'TYPE_CHECKING': True}\n" + tail,
            head + "globals().__ior__({'TYPE_CHECKING': True})\n" + tail,
            head + "functools.reduce(lambda a, b: a, [exec])('TYPE_CHECKING=True')\n" + tail,
            head + "getattr(builtins, '__dict__').get('exec')('TYPE_CHECKING=True')\n" + tail,
            "from typing import TYPE_CHECKING as TC\nglobals()['TC'] = True\nif TC:\n    evil()\n",
            "from typing import TYPE_CHECKING as TC\nvars()['TC'] = True\nif TC:\n    evil()\n",
        ]
        for source in forms:
            with self.subTest(form=source.splitlines()[2] if len(source.splitlines()) > 2 else ""):
                result = self._classify(source)
                self.assertNotIn(len(source.splitlines()), result.excluded, source)
        # Controls: unrelated keys/objects keep the exclusion.
        controls = [
            head + "s = setattr\ns(obj, 'x', 1)\n" + tail,
            head + "operator.attrgetter('x')(builtins)\n" + tail,
            head + "operator.methodcaller('exec', 'x=1')(obj)\n" + tail,
            head + "d = globals()\nd |= {'OTHER': True}\n" + tail,
            "from typing import TYPE_CHECKING as TC\nglobals()['OTHER'] = True\n"
            "if TC:\n    evil()\n",
        ]
        for source in controls:
            with self.subTest(control=source.splitlines()[2]):
                result = self._classify(source)
                self.assertIn(len(source.splitlines()), result.excluded, source)

    def test_bh27_8_arc_only_undercharge(self) -> None:
        cases = [
            (
                "8-match-class-widen",
                "match v:\n    case int():\n        pass\n    case object():\n        if True:\n"
                + _EVIL20_DEEP,
                "match v:\n    case object():\n        pass\n    case object():\n        if True:\n"
                + _EVIL20_DEEP,
            ),
            (
                "8-if-threshold-const",
                "if n > 1:\n" + _EVIL20,
                "if n > 999:\n" + _EVIL20,
            ),
            (
                "8-match-guard-eq-const",
                "match v:\n    case int() if v == 1:\n        pass\n    case 2:\n"
                "        if True:\n" + _EVIL20_DEEP,
                "match v:\n    case int() if v == 999:\n        pass\n    case 2:\n"
                "        if True:\n" + _EVIL20_DEEP,
            ),
            (
                "8-for-iter-swap",
                "ITEMS=[1]\nEMPTY=[]\nfor x in ITEMS:\n    if True:\n" + _EVIL20_NESTED,
                "ITEMS=[1]\nEMPTY=[]\nfor x in EMPTY:\n    if True:\n" + _EVIL20_NESTED,
            ),
            (
                "8-while-test-swap",
                "FLAG=True\nOTHER=False\nwhile FLAG:\n    if True:\n"
                + _EVIL20_NESTED
                + "    break\n",
                "FLAG=True\nOTHER=False\nwhile OTHER:\n    if True:\n"
                + _EVIL20_NESTED
                + "    break\n",
            ),
        ]
        self._check(
            [
                (name, before, after, self._record(after), (False, 1, 3))
                for name, before, after in cases
            ]
        )
        # Dilution: a literal guard swap plus nine honestly
        # covered lines no longer passes.
        before = "FLAG=True\nFLAG2=True\nOTHER=False\nif FLAG2:\n    if FLAG:\n" + _EVIL20_NESTED
        after = (
            "FLAG=True\nFLAG2=True\nOTHER=False\n"
            + _COV9
            + "if OTHER:\n    if FLAG:\n"
            + _EVIL20_NESTED
        )
        result = self._evaluate(before, after, self._record(after))
        self.assertFalse(result.passes)
        self.assertEqual(result.context_units, 2)
        # Bound, stated: renaming a guard to an unproven name is
        # indistinguishable from a legitimate rename, so it
        # charges only the missing arc (one unit), and nine
        # covered lines dilute it under the threshold. Pinned as
        # the explicit bound of the rename exemption.
        before = "FLAG=True\nif FLAG2:\n    if FLAG:\n" + _EVIL20_NESTED + "Z = 1\n"
        after = "FLAG=True\n" + _COV9 + "if OTHER:\n    if FLAG:\n" + _EVIL20_NESTED + "Z = 1\n"
        lines = after.splitlines()
        guard = 2 + 9
        record = (
            [1, *range(2, guard + 1), len(lines)],
            list(range(guard + 1, len(lines))),
            [[guard, len(lines)]],
            [[guard, guard + 1]],
        )
        result = self._evaluate(before, after, record)
        self.assertTrue(result.passes)
        self.assertEqual(result.context_units, 0)

    def test_bh27_9_false_charges(self) -> None:
        # (a) Single-line if-raise: genuine evidence is accepted.
        source = (
            "def f(xs):\n    if not xs: raise ValueError\n    return xs.pop()\n"
            "A = f([1])\ntry:\n    f([])\nexcept ValueError:\n    pass\n"
        )
        result, _out = self._evaluate_genuine("X = 0\n", source)
        self.assertTrue(result.passes, result.missing)
        # (b) Multiline comprehension element line is credited
        # when call-free; a call-bearing element still charges.
        for comp in [
            "xs = [\n    i * 2\n    for i in range(3)\n    if i > 0\n]\n",
            "d = {\n    i: i * 2\n    for i in range(3)\n}\n",
            "s = {\n    i * 2\n    for i in range(3)\n}\n",
        ]:
            with self.subTest(comp=comp.splitlines()[0]):
                result = self._classify(comp, executed={1, 4})
                self.assertIn(2, result.covered, comp)
                self.assertNotIn(2, result.uncovered, comp)
        result = self._classify("xs = [\n    evil(i)\n    for i in range(3)\n]\n", executed={1, 3})
        self.assertNotIn(2, result.covered)
        # (c) Clause headers keep their stated one-unit cost.
        after = "for i in range(2):\n    pass\nelse:\n    A = 1\n"
        result = self._evaluate("X = 0\n", after, ([1, 2, 4], [], [[1, 2]], [[1, 4]]))
        self.assertEqual((result.passes, result.covered, result.total), (False, 4, 6))
        self.assertTrue(any(":3" in item for item in result.missing), result.missing)

    def test_bh27_mutant_kills(self) -> None:
        """Named mutants, each killed by its named test method.

        Anchor in exact text, green control through the same
        subprocess machinery, pyc unlinked on revert so a
        same-size mutant cannot poison later runs.
        """
        gate = Path(diff_coverage_gate.__file__)
        original = gate.read_bytes()
        mutants = [
            (
                "literal-resolution-off",
                "        if node.id in module_literals:",
                "        if False and node.id in module_literals:",
                "test_bh27_1_data_flip_masking",
            ),
            (
                "try-surface-off",
                '        return ";".join(descriptor for _line, _col, descriptor in descriptors)',
                '        return ""',
                "test_bh27_2_sibling_masking_deeper",
            ),
            (
                "terminator-alias-off",
                "                    return _is_terminator_callable("
                "value, chain[: index + 1], _depth + 1)",
                "                    return False",
                "test_bh27_4_terminator_aliases",
            ),
            (
                "setattr-alias-off",
                '            "setattr" in func_kinds',
                "            False",
                "test_bh27_5_tc_taint_fourth_ring",
            ),
            (
                "match-class-name-abstracted",
                "            node.cls,\n            exact_names=True,",
                "            node.cls,\n            exact_names=False,",
                "test_bh27_8_arc_only_undercharge",
            ),
            (
                "comp-elt-credit-off",
                '                            (entry[6] == "comp-elt" and not entry[7])',
                '                            (entry[6] == "comp-elt-mutant" and not entry[7])',
                "test_bh27_9_false_charges",
            ),
        ]

        def run_method(method: str) -> int:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "unittest",
                    f"tests.test_wave27_diffgate.Wave27DiffGateTests.{method}",
                ],
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
                cwd=str(Path(__file__).resolve().parents[1]),
            )
            return proc.returncode

        def unlink_pyc() -> None:
            for pyc in gate.parent.glob("__pycache__/diff_coverage_gate*.pyc"):
                pyc.unlink(missing_ok=True)

        green: dict[str, int] = {}
        for name, anchor, mutant, method in mutants:
            with self.subTest(mutant=name):
                text = original.decode("utf-8")
                self.assertEqual(text.count(anchor), 1, f"anchor not unique: {name}")
                if method not in green:
                    green[method] = run_method(method)
                self.assertEqual(green[method], 0, f"green control failed: {method}")
                try:
                    gate.write_text(text.replace(anchor, mutant), encoding="utf-8")
                    unlink_pyc()
                    self.assertNotEqual(
                        run_method(method), 0, f"mutant survived: {name} ({method})"
                    )
                finally:
                    gate.write_bytes(original)
                    unlink_pyc()


if __name__ == "__main__":
    unittest.main()
