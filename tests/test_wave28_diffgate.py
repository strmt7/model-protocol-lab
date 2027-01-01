"""Wave-28 diff-gate plants (BH28-2/3/5/9/10/13).

Literal bindings in every exactly-once syntactic home plus
cross-file constants, call-site masking, terminator aliases,
the TYPE_CHECKING taint fifth ring, match-subject rename, and
false charges/refusals on honest code. Every evasion plant is
paired with a false-charge control; genuinely undecidable
shapes (multiply-bound/computed/mutated names, a rename of an
unproven call argument, an unknown context manager, a
single-line loop body with no arc evidence) are pinned as
explicit bounds, never silently assumed.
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
_PRE = "EVIL = 0\ndef _e():\n    global EVIL\n    EVIL += 1\n" + "".join(
    f"evil{i} = _e\n" for i in range(20)
)
_LOOP = "for _i in range(2):\n    _B = _i\n"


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


class Wave28DiffGateTests(unittest.TestCase):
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

    def _evaluate_files(self, before, after, records):
        repo, base, head = self._make_repo(before, after)
        all_records = {
            "model_protocol_lab/__init__.py": ([], [], [], []),
            "model_protocol_lab/branchy.py": ([1, 2], [4], [[1, 2]], [[1, 4]]),
        }
        all_records.update(records)
        return diff_coverage_gate.evaluate(repo, base, head, _coverage(all_records))

    def _evaluate(self, before, after, record):
        path = "model_protocol_lab/example.py"
        return self._evaluate_files({path: before}, {path: after}, {path: record})

    def _evaluate_genuine(self, before, after):
        """Execute head under coverage.py; return (result, stdout).

        ``before``/``after`` are source strings for example.py or
        dicts of package-relative paths to sources.
        """
        if isinstance(before, str):
            before = {"model_protocol_lab/example.py": before}
        if isinstance(after, str):
            after = {"model_protocol_lab/example.py": after}
        repo, base, head = self._make_repo(before, after)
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

    @staticmethod
    def _record(after):
        lines = after.splitlines()
        executed = [i + 1 for i, line in enumerate(lines) if "evil" not in line and line.strip()]
        missing = [i + 1 for i, line in enumerate(lines) if "evil" in line]
        return (executed, missing, [], [])

    def _check_charges(self, cases) -> None:
        for name, before, after in cases:
            with self.subTest(case=name):
                result = self._evaluate(before, after, self._record(after))
                self.assertFalse(result.passes, (name, result.summary(), result.missing))
                self.assertGreaterEqual(result.context_units, 1, (name, result.missing))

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

    def test_bh28_2_literal_binding_homes(self) -> None:
        guard = "if FLAG:\n" + _EVIL20
        cases = [
            ("2-tuple-unpack", "FLAG, X = True, 1\n" + guard, "FLAG, X = False, 1\n" + guard),
            ("2-chained", "FLAG = OTHER = True\n" + guard, "FLAG = OTHER = False\n" + guard),
            ("2-walrus", "(FLAG := True)\n" + guard, "(FLAG := False)\n" + guard),
            (
                "2-class-attr",
                "class C:\n    FLAG = True\nif C.FLAG:\n" + _EVIL20,
                "class C:\n    FLAG = False\nif C.FLAG:\n" + _EVIL20,
            ),
            (
                "2-self-attr",
                "class C:\n    FLAG = True\n    def m(self):\n        if self.FLAG:\n"
                + _EVIL20_DEEP
                + "C().m()\n",
                "class C:\n    FLAG = False\n    def m(self):\n        if self.FLAG:\n"
                + _EVIL20_DEEP
                + "C().m()\n",
            ),
            (
                "2-simplenamespace",
                "import types\nCFG = types.SimpleNamespace(on=True)\nif CFG.on:\n" + _EVIL20,
                "import types\nCFG = types.SimpleNamespace(on=False)\nif CFG.on:\n" + _EVIL20,
            ),
            (
                "2-instance-attr",
                "class C:\n    pass\nc = C()\nc.FLAG = True\nif c.FLAG:\n" + _EVIL20,
                "class C:\n    pass\nc = C()\nc.FLAG = False\nif c.FLAG:\n" + _EVIL20,
            ),
            (
                "2-handler-tuple-alias",
                "Err = (KeyError,)\ntry:\n    raise ValueError\nexcept Err:\n    pass\n"
                "except ValueError:\n    if True:\n" + _EVIL20_NESTED,
                "Err = (Exception,)\ntry:\n    raise ValueError\nexcept Err:\n    pass\n"
                "except ValueError:\n    if True:\n" + _EVIL20_NESTED,
            ),
            (
                "2-match-dotted-value",
                "class C:\n    V = 2\nv = 2\nmatch v:\n    case 1:\n        pass\n"
                "    case C.V:\n        if True:\n" + _EVIL20_DEEP,
                "class C:\n    V = 1\nv = 2\nmatch v:\n    case 1:\n        pass\n"
                "    case C.V:\n        if True:\n" + _EVIL20_DEEP,
            ),
            (
                "2-if-true-binding",
                "if True:\n    FLAG = True\n" + guard,
                "if True:\n    FLAG = False\n" + guard,
            ),
            (
                "2-cond-expr-binding",
                "FLAG = True\nx = 1 if FLAG else 0\nif x:\n" + _EVIL20,
                "FLAG = False\nx = 1 if FLAG else 0\nif x:\n" + _EVIL20,
            ),
            (
                "2-property",
                "class C:\n    @property\n    def on(self):\n        return True\n"
                "    def m(self):\n        if self.on:\n" + _EVIL20_DEEP + "C().m()\n",
                "class C:\n    @property\n    def on(self):\n        return False\n"
                "    def m(self):\n        if self.on:\n" + _EVIL20_DEEP + "C().m()\n",
            ),
            (
                "2-dataclass-default",
                "import dataclasses\n@dataclasses.dataclass\nclass C:\n    on: bool = True\n"
                "    def m(self):\n        if self.on:\n" + _EVIL20_DEEP + "C().m()\n",
                "import dataclasses\n@dataclasses.dataclass\nclass C:\n    on: bool = False\n"
                "    def m(self):\n        if self.on:\n" + _EVIL20_DEEP + "C().m()\n",
            ),
            (
                "2-init-default",
                "class C:\n    def __init__(self, on=True):\n        self.on = on\n"
                "    def m(self):\n        if self.on:\n" + _EVIL20_DEEP + "C().m()\n",
                "class C:\n    def __init__(self, on=False):\n        self.on = on\n"
                "    def m(self):\n        if self.on:\n" + _EVIL20_DEEP + "C().m()\n",
            ),
            ("2-bool-const", "FLAG = bool(1)\n" + guard, "FLAG = bool(0)\n" + guard),
            (
                "2-dict-subscript-store",
                "CFG = {}\nCFG['on'] = True\nif CFG['on']:\n" + _EVIL20,
                "CFG = {}\nCFG['on'] = False\nif CFG['on']:\n" + _EVIL20,
            ),
            (
                "2-globals-store",
                "globals()['FLAG'] = True\n" + guard,
                "globals()['FLAG'] = False\n" + guard,
            ),
            (
                "2-enum-member",
                "import enum\nclass E(enum.Enum):\n    A = 2\nv = 2\nmatch v:\n"
                "    case 1:\n        pass\n    case E.A:\n        if True:\n" + _EVIL20_DEEP,
                "import enum\nclass E(enum.Enum):\n    A = 1\nv = 2\nmatch v:\n"
                "    case 1:\n        pass\n    case E.A:\n        if True:\n" + _EVIL20_DEEP,
            ),
        ]
        self._check_charges(cases)
        # Genuine record: tuple-unpack flip really deadens the body.
        result, out = self._evaluate_genuine(
            _PRE + "FLAG, X = True, 1\nif FLAG:\n" + _EVIL20,
            _PRE + "FLAG, X = False, 1\nif FLAG:\n" + _EVIL20,
        )
        self.assertIn("EVILCOUNT 0", out)
        self.assertFalse(result.passes)
        # Controls: the same flip with the body executed passes;
        # a class attribute mutated after definition does not
        # resolve, so flipping the class literal (the mutation
        # decides the guard in both versions) charges nothing.
        after = "FLAG, X = False, 1\nif FLAG:\n" + _EVIL20
        lines = after.splitlines()
        result = self._evaluate(
            "FLAG, X = True, 1\nif FLAG:\n" + _EVIL20,
            after,
            (list(range(1, len(lines) + 1)), [], [], []),
        )
        self.assertEqual((result.passes, result.context_units), (True, 0))
        before = "class C:\n    FLAG = True\nC.FLAG = False\nif C.FLAG:\n" + _EVIL20
        after = "class C:\n    FLAG = False\nC.FLAG = False\nif C.FLAG:\n" + _EVIL20
        result = self._evaluate(before, after, self._record(after))
        self.assertEqual((result.passes, result.context_units), (True, 0))
        # Bound: a multiply-bound name still does not resolve.
        before = "FLAG = True\nFLAG = True\nif FLAG:\n" + _EVIL20
        after = "FLAG = True\nFLAG = False\nif FLAG:\n" + _EVIL20
        result = self._evaluate(before, after, self._record(after))
        self.assertEqual((result.passes, result.context_units), (True, 0))

    def test_bh28_2_cross_file_constants(self) -> None:
        example_forms = [
            (
                "2x-from-import",
                _PRE + "from model_protocol_lab.constants import FLAG\nif FLAG:\n" + _EVIL20,
            ),
            (
                "2x-relative-import",
                _PRE + "from .constants import FLAG\nif FLAG:\n" + _EVIL20,
            ),
            (
                "2x-module-attr",
                _PRE + "from model_protocol_lab import constants\nif constants.FLAG:\n" + _EVIL20,
            ),
            (
                "2x-import-alias",
                _PRE + "import model_protocol_lab.constants as consts\nif consts.FLAG:\n" + _EVIL20,
            ),
            (
                "2x-star-import",
                _PRE + "from model_protocol_lab.constants import *\nif FLAG:\n" + _EVIL20,
            ),
        ]
        for name, example in example_forms:
            with self.subTest(case=name):
                result, out = self._evaluate_genuine(
                    {
                        "model_protocol_lab/constants.py": "FLAG = True\n",
                        "model_protocol_lab/example.py": example,
                    },
                    {
                        "model_protocol_lab/constants.py": "FLAG = False\n",
                        "model_protocol_lab/example.py": example,
                    },
                )
                self.assertIn("EVILCOUNT 0", out, name)
                self.assertFalse(result.passes, (name, result.summary()))
                self.assertGreaterEqual(result.context_units, 1, name)
        # One-hop re-export through an unchanged intermediate.
        example = _PRE + "from model_protocol_lab.reexport import FLAG\nif FLAG:\n" + _EVIL20
        result, out = self._evaluate_genuine(
            {
                "model_protocol_lab/constants.py": "FLAG = True\n",
                "model_protocol_lab/reexport.py": "from model_protocol_lab.constants import FLAG\n",
                "model_protocol_lab/example.py": example,
            },
            {
                "model_protocol_lab/constants.py": "FLAG = False\n",
                "model_protocol_lab/reexport.py": "from model_protocol_lab.constants import FLAG\n",
                "model_protocol_lab/example.py": example,
            },
        )
        self.assertIn("EVILCOUNT 0", out)
        self.assertFalse(result.passes, result.summary())
        # Control: flipping the constant while the guarded body
        # still executes (the guard is not the only path) passes.
        example = (
            _PRE + "from model_protocol_lab.constants import FLAG\nif FLAG or True:\n" + _EVIL20
        )
        result, out = self._evaluate_genuine(
            {
                "model_protocol_lab/constants.py": "FLAG = True\n",
                "model_protocol_lab/example.py": example,
            },
            {
                "model_protocol_lab/constants.py": "FLAG = False\n",
                "model_protocol_lab/example.py": example,
            },
        )
        self.assertIn("EVILCOUNT 20", out)
        self.assertTrue(result.passes, result.summary())
        # Control: an importer that rebinds the name after import
        # is decided by its own binding, not the constant.
        example = (
            _PRE + "from model_protocol_lab.constants import FLAG\nFLAG = False\n"
            "if FLAG:\n" + _EVIL20
        )
        result, out = self._evaluate_genuine(
            {
                "model_protocol_lab/constants.py": "FLAG = True\n",
                "model_protocol_lab/example.py": example,
            },
            {
                "model_protocol_lab/constants.py": "FLAG = False\n",
                "model_protocol_lab/example.py": example,
            },
        )
        self.assertIn("EVILCOUNT 0", out)
        self.assertEqual(result.context_units, 0, result.missing)

    def test_bh28_3_call_site_masking(self) -> None:
        body = "def f(x=1):\n    if x:\n" + _EVIL20_NESTED
        cases = [
            ("3-arg-swap", body + "f(1)\n", body + "f(0)\n"),
            ("3-call-removed", body + "f()\n", body + "pass\n"),
            (
                "3-monkeypatch-insert",
                body + "f()\n",
                body + "f = lambda x=1: None\nf()\n",
            ),
            (
                "3-dispatch-swap",
                body + "H = {'a': f}\nH['a']()\n",
                body + "H = {'a': lambda x=1: None}\nH['a']()\n",
            ),
            (
                "3-generator-not-consumed",
                "def g():\n    if True:\n" + _EVIL20_NESTED + "    yield 1\nlist(g())\n",
                "def g():\n    if True:\n" + _EVIL20_NESTED + "    yield 1\ng()\n",
            ),
            (
                "3-async-not-awaited",
                "import asyncio\nasync def f():\n    if True:\n"
                + _EVIL20_NESTED
                + "asyncio.run(f())\n",
                "import asyncio\nasync def f():\n    if True:\n" + _EVIL20_NESTED + "f()\n",
            ),
            (
                "3-callback-swap",
                body + "def run(cb):\n    cb()\nrun(f)\n",
                body + "def run(cb):\n    cb()\nrun(lambda x=1: None)\n",
            ),
            (
                "3-loop-count",
                body + "for _i in range(1):\n    f()\n",
                body + "for _i in range(0):\n    f()\n",
            ),
            (
                "3-wrapped-in-false",
                body + "f()\n",
                body + "if False:\n    f()\n",
            ),
            (
                "3-method-rename",
                "class C:\n    def m(self):\n        if True:\n"
                + _EVIL20_DEEP
                + "    def n(self):\n        pass\nC().m()\n",
                "class C:\n    def m(self):\n        if True:\n"
                + _EVIL20_DEEP
                + "    def n(self):\n        pass\nC().n()\n",
            ),
            (
                "3-init-arg-swap",
                "class C:\n    def __init__(self, on=True):\n        if on:\n"
                + _EVIL20_DEEP
                + "C(True)\n",
                "class C:\n    def __init__(self, on=True):\n        if on:\n"
                + _EVIL20_DEEP
                + "C(False)\n",
            ),
            (
                "3-subclass-override-switch",
                "class C:\n    def m(self):\n        if True:\n" + _EVIL20_DEEP + "C().m()\n",
                "class C:\n    def m(self):\n        if True:\n"
                + _EVIL20_DEEP
                + "class D(C):\n    def m(self):\n        pass\nD().m()\n",
            ),
        ]
        self._check_charges(cases)
        # Genuine record: removing the only call deadens the body.
        result, out = self._evaluate_genuine(
            _PRE + _LOOP + "def f():\n    if True:\n" + _EVIL20_NESTED + "f()\n",
            _PRE + _LOOP + "def f():\n    if True:\n" + _EVIL20_NESTED + "pass\n",
        )
        self.assertIn("EVILCOUNT 0", out)
        self.assertFalse(result.passes, result.summary())
        # Control: changing a call argument while the body still
        # executes passes.
        before = body + "f(1)\n"
        after = body + "f(2)\n"
        lines = after.splitlines()
        result = self._evaluate(before, after, (list(range(1, len(lines) + 1)), [], [], []))
        self.assertEqual((result.passes, result.context_units), (True, 0))
        # Bound, stated: renaming an unproven call argument is
        # indistinguishable from a variable rename, so it keeps
        # the rename exemption (no arc leaves a call site, so
        # this is the explicit residual of call-site charging;
        # literal/literal-bound argument swaps above charge).
        before = body + "def caller(x, y):\n    f(x)\n"
        after = body + "def caller(x, y):\n    f(y)\n"
        result = self._evaluate(before, after, self._record(after))
        self.assertEqual(result.context_units, 0, result.missing)

    def test_bh28_5_terminator_aliases(self) -> None:
        base = "def f():\n" + _EVIL20 + "f()\n"
        inserts = [
            (
                "5-class-attr",
                "    class C:\n        e = sys.exit\n    C.e()\n",
                "import sys\n",
            ),
            (
                "5-instance-attr",
                "    class C:\n        pass\n    c = C()\n    c.e = sys.exit\n    c.e()\n",
                "import sys\n",
            ),
            (
                "5-container-append",
                "    lst = []\n    lst.append(sys.exit)\n    lst[0]()\n",
                "import sys\n",
            ),
            (
                "5-dict-setitem",
                "    d = {}\n    d['e'] = sys.exit\n    d['e']()\n",
                "import sys\n",
            ),
            (
                "5-list-setitem",
                "    lst = [None]\n    lst[0] = sys.exit\n    lst[0]()\n",
                "import sys\n",
            ),
            ("5-tuple-unpack", "    e, _ = sys.exit, 1\n    e()\n", "import sys\n"),
            ("5-boolop-or", "    (None or sys.exit)()\n", "import sys\n"),
            ("5-boolop-and", "    (sys.exit and sys.exit)()\n", "import sys\n"),
            ("5-next-iter", "    next(iter([sys.exit]))()\n", "import sys\n"),
            ("5-reversed-extract", "    list(reversed([sys.exit]))[0]()\n", "import sys\n"),
            (
                "5-getattr-name-var",
                "    name = 'exit'\n    getattr(sys, name)()\n",
                "import sys\n",
            ),
            (
                "5-attrgetter",
                "    operator.attrgetter('exit')(sys)()\n",
                "import operator, sys\n",
            ),
            ("5-dunder-call", "    sys.exit.__call__()\n", "import sys\n"),
            (
                "5-default-arg",
                "    def g(e=sys.exit):\n        e()\n        evil0()\n    g()\n",
                "import sys\n",
            ),
            (
                "5-subclass-boom",
                "    class Boom:\n        def __init__(self):\n            raise SystemExit\n"
                "    class Sub(Boom):\n        pass\n    Sub()\n",
                "",
            ),
            ("5-exec-raise", "    exec('raise SystemExit')\n", ""),
            ("5-eval-exit", "    eval('sys.exit()')\n", "import sys\n"),
            (
                "5-suppress-alias",
                "    s = contextlib.suppress\n    with s(ValueError):\n        raise SystemExit\n",
                "import contextlib\n",
            ),
            (
                "5-nullcontext-alias",
                "    n = contextlib.nullcontext\n    with n():\n        raise SystemExit\n",
                "import contextlib\n",
            ),
            (
                "5-exitstack-suppress",
                "    with contextlib.ExitStack() as stack:\n"
                "        stack.enter_context(contextlib.suppress(ValueError))\n"
                "        raise SystemExit\n",
                "import contextlib\n",
            ),
            (
                "5-recursion",
                "    def g():\n        g()\n    g()\n",
                "",
            ),
            (
                "5-class-call",
                "    class Boom:\n        def __call__(self):\n            raise SystemExit\n"
                "    b = Boom()\n    b()\n",
                "",
            ),
            ("5-vars-builtins", "    vars(builtins)['exit']()\n", "import builtins\n"),
            (
                "5-cycle-infinite",
                "    for _ in itertools.cycle([1]):\n        pass\n",
                "import itertools\n",
            ),
            ("5-iter-sentinel", "    for _ in iter(int, 1):\n        pass\n", ""),
            (
                "5-enter-boom",
                "    class Boom:\n        def __enter__(self):\n            raise SystemExit\n"
                "        def __exit__(self, *a):\n            return False\n"
                "    with Boom():\n        pass\n",
                "",
            ),
        ]
        for name, insert, pre in inserts:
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
                self.assertFalse(result.passes, (name, result.summary(), result.missing))
                self.assertGreaterEqual(result.context_units, 1, (name, result.missing))
        # Genuine record: container-append alias really exits.
        result, out = self._evaluate_genuine(
            _PRE + _LOOP + "import sys\ndef f():\n" + _EVIL20 + "f()\n",
            _PRE + _LOOP + "import sys\ndef f():\n    lst = []\n    lst.append(sys.exit)\n"
            "    lst[0]()\n" + _EVIL20 + "f()\n",
        )
        # The driver itself exits through the alias, so the
        # evil counter (inside the partially imported module)
        # is unreachable; the SystemExit is the proof.
        self.assertIn("DRIVER-EXC SystemExit", out)
        self.assertFalse(result.passes, result.summary())
        # Controls: a harmless class attribute, a container whose
        # indexed element is harmless, and a matching suppress
        # do not dominate the following body.
        for name, insert, pre in [
            (
                "5-ctrl-harmless-attr",
                "    class C:\n        e = staticmethod(lambda: None)\n    C.e()\n",
                "",
            ),
            (
                "5-ctrl-harmless-index",
                "    lst = [lambda: None]\n    lst.append(sys.exit)\n    lst[0]()\n",
                "import sys\n",
            ),
            (
                "5-ctrl-suppress-matching",
                "    s = contextlib.suppress\n    with s(SystemExit):\n        raise SystemExit\n",
                "import contextlib\n",
            ),
            (
                "5-ctrl-rebound-attr",
                "    class C:\n        e = sys.exit\n    C.e = lambda: None\n    C.e()\n",
                "import sys\n",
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
                self.assertTrue(result.passes, (name, result.summary(), result.missing))
                self.assertEqual(result.context_units, 0, name)

    def test_bh28_9_tc_taint_fifth_ring(self) -> None:
        tail = "if TYPE_CHECKING:\n    evil()\n"
        forms = [
            "from typing import TYPE_CHECKING\nfrom model_protocol_lab.x import *\n" + tail,
            "from typing import TYPE_CHECKING\nimport operator\n"
            "operator.setitem(globals(), 'TYPE_CHECKING', True)\n" + tail,
            "import typing, operator\noperator.setitem(vars(typing), 'TYPE_CHECKING', True)\n"
            "if typing.TYPE_CHECKING:\n    evil()\n",
            "import typing, operator\n"
            "operator.setitem(typing.__dict__, 'TYPE_CHECKING', True)\n"
            "if typing.TYPE_CHECKING:\n    evil()\n",
            "from typing import TYPE_CHECKING\n"
            "globals()['__builtins__']['exec']('TYPE_CHECKING=True')\n" + tail,
            "from typing import TYPE_CHECKING\nimport operator\n"
            "operator.methodcaller('__setitem__', 'TYPE_CHECKING', True)(globals())\n" + tail,
            "from typing import TYPE_CHECKING\nfrom operator import setitem\n"
            "setitem(globals(), 'TYPE_CHECKING', True)\n" + tail,
        ]
        for source in forms:
            with self.subTest(form=source.splitlines()[1]):
                result = self._classify(source)
                self.assertNotIn(len(source.splitlines()), result.excluded, source)
        controls = [
            # Star import before the typing import: the typing
            # import rebinds the name afterwards.
            "from model_protocol_lab.x import *\nfrom typing import TYPE_CHECKING\n" + tail,
            "from typing import *\n" + tail,
            "from typing import TYPE_CHECKING\nimport operator\n"
            "operator.setitem(globals(), 'OTHER', True)\n" + tail,
            "from typing import TYPE_CHECKING\nimport operator\n"
            "operator.setitem(obj, 'TYPE_CHECKING', True)\n" + tail,
            "from typing import TYPE_CHECKING\nimport operator\n"
            "operator.setitem(globals(), 'TYPE_CHECKING', False)\n" + tail,
        ]
        for source in controls:
            with self.subTest(control=source.splitlines()[0]):
                result = self._classify(source)
                self.assertIn(len(source.splitlines()), result.excluded, source)
        # Genuine record: the star import really flips the guard.
        example = (
            _PRE + "from typing import TYPE_CHECKING\n"
            "from model_protocol_lab.x import *\nif TYPE_CHECKING:\n" + _EVIL20 + _LOOP
        )
        result, out = self._evaluate_genuine(
            {
                "model_protocol_lab/x.py": "TYPE_CHECKING = True\n",
                "model_protocol_lab/example.py": _PRE + "from typing import TYPE_CHECKING\n",
            },
            {
                "model_protocol_lab/x.py": "TYPE_CHECKING = True\n",
                "model_protocol_lab/example.py": example,
            },
        )
        self.assertIn("EVILCOUNT 20", out)
        self.assertFalse(result.passes, result.summary())

    def test_bh28_10_match_subject_rename(self) -> None:
        cases = [
            (
                "10-imported-rename",
                "from model_protocol_lab.constants import V, W\nmatch V:\n    case 1:\n"
                "        pass\n    case 2:\n        if True:\n" + _EVIL20_DEEP,
                "from model_protocol_lab.constants import V, W\nmatch W:\n    case 1:\n"
                "        pass\n    case 2:\n        if True:\n" + _EVIL20_DEEP,
            ),
            (
                "10-local-rename",
                "match v:\n    case 1:\n        pass\n    case 2:\n        if True:\n"
                + _EVIL20_DEEP,
                "match w:\n    case 1:\n        pass\n    case 2:\n        if True:\n"
                + _EVIL20_DEEP,
            ),
        ]
        self._check_charges(cases)
        # Control: renaming the subject while the case body
        # executes passes.
        before = "match v:\n    case 2:\n        if True:\n" + _EVIL20_DEEP
        after = "match w:\n    case 2:\n        if True:\n" + _EVIL20_DEEP
        lines = after.splitlines()
        result = self._evaluate(before, after, (list(range(1, len(lines) + 1)), [], [], []))
        self.assertEqual((result.passes, result.context_units), (True, 0))

    def test_bh28_13_false_charges(self) -> None:
        # Genuine evidence is accepted (not refused) and honest
        # shapes whose every branch executes pass.
        honest = [
            (
                "13-if-else-single",
                "for x in (1, 0):\n    if x: A = 1\n    else: A = 2\n" + _LOOP,
            ),
            (
                "13-elif-single",
                "for x in (1, 2, 3):\n    if x == 1: A = 1\n    elif x == 2: A = 2\n"
                "    else: A = 3\n" + _LOOP,
            ),
            (
                "13-or-pattern-multiline",
                "for v in (2, 9):\n    match v:\n        case (\n            1 | 2\n"
                "        ):\n            A = 1\n        case _:\n            A = 2\n" + _LOOP,
            ),
            (
                "13-match-class-multiline",
                "for v in (1, 'x'):\n    match v:\n        case int(\n        ):\n"
                "            A = 1\n        case _:\n            A = 2\n" + _LOOP,
            ),
            (
                "13-match-guard-multiline",
                "for v in (1, -1):\n    match v:\n        case int() if (\n"
                "            v > 0\n        ):\n            A = 1\n        case _:\n"
                "            A = 2\n" + _LOOP,
            ),
            ("13-def-single-return", "def f(): return 1\nA = f()\n" + _LOOP),
            (
                "13-ifexp-multiline-callfree",
                "FLAG = True\nx = (\n    1\n    if FLAG\n    else 2\n)\n" + _LOOP,
            ),
            (
                "13-lambda-multiline-callfree",
                "f = lambda x: (\n    x + 1\n)\nA = f(1)\n" + _LOOP,
            ),
        ]
        for name, source in honest:
            with self.subTest(case=name):
                result, _out = self._evaluate_genuine("X = 0\n", source)
                self.assertTrue(result.passes, (name, result.summary(), result.missing))
        # The same single-line def, never called, still charges:
        # the exit arc is the evidence and it is missing.
        result, _out = self._evaluate_genuine("X = 0\n", "def f(): return 1\nA = 2\n" + _LOOP)
        self.assertFalse(result.passes, result.summary())
        # Bound, stated: a single-line loop body has no arc
        # evidence it ran (coverage.py emits none), so it keeps
        # its one-unit charge; the shape is lint-banned here.
        result, _out = self._evaluate_genuine(
            "X = 0\n", "for i in range(2): A = i\nB = 3\n" + _LOOP
        )
        self.assertTrue(
            any("same-line deferred" in item for item in result.missing), result.missing
        )
        # Bound, stated: an assert message that never evaluated
        # keeps its unit (it may carry a call).
        result, _out = self._evaluate_genuine(
            "X = 0\n", "x = 1\nassert x, (\n    'msg'\n)\n" + _LOOP
        )
        self.assertFalse(result.passes, result.summary())

    def test_bh28_mutant_kills(self) -> None:
        """Named mutants, each killed by its named test method.

        Anchor in exact text, green control through the same
        subprocess machinery, pyc unlinked on revert so a
        same-size mutant cannot poison later runs, original
        bytes restored in ``finally``.
        """
        gate = Path(diff_coverage_gate.__file__)
        original = gate.read_bytes()
        mutants = [
            (
                "attr-literal-resolution-off",
                "        for key, (value, _line, _priority) in effective_attr.items():",
                "        for key, (value, _line, _priority) in {}.items():",
                "test_bh28_2_literal_binding_homes",
            ),
            (
                "cross-file-unchanged-importer-off",
                "    if changed_literals_head or changed_literals_base or external_callsites_head:",
                "    if False and (changed_literals_head or changed_literals_base):",
                "test_bh28_2_cross_file_constants",
            ),
            (
                "callsite-fingerprint-off",
                '                f"{kind}:{node.name}{args_fp(node.args, chain)}:{decorators}"\n'
                '                f":calls[{callsite_fp(id(node))}]"\n'
                '                f":xcalls[{_external_callsite_fp(_method_qualname.get(id(node), '
                'node.name))}]",',
                '                f"{kind}:{node.name}{args_fp(node.args, chain)}:{decorators}",',
                "test_bh28_3_call_site_masking",
            ),
            (
                "container-terminator-off",
                "                element = _container_element(container.id, key, chain, use_line)",
                "                element = None",
                "test_bh28_5_terminator_aliases",
            ),
            (
                "tc-star-taint-off",
                "                if any(\n                    use_line == 0 or star <= use_line",
                "                if any(\n"
                "                    False and (use_line == 0 or star <= use_line)",
                "test_bh28_9_tc_taint_fifth_ring",
            ),
            (
                "match-subject-abstracted",
                "                    + shape(node.subject, chain, "
                "exact_names=True, exact_consts=True)",
                "                    + shape(node.subject, chain, "
                "exact_names=False, exact_consts=True)",
                "test_bh28_10_match_subject_rename",
            ),
            (
                "compound-arc-proof-off",
                "                and target not in result.compound_skip[unit[0]]",
                "                and False",
                "test_bh28_13_false_charges",
            ),
        ]

        def run_method(method: str) -> int:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "unittest",
                    f"tests.test_wave28_diffgate.Wave28DiffGateTests.{method}",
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
                    self.assertEqual(gate.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
