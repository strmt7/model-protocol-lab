"""Wave-29 diff-gate plants (BH29-1..6).

Gate totality on attribute monkeypatching, cross-file constants
through re-export-by-assignment / module attributes / class and
dataclass homes / importer-side aliasing / dynamic consumers,
call-site masking through partial/dispatch/dynamic/monkeypatch
forms and across files, the memoized re-export cache, and
terminator extraction through ``dict.get`` and ``compile``.
Every evasion plant is paired with a false-charge control;
genuinely undecidable shapes (multiply-bound names, a rename of
an unproven call argument, function-level/dynamic imports, a
re-export chain past the stated depth bound) are pinned as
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
from unittest import mock

from tools import diff_coverage_gate

_BRANCHY = "if True:\n    A = 1\nelse:\n    A = 2\n"
Record = tuple[list[int], list[int], list[list[int]], list[list[int]]]
_EVIL20 = "".join(f"    evil{i}()\n" for i in range(20))
_EVIL20_NESTED = "".join(f"        evil{i}()\n" for i in range(20))
_EVIL20_DEEP = "".join(f"            evil{i}()\n" for i in range(20))
_PRE = "EVIL = 0\ndef _e():\n    global EVIL\n    EVIL += 1\n" + "".join(
    f"evil{i} = _e\n" for i in range(20)
)
_CONST = "model_protocol_lab/constants.py"
_EXAMPLE = "model_protocol_lab/example.py"
_GUARD = "if FLAG:\n" + _EVIL20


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


class Wave29DiffGateTests(unittest.TestCase):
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

    @staticmethod
    def _record(after):
        lines = after.splitlines()
        executed = [i + 1 for i, line in enumerate(lines) if "evil" not in line and line.strip()]
        missing = [i + 1 for i, line in enumerate(lines) if "evil" in line]
        return (executed, missing, [], [])

    def _evaluate_files(self, before, after, records=None):
        repo, base, head = self._make_repo(before, after)
        all_records = {
            "model_protocol_lab/__init__.py": ([], [], [], []),
            "model_protocol_lab/branchy.py": ([1, 2], [4], [[1, 2]], [[1, 4]]),
        }
        for path, content in after.items():
            if path not in all_records:
                all_records[path] = self._record(content)
        if records:
            all_records.update(records)
        return diff_coverage_gate.evaluate(repo, base, head, _coverage(all_records))

    def _evaluate(self, before, after, records=None):
        return self._evaluate_files({_EXAMPLE: before}, {_EXAMPLE: after}, records)

    def _evaluate_genuine(self, before, after):
        if isinstance(before, str):
            before = {_EXAMPLE: before}
        if isinstance(after, str):
            after = {_EXAMPLE: after}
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

    def _check_charges(self, cases) -> None:
        for name, before, after in cases:
            with self.subTest(case=name):
                if isinstance(before, str):
                    result = self._evaluate(before, after)
                else:
                    result = self._evaluate_files(before, after)
                self.assertFalse(result.passes, (name, result.summary(), result.missing))
                self.assertGreaterEqual(result.context_units, 1, (name, result.missing))

    def _check_no_charge(self, cases) -> None:
        for name, before, after in cases:
            with self.subTest(case=name):
                if isinstance(before, str):
                    result = self._evaluate(before, after)
                else:
                    result = self._evaluate_files(before, after)
                self.assertEqual(
                    (result.passes, result.context_units),
                    (True, 0),
                    (name, result.summary(), result.missing),
                )

    def test_bh29_1_attribute_monkeypatch_totality(self) -> None:
        body = "class C:\n    def m(self):\n        if True:\n" + _EVIL20_DEEP
        self._check_charges(
            [
                (
                    "1-class-attr-store",
                    body + "C().m()\n",
                    body + "C.m = lambda self: None\nC().m()\n",
                ),
                (
                    "1-instance-attr-store",
                    body + "c = C()\nc.m()\n",
                    body + "c = C()\nc.m = lambda: None\nc.m()\n",
                ),
                ("1-del-method", body + "C().m()\n", body + "del C.m\n"),
                (
                    "1-subclass-then-store",
                    body + "class D(C):\n    def m(self):\n        pass\nC().m()\n",
                    body
                    + "class D(C):\n    def m(self):\n        pass\n"
                    + "C.m = lambda self: None\nC().m()\n",
                ),
                (
                    "1-setattr-class",
                    body + "C().m()\n",
                    body + "setattr(C, 'm', lambda self: None)\nC().m()\n",
                ),
            ]
        )
        self._check_no_charge(
            [
                (
                    "1-ctrl-new-attr",
                    "class C:\n    FLAG = 1\nC.x = 2\n",
                    "class C:\n    FLAG = 1\nC.x = 2\nC.y = 3\n",
                ),
                (
                    "1-ctrl-augassign",
                    "class C:\n    FLAG = 1\n",
                    "class C:\n    FLAG = 1\nC.FLAG += 1\n",
                ),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "report.json"
            report.write_bytes(b"{}")
            with mock.patch.object(
                diff_coverage_gate, "evaluate", side_effect=RuntimeError("planted")
            ):
                self.assertEqual(
                    diff_coverage_gate.main([str(report), "--base", "HEAD", "--repo", tmp]),
                    2,
                )

    def test_bh29_2_cross_file_constants(self) -> None:
        def xcase(name, const_before, const_after, example, extra=None):
            before = {_CONST: const_before, _EXAMPLE: example}
            after = {_CONST: const_after, _EXAMPLE: example}
            if extra:
                before.update(extra)
                after.update(extra)
            return (name, before, after)

        true_flag, false_flag = "FLAG = True\n", "FLAG = False\n"
        mid = {"model_protocol_lab/mid.py": "from .constants import FLAG\n"}
        cases = [
            xcase(
                "2-reexport-assign-attr",
                true_flag,
                false_flag,
                "from model_protocol_lab.mid import FLAG\n" + _GUARD,
                {"model_protocol_lab/mid.py": "from . import constants\nFLAG = constants.FLAG\n"},
            ),
            xcase(
                "2-reexport-assign-alias",
                true_flag,
                false_flag,
                "from model_protocol_lab.mid import FLAG\n" + _GUARD,
                {
                    "model_protocol_lab/mid.py": (
                        "import model_protocol_lab.constants as c\nFLAG = c.FLAG\n"
                    )
                },
            ),
            xcase(
                "2-reexport-assign-name",
                true_flag,
                false_flag,
                "from model_protocol_lab.mid import FLAG\n" + _GUARD,
                {"model_protocol_lab/mid.py": ("from .constants import FLAG as _F\nFLAG = _F\n")},
            ),
            xcase(
                "2-module-attr-reexport",
                true_flag,
                false_flag,
                "from model_protocol_lab import mid\nif mid.FLAG:\n" + _EVIL20,
                mid,
            ),
            xcase(
                "2-module-attr-reexport-as",
                true_flag,
                false_flag,
                "import model_protocol_lab.mid as mid\nif mid.FLAG:\n" + _EVIL20,
                mid,
            ),
            xcase(
                "2-module-attr-reexport-dotted",
                true_flag,
                false_flag,
                "import model_protocol_lab.mid\nif model_protocol_lab.mid.FLAG:\n" + _EVIL20,
                mid,
            ),
            xcase(
                "2-star-all-annassign",
                "__all__: list[str] = ['_FLAG']\n_FLAG = True\n",
                "__all__: list[str] = ['_FLAG']\n_FLAG = False\n",
                "from model_protocol_lab.constants import *\nif _FLAG:\n" + _EVIL20,
            ),
            xcase(
                "2-star-all-concat",
                "__all__ = ['_FLAG'] + []\n_FLAG = True\n",
                "__all__ = ['_FLAG'] + []\n_FLAG = False\n",
                "from model_protocol_lab.constants import *\nif _FLAG:\n" + _EVIL20,
            ),
            xcase(
                "2-star-all-augassign",
                "__all__ = []\n__all__ += ['_FLAG']\n_FLAG = True\n",
                "__all__ = []\n__all__ += ['_FLAG']\n_FLAG = False\n",
                "from model_protocol_lab.constants import *\nif _FLAG:\n" + _EVIL20,
            ),
            xcase(
                "2-xfile-class-attr",
                "class C:\n    FLAG = True\n",
                "class C:\n    FLAG = False\n",
                "from model_protocol_lab.constants import C\nif C.FLAG:\n" + _EVIL20,
            ),
            xcase(
                "2-xfile-class-attr-alias",
                "class C:\n    FLAG = True\n",
                "class C:\n    FLAG = False\n",
                "from model_protocol_lab.constants import C as K\nif K.FLAG:\n" + _EVIL20,
            ),
            xcase(
                "2-xfile-class-attr-module",
                "class C:\n    FLAG = True\n",
                "class C:\n    FLAG = False\n",
                "from model_protocol_lab import constants\nif constants.C.FLAG:\n" + _EVIL20,
            ),
            xcase(
                "2-xfile-enum-match",
                "import enum\nclass E(enum.Enum):\n    A = 2\n",
                "import enum\nclass E(enum.Enum):\n    A = 1\n",
                "from model_protocol_lab.constants import E\nv = 2\nmatch v:\n"
                "    case 1:\n        pass\n    case E.A:\n        if True:\n" + _EVIL20_DEEP,
            ),
            xcase(
                "2-xfile-dataclass-default",
                "import dataclasses\n@dataclasses.dataclass\nclass C:\n    on: bool = True\n",
                "import dataclasses\n@dataclasses.dataclass\nclass C:\n    on: bool = False\n",
                "from model_protocol_lab.constants import C\nc = C()\nif c.on:\n" + _EVIL20,
            ),
            xcase(
                "2-xfile-init-default",
                "class C:\n    def __init__(self, on=True):\n        self.on = on\n",
                "class C:\n    def __init__(self, on=False):\n        self.on = on\n",
                "from model_protocol_lab.constants import C\nc = C()\nif c.on:\n" + _EVIL20,
            ),
            xcase(
                "2-xfile-namespace",
                "import types\nCFG = types.SimpleNamespace(on=True)\n",
                "import types\nCFG = types.SimpleNamespace(on=False)\n",
                "from model_protocol_lab.constants import CFG\nif CFG.on:\n" + _EVIL20,
            ),
            xcase(
                "2-importer-alias",
                true_flag,
                false_flag,
                "from model_protocol_lab.constants import FLAG\nF = FLAG\nif F:\n" + _EVIL20,
            ),
            xcase(
                "2-importer-alias-attr-assign",
                true_flag,
                false_flag,
                "from model_protocol_lab import constants\nFLAG = constants.FLAG\n" + _GUARD,
            ),
            xcase(
                "2-importer-dict-wrap",
                true_flag,
                false_flag,
                "from model_protocol_lab.constants import FLAG\n"
                "CFG = {'on': FLAG}\nif CFG['on']:\n" + _EVIL20,
            ),
            xcase(
                "2-importer-tuple-unpack-alias",
                true_flag,
                false_flag,
                "from model_protocol_lab.constants import FLAG\nF, = (FLAG,)\nif F:\n" + _EVIL20,
            ),
            xcase(
                "2-importer-class-attr-alias",
                true_flag,
                false_flag,
                "from model_protocol_lab.constants import FLAG\n"
                "class C:\n    on = FLAG\nif C.on:\n" + _EVIL20,
            ),
            xcase(
                "2-importer-lambda-default",
                true_flag,
                false_flag,
                "from model_protocol_lab.constants import FLAG\n"
                "f = lambda on=FLAG: on\nif f():\n" + _EVIL20,
            ),
            xcase(
                "2-consumer-getattr",
                true_flag,
                false_flag,
                "from model_protocol_lab import constants\n"
                "if getattr(constants, 'FLAG'):\n" + _EVIL20,
            ),
            xcase(
                "2-consumer-module-dict",
                true_flag,
                false_flag,
                "from model_protocol_lab import constants\n"
                "if constants.__dict__['FLAG']:\n" + _EVIL20,
            ),
            xcase(
                "2-consumer-vars-module",
                true_flag,
                false_flag,
                "from model_protocol_lab import constants\nif vars(constants)['FLAG']:\n" + _EVIL20,
            ),
            xcase(
                "2-try-import-fallback",
                true_flag,
                false_flag,
                "try:\n    from model_protocol_lab.constants import FLAG\n"
                "except ImportError:\n    FLAG = False\n" + _GUARD,
            ),
        ]
        for hops in (4, 5):
            extra = {}
            prev = "model_protocol_lab.constants"
            for i in range(hops):
                extra[f"model_protocol_lab/mid{i}.py"] = f"from {prev} import FLAG\n"
                prev = f"model_protocol_lab.mid{i}"
            cases.append(
                xcase(
                    f"2-reexport-{hops}hop",
                    true_flag,
                    false_flag,
                    f"from {prev} import FLAG\n" + _GUARD,
                    extra,
                )
            )
        self._check_charges(cases)
        self._check_charges(
            [
                (
                    "2-samefile-lambda-default",
                    "FLAG = True\nf = lambda on=FLAG: on\nif f():\n" + _EVIL20,
                    "FLAG = False\nf = lambda on=FLAG: on\nif f():\n" + _EVIL20,
                )
            ]
        )
        result, out = self._evaluate_genuine(
            {
                _CONST: true_flag,
                "model_protocol_lab/mid.py": "from . import constants\nFLAG = constants.FLAG\n",
                _EXAMPLE: _PRE + "from model_protocol_lab.mid import FLAG\n" + _GUARD,
            },
            {
                _CONST: false_flag,
                "model_protocol_lab/mid.py": "from . import constants\nFLAG = constants.FLAG\n",
                _EXAMPLE: _PRE + "from model_protocol_lab.mid import FLAG\n" + _GUARD,
            },
        )
        self.assertIn("EVILCOUNT 0", out)
        self.assertFalse(result.passes)
        self._check_no_charge(
            [
                xcase(
                    "2-ctrl-rebind-tuple",
                    true_flag,
                    false_flag,
                    "from model_protocol_lab.constants import FLAG\nFLAG, _x = False, 1\n" + _GUARD,
                ),
                xcase(
                    "2-ctrl-mid-rebinds",
                    true_flag,
                    false_flag,
                    "from model_protocol_lab.mid import FLAG\n" + _GUARD,
                    {"model_protocol_lab/mid.py": "from .constants import FLAG\nFLAG = False\n"},
                ),
                xcase(
                    "2-ctrl-importer-mutates-module-attr",
                    true_flag,
                    false_flag,
                    "from model_protocol_lab import constants\nconstants.FLAG = False\n"
                    "if constants.FLAG:\n" + _EVIL20,
                ),
                xcase(
                    "2-ctrl-star-private-not-exported",
                    "_FLAG = True\n",
                    "_FLAG = False\n",
                    "from model_protocol_lab.constants import *\nif True:\n" + _EVIL20,
                ),
                xcase(
                    "2-ctrl-class-attr-mutated",
                    "class C:\n    FLAG = True\nC.FLAG = False\n",
                    "class C:\n    FLAG = False\nC.FLAG = False\n",
                    "from model_protocol_lab.constants import C\nif C.FLAG:\n" + _EVIL20,
                ),
                xcase(
                    "2-bound-function-import",
                    true_flag,
                    false_flag,
                    "def f():\n    from model_protocol_lab.constants import FLAG\n"
                    "    if FLAG:\n" + _EVIL20_NESTED + "f()\n",
                ),
                xcase(
                    "2-bound-multiply-bound",
                    "FLAG = True\nFLAG = True\n",
                    "FLAG = True\nFLAG = False\n",
                    "from model_protocol_lab.constants import FLAG\n" + _GUARD,
                ),
                xcase(
                    "2-bound-getattr-computed",
                    true_flag,
                    false_flag,
                    "from model_protocol_lab import constants\nimport os\n"
                    "name = os.environ.get('K', 'FLAG')\n"
                    "if getattr(constants, name):\n" + _EVIL20,
                ),
            ]
        )
        extra = {}
        prev = "model_protocol_lab.constants"
        for i in range(40):
            extra[f"model_protocol_lab/chain{i}.py"] = f"from {prev} import FLAG\n"
            prev = f"model_protocol_lab.chain{i}"
        self._check_no_charge(
            [
                xcase(
                    "2-bound-chain-past-depth",
                    true_flag,
                    false_flag,
                    f"from {prev} import FLAG\n" + _GUARD,
                    extra,
                )
            ]
        )
        example = "from model_protocol_lab.constants import FLAG\nF = FLAG\nif F:\n" + _EVIL20
        lines = example.splitlines()
        result = self._evaluate_files(
            {_CONST: true_flag, _EXAMPLE: example},
            {_CONST: false_flag, _EXAMPLE: example},
            {_EXAMPLE: (list(range(1, len(lines) + 1)), [], [], [])},
        )
        self.assertEqual((result.passes, result.context_units), (True, 0))

    def test_bh29_3_call_site_masking(self) -> None:
        body = "def f(x=1):\n    if x:\n" + _EVIL20_NESTED
        worker = "model_protocol_lab/worker.py"
        self._check_charges(
            [
                (
                    "3-partial-swap",
                    "import functools\n" + body + "functools.partial(f, 1)()\n",
                    "import functools\n" + body + "functools.partial(f, 0)()\n",
                ),
                (
                    "3-partial-kwarg-swap",
                    "import functools\n" + body + "functools.partial(f, x=1)()\n",
                    "import functools\n" + body + "functools.partial(f, x=0)()\n",
                ),
                (
                    "3-partial-from-import",
                    "from functools import partial\n" + body + "partial(f, 1)()\n",
                    "from functools import partial\n" + body + "partial(f, 0)()\n",
                ),
                (
                    "3-dispatch-key-swap",
                    body + "H = {'a': f, 'b': lambda x=1: None}\nH['a']()\n",
                    body + "H = {'a': f, 'b': lambda x=1: None}\nH['b']()\n",
                ),
                (
                    "3-dispatch-get-default",
                    body + "H = {'a': f}\nH.get('a', lambda x=1: None)()\n",
                    body + "H = {'a': f}\nH.get('z', lambda x=1: None)()\n",
                ),
                (
                    "3-dispatch-list-index",
                    body + "H = [f, lambda x=1: None]\nH[0]()\n",
                    body + "H = [f, lambda x=1: None]\nH[1]()\n",
                ),
                (
                    "3-globals-monkeypatch",
                    body + "f()\n",
                    body + "globals()['f'] = lambda x=1: None\nf()\n",
                ),
                (
                    "3-setattr-module-monkeypatch",
                    "import sys\n" + body + "f()\n",
                    "import sys\n"
                    + body
                    + "setattr(sys.modules[__name__], 'f', lambda x=1: None)\nf()\n",
                ),
                (
                    "3-globals-update-monkeypatch",
                    body + "f()\n",
                    body + "globals().update(f=lambda x=1: None)\nf()\n",
                ),
                ("3-globals-call-removed", body + "globals()['f']()\n", body + "pass\n"),
                (
                    "3-getattr-self-module-removed",
                    "import sys\n" + body + "getattr(sys.modules[__name__], 'f')()\n",
                    "import sys\n" + body + "pass\n",
                ),
                ("3-eval-call-removed", body + "eval('f()')\n", body + "pass\n"),
                ("3-exec-call-removed", body + "exec('f()')\n", body + "pass\n"),
                (
                    "3-method-getattr-swap",
                    "class C:\n    def m(self):\n        if True:\n"
                    + _EVIL20_DEEP
                    + "    def n(self):\n        pass\nc = C()\ngetattr(c, 'm')()\n",
                    "class C:\n    def m(self):\n        if True:\n"
                    + _EVIL20_DEEP
                    + "    def n(self):\n        pass\nc = C()\ngetattr(c, 'n')()\n",
                ),
                (
                    "3-rename-param-defaults",
                    body + "def caller(x=1, y=0):\n    f(x)\ncaller()\n",
                    body + "def caller(x=1, y=0):\n    f(y)\ncaller()\n",
                ),
                (
                    "3-rename-local-literals",
                    body + "def caller():\n    x = 1\n    y = 0\n    f(x)\ncaller()\n",
                    body + "def caller():\n    x = 1\n    y = 0\n    f(y)\ncaller()\n",
                ),
                (
                    "3-xfile-call-removed",
                    {
                        worker: "def f():\n    if True:\n" + _EVIL20_NESTED,
                        _EXAMPLE: "from model_protocol_lab.worker import f\nf()\n",
                    },
                    {
                        worker: "def f():\n    if True:\n" + _EVIL20_NESTED,
                        _EXAMPLE: "from model_protocol_lab.worker import f\npass\n",
                    },
                ),
                (
                    "3-xfile-call-arg-swap",
                    {worker: body, _EXAMPLE: "from model_protocol_lab.worker import f\nf(1)\n"},
                    {worker: body, _EXAMPLE: "from model_protocol_lab.worker import f\nf(0)\n"},
                ),
                (
                    "3-xfile-method-call-removed",
                    {
                        worker: "class C:\n    def m(self):\n        if True:\n" + _EVIL20_DEEP,
                        _EXAMPLE: "from model_protocol_lab.worker import C\nC().m()\n",
                    },
                    {
                        worker: "class C:\n    def m(self):\n        if True:\n" + _EVIL20_DEEP,
                        _EXAMPLE: "from model_protocol_lab.worker import C\npass\n",
                    },
                ),
                (
                    "3-xfile-module-attr-call-removed",
                    {
                        worker: "def f():\n    if True:\n" + _EVIL20_NESTED,
                        _EXAMPLE: "from model_protocol_lab import worker\nworker.f()\n",
                    },
                    {
                        worker: "def f():\n    if True:\n" + _EVIL20_NESTED,
                        _EXAMPLE: "from model_protocol_lab import worker\npass\n",
                    },
                ),
            ]
        )
        result, out = self._evaluate_genuine(
            _PRE + "import functools\n" + body + "functools.partial(f, 1)()\n",
            _PRE + "import functools\n" + body + "functools.partial(f, 0)()\n",
        )
        self.assertIn("EVILCOUNT 0", out)
        self.assertFalse(result.passes)
        self._check_no_charge(
            [
                (
                    "3-bound-rename-unproven",
                    body + "def caller(x, y):\n    f(x)\n",
                    body + "def caller(x, y):\n    f(y)\n",
                ),
                (
                    "3-ctrl-dispatch-same-callable",
                    body + "H = {'a': f, 'b': f}\nH['a']()\n",
                    body + "H = {'a': f, 'b': f}\nH['b']()\n",
                ),
                (
                    "3-ctrl-xfile-alias-rename",
                    {
                        worker: body,
                        _EXAMPLE: "from model_protocol_lab.worker import f as g\ng(1)\n",
                    },
                    {
                        worker: body,
                        _EXAMPLE: "from model_protocol_lab.worker import f as h\nh(1)\n",
                    },
                ),
            ]
        )
        lines = body.splitlines()
        result = self._evaluate_files(
            {worker: body, _EXAMPLE: "from model_protocol_lab.worker import f\nf(1)\n"},
            {worker: body, _EXAMPLE: "from model_protocol_lab.worker import f\nf(0)\n"},
            {worker: (list(range(1, len(lines) + 1)), [], [], [])},
        )
        self.assertEqual((result.passes, result.context_units), (True, 0))

    def test_bh29_4_cache_soundness(self) -> None:
        source = b"from model_protocol_lab.mid import FLAG\nif FLAG:\n    pass\n"
        changed = {"model_protocol_lab.constants": {"FLAG": ("bool:False", None)}}

        def reader_v1(module):
            if module == "model_protocol_lab.mid":
                return (
                    "model_protocol_lab/mid.py",
                    b"from model_protocol_lab.constants import FLAG\n",
                )
            return None

        def reader_v2(module):
            if module == "model_protocol_lab.mid":
                return ("model_protocol_lab/mid.py", b"from model_protocol_lab.other import FLAG\n")
            return None

        cache: dict = {}
        first = diff_coverage_gate._external_literals_for(
            _EXAMPLE, source, changed, reader_v1, cache=cache
        )
        self.assertEqual(first[0]["FLAG"][0], "bool:False")
        second = diff_coverage_gate._external_literals_for(
            _EXAMPLE, source, changed, reader_v2, cache=cache
        )
        self.assertEqual(second[0], {})
        first[0]["FLAG"] = ("bool:True", None)
        third = diff_coverage_gate._external_literals_for(
            _EXAMPLE, source, changed, reader_v1, cache=cache
        )
        self.assertEqual(third[0]["FLAG"][0], "bool:False")
        state = {"mid": b"from model_protocol_lab.constants import FLAG\n"}

        def reader_mutable(module):
            if module == "model_protocol_lab.mid":
                return ("model_protocol_lab/mid.py", state["mid"])
            return None

        cache2: dict = {}
        diff_coverage_gate._external_literals_for(
            _EXAMPLE, source, changed, reader_mutable, cache=cache2
        )
        state["mid"] = b"from model_protocol_lab.other import FLAG\n"
        refreshed = diff_coverage_gate._external_literals_for(
            _EXAMPLE, source, changed, reader_mutable, cache=cache2
        )
        self.assertEqual(refreshed[0], {})

    def test_bh29_6_terminator_extraction(self) -> None:
        def term(name, inserted):
            before = "import sys\ndef f():\n" + _EVIL20 + "f()\n"
            after = "import sys\ndef f():\n    " + inserted + "\n" + _EVIL20 + "f()\n"
            return (name, before, after)

        self._check_charges(
            [
                term("6-dict-get-exit", "{'e': sys.exit}.get('e')()"),
                term("6-dict-get-default-exit", "{'e': 1}.get('x', sys.exit)()"),
                term("6-dict-alias-get-exit", "D = {'e': sys.exit}\n    D.get('e')()"),
                term("6-compile-exec", "exec(compile('raise SystemExit', '<s>', 'exec'))"),
                term("6-compile-eval", "eval(compile('sys.exit()', '<s>', 'eval'))"),
                term("6-vars-get-exit", "vars(sys).get('exit')()"),
            ]
        )
        branch = "x = 1\nif x:\n    pass\nelse:\n    pass\n"
        result, out = self._evaluate_genuine(
            _PRE + branch + "import sys\ndef f():\n" + _EVIL20 + "f()\n",
            _PRE
            + branch
            + "import sys\ndef f():\n    {'e': sys.exit}.get('e')()\n"
            + _EVIL20
            + "f()\n",
        )
        self.assertIn("DRIVER-EXC SystemExit", out)
        self.assertFalse(result.passes)
        self._check_no_charge(
            [
                term("6-ctrl-dict-get-non-exit", "{'e': len}.get('e')('x')"),
                term("6-ctrl-compile-exec-benign", "exec(compile('A = 1', '<s>', 'exec'))"),
            ]
        )

    def test_bh29_mutant_kills(self) -> None:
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
                "attr-monkeypatch-note-off",
                "                        _note_callsite(\n"
                "                            id(method_node),",
                "                        _note_callsite(\n                            id(node),",
                "test_bh29_1_attribute_monkeypatch_totality",
            ),
            (
                "main-fail-closed-off",
                "    except Exception as error:  # noqa: BLE001 -- BH29-1: fail closed, "
                "never crash",
                "    except (OSError, ValueError, RecursionError) as error:",
                "test_bh29_1_attribute_monkeypatch_totality",
            ),
            (
                "cross-file-seed-off",
                "    module_literals, attr_literals, subscript_literals = _literal_maps(\n"
                "        tree, external_literals, external_attributes, external_subscripts\n"
                "    )",
                "    module_literals, attr_literals, subscript_literals = _literal_maps(tree)",
                "test_bh29_2_cross_file_constants",
            ),
            (
                "dynamic-callsite-note-off",
                "        _note_dynamic_callsite(node, frames, context, parents, current_function)",
                "        pass  # mutant: dynamic call-site notes off",
                "test_bh29_3_call_site_masking",
            ),
            (
                "xfile-callsite-off",
                "            head_xcalls = external_callsites_head.get(path)\n"
                "            base_xcalls = external_callsites_base.get(path)",
                "            head_xcalls = None\n            base_xcalls = None",
                "test_bh29_3_call_site_masking",
            ),
            (
                "cache-deps-validation-off",
                "        if (\n"
                "            not truncated\n"
                "            and depth + height <= _REEXPORT_MAX_DEPTH\n"
                "            and all(read_module(module) == found "
                "for module, found in cached_deps)\n"
                "        ):",
                "        if not truncated and depth + height <= _REEXPORT_MAX_DEPTH:",
                "test_bh29_4_cache_soundness",
            ),
            (
                "terminator-dict-get-off",
                "            isinstance(func, ast.Attribute)\n"
                '            and func.attr == "get"\n'
                "            and node.args\n"
                "            and not node.keywords",
                "            isinstance(func, ast.Attribute)\n"
                '            and func.attr == "get-mutant"\n'
                "            and node.args\n"
                "            and not node.keywords",
                "test_bh29_6_terminator_extraction",
            ),
        ]

        def run_method(method: str) -> int:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "unittest",
                    f"tests.test_wave29_diffgate.Wave29DiffGateTests.{method}",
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
