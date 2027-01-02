"""Wave-30 diff-gate plants (BH30-1/2/5/6/7/8/9).

The package-import prefilter, the re-export cache's truncated
entries, cross-file dynamic/alias call removal, the 512-char
descriptor cap, the literal fixpoint round cap, decidable
dynamic constant consumers, and the sibling-argument descriptor
blowup. Every evasion plant is paired with a false-charge
control; genuinely undecidable shapes (a computed ``getattr``
name, a multiply-bound alias, a re-export chain past the stated
depth bound) are pinned as explicit bounds, never silently
assumed.
"""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from tools import diff_coverage_gate

_BRANCHY = "if True:\n    A = 1\nelse:\n    A = 2\n"
Record = tuple[list[int], list[int], list[list[int]], list[list[int]]]
_EVIL20 = "".join(f"    evil{i}()\n" for i in range(20))
_EVIL20_NESTED = "".join(f"        evil{i}()\n" for i in range(20))
_PRE = "EVIL = 0\ndef _e():\n    global EVIL\n    EVIL += 1\n" + "".join(
    f"evil{i} = _e\n" for i in range(20)
)
_CONST = "model_protocol_lab/constants.py"
_EXAMPLE = "model_protocol_lab/example.py"
_WORKER = "model_protocol_lab/worker.py"
_GUARD = "if FLAG:\n" + _EVIL20
_WORKER_SRC = (
    "EVIL = 0\ndef _e():\n    global EVIL\n    EVIL += 1\n"
    + "".join(f"evil{i} = _e\n" for i in range(20))
    + "def f(a=1):\n    if a:\n"
    + "".join(f"        evil{i}()\n" for i in range(20))
    + "class C:\n    def m(self, a=1):\n        if a:\n"
    + "".join(f"            evil{i}()\n" for i in range(20))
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


class Wave30DiffGateTests(unittest.TestCase):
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
        for path, content in {**before, **after}.items():
            if path not in all_records:
                all_records[path] = self._record(content)
        if records:
            all_records.update(records)
        return diff_coverage_gate.evaluate(repo, base, head, _coverage(all_records))

    def _evaluate(self, before, after, records=None):
        return self._evaluate_files({_EXAMPLE: before}, {_EXAMPLE: after}, records)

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

    @staticmethod
    def _const_case(
        name, importer, const_before="FLAG = True\n", const_after="FLAG = False\n", extra=None
    ):
        before = {_CONST: const_before, _EXAMPLE: importer}
        after = {_CONST: const_after, _EXAMPLE: importer}
        if extra:
            before.update(extra)
            after.update(extra)
        return (name, before, after)

    @staticmethod
    def _call_case(name, caller_before, caller_after):
        return (
            name,
            {_WORKER: _WORKER_SRC, _EXAMPLE: caller_before},
            {_WORKER: _WORKER_SRC, _EXAMPLE: caller_after},
        )

    def test_bh30_1_package_import_prefilter(self) -> None:
        self._check_charges(
            [
                self._const_case(
                    "1-multi-import-alias",
                    _PRE + "import sys, model_protocol_lab.constants as C\nif C.FLAG:\n" + _EVIL20,
                ),
                self._const_case(
                    "1-multi-import-plain",
                    _PRE
                    + "import os, model_protocol_lab.constants\n"
                    + "if model_protocol_lab.constants.FLAG:\n"
                    + _EVIL20,
                ),
                self._const_case(
                    "1-continuation-from",
                    _PRE + "from \\\n    .constants import FLAG\n" + _GUARD,
                ),
                self._const_case(
                    "1-continuation-import",
                    _PRE
                    + "import \\\n    model_protocol_lab.constants as C\nif C.FLAG:\n"
                    + _EVIL20,
                ),
                self._const_case(
                    "1-mid-multi-import",
                    _PRE + "from .mid import FLAG\n" + _GUARD,
                    extra={
                        "model_protocol_lab/mid.py": (
                            "import sys, model_protocol_lab.constants as C\nFLAG = C.FLAG\n"
                        )
                    },
                ),
                self._call_case(
                    "1-xcall-multi-remove",
                    "import sys, model_protocol_lab.worker as W\nW.f()\n",
                    "import sys, model_protocol_lab.worker as W\n",
                ),
                self._call_case(
                    "1-xcall-multi-argswap",
                    "import sys, model_protocol_lab.worker as W\nW.f(1)\n",
                    "import sys, model_protocol_lab.worker as W\nW.f(0)\n",
                ),
                self._call_case(
                    "1-xcall-continuation-remove",
                    "import \\\n    model_protocol_lab.worker as W\nW.f()\n",
                    "import \\\n    model_protocol_lab.worker as W\n",
                ),
            ]
        )
        # Control: a file with no package reference at all is not
        # charged for an unrelated constants flip.
        self._check_no_charge(
            [
                self._const_case(
                    "1-ctrl-no-package-ref",
                    _PRE + "import os\nif os.sep:\n" + _EVIL20,
                )
            ]
        )

    def test_bh30_2_cache_truncation_poisoning(self) -> None:
        srcs = {
            "model_protocol_lab.constants": (
                "model_protocol_lab/constants.py",
                b"FLAG = False\n",
            )
        }
        for i in range(1, 6):
            prev = "constants" if i == 1 else f"m{i - 1}"
            srcs[f"model_protocol_lab.m{i}"] = (
                f"model_protocol_lab/m{i}.py",
                f"from .{prev} import FLAG\n".encode(),
            )
        changed = {"model_protocol_lab.constants": {"FLAG": ("bool:False", None)}}
        cache: dict = {}
        deep = diff_coverage_gate._external_literals_for(
            "model_protocol_lab/m5.py",
            srcs["model_protocol_lab.m5"][1],
            changed,
            lambda module: srcs.get(module),
            depth=30,
            cache=cache,
        )
        self.assertEqual(deep[0], {})
        shallow = diff_coverage_gate._external_literals_for(
            "model_protocol_lab/m5.py",
            srcs["model_protocol_lab.m5"][1],
            changed,
            lambda module: srcs.get(module),
            depth=1,
            cache=cache,
        )
        self.assertEqual(shallow[0]["FLAG"][0], "bool:False")
        # Genuine-order plant: an alphabetically earlier unchanged
        # 29-hop chain must not poison the shallow importer.
        files = {}
        for i in range(1, 6):
            prev = "constants" if i == 1 else f"m{i - 1}"
            files[f"model_protocol_lab/m{i}.py"] = f"from .{prev} import FLAG\n"
        importer = _PRE + "from .m5 import FLAG\n" + _GUARD
        self._check_charges([self._const_case("2-ctrl-shallow-chain", importer, extra=dict(files))])
        files["model_protocol_lab/aaa.py"] = "from .d01 import FLAG\n"
        for i in range(1, 30):
            nxt = f"d{i + 1:02d}" if i < 29 else "m5"
            files[f"model_protocol_lab/d{i:02d}.py"] = f"from .{nxt} import FLAG\n"
        self._check_charges([self._const_case("2-poison-order", importer, extra=dict(files))])

    def test_bh30_5_dynamic_alias_callsites(self) -> None:
        self._check_charges(
            [
                self._call_case(
                    "5-getattr-remove",
                    "from . import worker\ngetattr(worker, 'f')()\n",
                    "from . import worker\n",
                ),
                self._call_case(
                    "5-getattr-concat-remove",
                    "from . import worker\ngetattr(worker, 'f' + '')()\n",
                    "from . import worker\n",
                ),
                self._call_case(
                    "5-getattr-localname-remove",
                    "from . import worker\nN = 'f'\ngetattr(worker, N)()\n",
                    "from . import worker\nN = 'f'\n",
                ),
                self._call_case(
                    "5-getattr-argswap",
                    "from . import worker\ngetattr(worker, 'f')(1)\n",
                    "from . import worker\ngetattr(worker, 'f')(0)\n",
                ),
                self._call_case(
                    "5-dict-subscript-remove",
                    "from . import worker\nworker.__dict__['f']()\n",
                    "from . import worker\n",
                ),
                self._call_case(
                    "5-dict-get-remove",
                    "from . import worker\nworker.__dict__.get('f')()\n",
                    "from . import worker\n",
                ),
                self._call_case(
                    "5-vars-get-remove",
                    "from . import worker\nvars(worker).get('f')()\n",
                    "from . import worker\n",
                ),
                self._call_case(
                    "5-alias-remove",
                    "from .worker import f\ng = f\ng()\n",
                    "from .worker import f\ng = f\n",
                ),
                self._call_case(
                    "5-alias-argswap",
                    "from .worker import f\ng = f\ng(1)\n",
                    "from .worker import f\ng = f\ng(0)\n",
                ),
                self._call_case(
                    "5-alias-wrap",
                    "from .worker import f\ng = f\ng()\n",
                    "from .worker import f\ng = f\nif False:\n    g()\n",
                ),
                self._call_case(
                    "5-dispatch-subscript-remove",
                    "from .worker import f\nD = {'x': f}\nD['x']()\n",
                    "from .worker import f\nD = {'x': f}\n",
                ),
                self._call_case(
                    "5-dispatch-get-remove",
                    "from .worker import f\nD = {'x': f}\nD.get('x')()\n",
                    "from .worker import f\nD = {'x': f}\n",
                ),
                self._call_case(
                    "5-eval-remove",
                    "from .worker import f\neval('f()')\n",
                    "from .worker import f\n",
                ),
                self._call_case(
                    "5-eval-argswap",
                    "from .worker import f\neval('f(1)')\n",
                    "from .worker import f\neval('f(0)')\n",
                ),
                self._call_case(
                    "5-instance-remove",
                    "from .worker import C\nc = C()\nc.m()\n",
                    "from .worker import C\nc = C()\n",
                ),
                self._call_case(
                    "5-instance-argswap",
                    "from .worker import C\nc = C()\nc.m(1)\n",
                    "from .worker import C\nc = C()\nc.m(0)\n",
                ),
                self._call_case(
                    "5-sys-modules-remove",
                    "import sys\nimport model_protocol_lab.worker\n"
                    "sys.modules['model_protocol_lab.worker'].f()\n",
                    "import sys\nimport model_protocol_lab.worker\n",
                ),
                self._call_case(
                    "5-attrgetter-remove",
                    "from operator import attrgetter\nfrom . import worker\n"
                    "attrgetter('f')(worker)()\n",
                    "from operator import attrgetter\nfrom . import worker\n",
                ),
            ]
        )
        same_file = _PRE + "def f(a=1):\n    if a:\n" + _EVIL20_NESTED
        self._check_charges(
            [
                ("5-same-alias-remove", same_file + "g = f\ng()\n", same_file + "g = f\n"),
                (
                    "5-same-alias-argswap",
                    same_file + "g = f\ng(1)\n",
                    same_file + "g = f\ng(0)\n",
                ),
                (
                    "5-same-alias-wrap",
                    same_file + "g = f\ng()\n",
                    same_file + "g = f\nif False:\n    g()\n",
                ),
            ]
        )
        # Bounds, pinned: a computed getattr name and a
        # multiply-bound alias do not resolve (changed line,
        # execution evidence, and the suite floor compensate).
        self._check_no_charge(
            [
                self._call_case(
                    "5-bound-computed-getattr",
                    "from . import worker\nimport os\n"
                    "getattr(worker, os.environ.get('K', 'f'))()\n",
                    "from . import worker\nimport os\n",
                ),
                self._call_case(
                    "5-bound-multiply-bound-alias",
                    "from .worker import f\ng = f\ng = len\ng()\n",
                    "from .worker import f\ng = f\ng = len\n",
                ),
            ]
        )

    def test_bh30_6_descriptor_cap(self) -> None:
        long_s = "x" * 600
        importer = _PRE + f"from .constants import S\nif S == '{long_s}':\n" + _EVIL20
        pad = "p" * 600
        self._check_charges(
            [
                self._const_case(
                    "6-long-string-xfile",
                    importer,
                    f"S = '{long_s}'\n",
                    f"S = '{long_s[:-1]}y'\n",
                ),
                (
                    "6-long-string-samefile",
                    _PRE + f"S = '{long_s}'\nif S == '{long_s}':\n" + _EVIL20,
                    _PRE + f"S = '{long_s[:-1]}y'\nif S == '{long_s}':\n" + _EVIL20,
                ),
                self._const_case(
                    "6-long-container-subscript",
                    _PRE + "from .constants import CFG\nif CFG['on']:\n" + _EVIL20,
                    f"CFG = {{'on': True, 'pad': '{pad}'}}\n",
                    f"CFG = {{'on': False, 'pad': '{pad}'}}\n",
                ),
            ]
        )
        # Control: an unchanged long literal charges nothing.
        self._check_no_charge(
            [
                self._const_case(
                    "6-ctrl-unchanged-long",
                    importer,
                    f"S = '{long_s}'\n",
                    f"S = '{long_s}'  # unchanged literal\n",
                )
            ]
        )
        # The descriptor itself stays bounded (hashed, not dropped).
        tree = ast.parse(f"S = '{long_s}'\n")
        literals, _, _ = diff_coverage_gate._literal_maps(tree)
        self.assertIn("S", literals)
        self.assertLessEqual(len(literals["S"][0]), 128)

    def test_bh30_7_fixpoint_round_cap(self) -> None:
        for cycles in (8, 12):
            lines = ["class K: pass", "D = {}", "A1 = FLAG"]
            for i in range(1, cycles + 1):
                lines.append(f"K.x{i} = A{i}")
                lines.append(f"D['k{i}'] = K.x{i}")
                lines.append(f"A{i + 1} = D['k{i}']")
            importer = (
                _PRE
                + "from .constants import FLAG\n"
                + "\n".join(lines)
                + f"\nif A{cycles + 1}:\n"
                + _EVIL20
            )
            self._check_charges([self._const_case(f"7-cycles-{cycles}", importer)])

    def test_bh30_8_dynamic_constant_consumers(self) -> None:
        self._check_charges(
            [
                self._const_case(
                    "8-getattr-local-literal",
                    _PRE
                    + "from . import constants\nNAME = 'FLAG'\n"
                    + "if getattr(constants, NAME):\n"
                    + _EVIL20,
                ),
                self._const_case(
                    "8-getattr-local-concat",
                    _PRE
                    + "from . import constants\nNAME = 'FL' + 'AG'\n"
                    + "if getattr(constants, NAME):\n"
                    + _EVIL20,
                ),
                self._const_case(
                    "8-dict-get",
                    _PRE
                    + "from . import constants\nif constants.__dict__.get('FLAG'):\n"
                    + _EVIL20,
                ),
                self._const_case(
                    "8-vars-get",
                    _PRE + "from . import constants\nif vars(constants).get('FLAG'):\n" + _EVIL20,
                ),
                self._const_case(
                    "8-eval-flag",
                    _PRE + "from .constants import FLAG\nif eval('FLAG'):\n" + _EVIL20,
                ),
                self._const_case(
                    "8-attrgetter",
                    _PRE
                    + "from operator import attrgetter\nfrom . import constants\n"
                    + "if attrgetter('FLAG')(constants):\n"
                    + _EVIL20,
                ),
                self._const_case(
                    "8-itemgetter",
                    _PRE
                    + "from operator import itemgetter\nfrom .constants import CFG\n"
                    + "if itemgetter('on')(CFG):\n"
                    + _EVIL20,
                    "CFG = {'on': True}\n",
                    "CFG = {'on': False}\n",
                ),
                self._const_case(
                    "8-sys-modules",
                    _PRE
                    + "import sys\nimport model_protocol_lab.constants\n"
                    + "if sys.modules['model_protocol_lab.constants'].FLAG:\n"
                    + _EVIL20,
                ),
            ]
        )
        # Bound, pinned: a computed consumer name does not resolve.
        self._check_no_charge(
            [
                self._const_case(
                    "8-bound-computed-name",
                    _PRE
                    + "from . import constants\nimport os\n"
                    + "if getattr(constants, os.environ.get('K', 'FLAG')):\n"
                    + _EVIL20,
                )
            ]
        )

    def test_bh30_9_sibling_descriptor_blowup(self) -> None:
        # Descriptor length is bounded however wide the call is.
        src = "g(" + ",".join(["f"] * 400) + ")\n"
        call = ast.parse(src).body[0].value  # type: ignore[attr-defined]
        descriptor = diff_coverage_gate._parent_descriptor_with(
            [(call, "args")],
            call.args[0],
            lambda expr, exact_names=False, exact_consts=False: diff_coverage_gate._shape(
                expr, exact_names=exact_names, exact_consts=exact_consts
            ),
        )
        self.assertLessEqual(len(descriptor), 256)
        # A wide sibling call still fingerprints: dropping one
        # reference charges, and evaluation stays fast.
        body = _PRE + "def f(a=1):\n    if a:\n" + _EVIL20_NESTED
        body += "def g(*a):\n    return a\n"
        wide = "".join("g(" + ",".join(["f"] * 100) + ")\n" for _ in range(20))
        narrower = "".join("g(" + ",".join(["f"] * 99) + ")\n" for _ in range(5))
        start = time.monotonic()
        self._check_charges([("9-wide-drop-one", body + wide[: len(wide) // 4], body + narrower)])
        self.assertLess(time.monotonic() - start, 20.0)
        self._check_no_charge([("9-ctrl-wide-unchanged", body + wide, body + wide + "X = 1\n")])

    def test_bh30_mutant_kills(self) -> None:
        """Named mutants, each killed by its named test method.

        Anchor asserted in the exact mutated text, a green
        control through the same subprocess machinery, pyc
        unlinked on revert, original bytes restored in
        ``finally`` (vacuous-anchor rule).
        """
        gate = Path(diff_coverage_gate.__file__)
        original = gate.read_bytes()
        mutants = [
            (
                "prefilter-substring-off",
                '    if b"model_protocol_lab" in source:',
                '    if source.startswith(b"model_protocol_lab"):',
                "test_bh30_1_package_import_prefilter",
            ),
            (
                "cache-truncated-reuse-on",
                "            not truncated\n            and depth + height <= _REEXPORT_MAX_DEPTH",
                "            depth + height <= _REEXPORT_MAX_DEPTH",
                "test_bh30_2_cache_truncation_poisoning",
            ),
            (
                "xfile-dynamic-callsite-off",
                "        _note_dynamic_reference(node, parents, context, shadowed)",
                "        pass  # mutant: cross-file dynamic call-site notes off",
                "test_bh30_5_dynamic_alias_callsites",
            ),
            (
                "samefile-alias-off",
                "                alias_key = _module_alias_key(node.id, frames)",
                "                alias_key = None  # mutant: same-file alias resolution off",
                "test_bh30_5_dynamic_alias_callsites",
            ),
            (
                "descriptor-hash-constant",
                '    return f"sha256:{hashlib.sha256(descriptor.encode()).hexdigest()}"',
                '    return "sha256:constant"  # mutant: descriptor hash flattened',
                "test_bh30_6_descriptor_cap",
            ),
            (
                "fixpoint-requeue-off",
                "                _queue.append(_dependent)",
                "                pass  # mutant: fixpoint dependents not requeued",
                "test_bh30_7_fixpoint_round_cap",
            ),
            (
                "dynamic-consumer-off",
                "        dynamic = _dynamic_consumer_literal(node, chain, _depth)",
                "        dynamic = None  # mutant: dynamic constant consumers off",
                "test_bh30_8_dynamic_constant_consumers",
            ),
            (
                "sibling-hash-off",
                "                sibling_fp = _bounded_descriptor(siblings)",
                "                sibling_fp = siblings  # mutant: sibling fingerprint unbounded",
                "test_bh30_9_sibling_descriptor_blowup",
            ),
        ]

        def run_method(method: str) -> int:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "unittest",
                    f"tests.test_wave30_diffgate.Wave30DiffGateTests.{method}",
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
