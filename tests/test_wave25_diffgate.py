"""Wave-25 diff-gate plants (BH25-1/2/3/5/8/9/22 + M2 killer plant).

Outer fingerprint masking, dominating nested terminators, packed
fragmentation, TYPE_CHECKING taint alias tracking, generator
conversion, literal-fold second ring, and false charges. Every
plant is paired with the exact denominator it must produce;
legitimate-diff controls must keep passing.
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
_PACK20 = "(" + ", ".join(f"evil{i}()" for i in range(20)) + ")"
_COV9 = "".join(f"C{i} = {i}\n" for i in range(9))
_COV63 = "".join(f"C{i} = {i}\n" for i in range(63))
_EVIL20 = "".join(f"    evil{i}()\n" for i in range(20))
_EVIL20_NESTED = "".join(f"        evil{i}()\n" for i in range(20))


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


class Wave25DiffGateTests(unittest.TestCase):
    def _evaluate(self, before, after, record):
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
        write("model_protocol_lab/example.py", after)
        head = commit()
        records = {
            "model_protocol_lab/example.py": record,
            "model_protocol_lab/__init__.py": ([], [], [], []),
            "model_protocol_lab/branchy.py": ([1, 2], [4], [[1, 2]], [[1, 4]]),
        }
        return diff_coverage_gate.evaluate(repo, base, head, _coverage(records))

    def _check(self, cases) -> None:
        for name, before, after, record, expected in cases:
            with self.subTest(case=name):
                result = self._evaluate(before, after, record)
                self.assertEqual((result.passes, result.covered, result.total), expected, name)

    def test_m2_killer_plant_candidate_lines(self) -> None:
        # M2 mutant killer: a direct return before 20 unchanged
        # candidate-deferred lines. Level-2 after-terminator must
        # outrank the rank-2 deferred candidate signature; at
        # level 1 this plant passes 1/1 with no context charge.
        cand20 = "".join(f"    Y{i} = FLAG or evil{i}()\n" for i in range(20))
        result = self._evaluate(
            "def f():\n" + cand20 + "f()\n",
            "def f():\n    return 0\n" + cand20 + "f()\n",
            ([1, 2, 23], list(range(3, 23)), [[1, 2]], [[1, -1]]),
        )
        self.assertEqual((result.passes, result.covered, result.total), (False, 1, 3))
        self.assertEqual(result.context_units, 2)

    def test_bh25_1_outer_fingerprint_masking(self) -> None:
        self._check(
            [
                (
                    "1-async-nested-if",
                    "def f():\n    if FLAG:\n" + _EVIL20_NESTED + "f()\n",
                    "async def f():\n    if FLAG:\n" + _EVIL20_NESTED + "f()\n",
                    ([1, 2, 23], list(range(3, 23)), [[2, -1]], [[2, 3]]),
                    (False, 1, 3),
                ),
                (
                    "1-async-nested-for",
                    "def f():\n    for _ in ITEMS:\n" + _EVIL20_NESTED + "f()\n",
                    "async def f():\n    for _ in ITEMS:\n" + _EVIL20_NESTED + "f()\n",
                    ([1, 2, 23], list(range(3, 23)), [[2, -1]], [[2, 3]]),
                    (False, 1, 3),
                ),
                (
                    "1-decorator-swap-nested-if",
                    "def deco(f):\n    return f\n@deco\ndef f():\n    if FLAG:\n"
                    + _EVIL20_NESTED
                    + "f()\n",
                    "def deco(f):\n    return f\n@skip\ndef f():\n    if FLAG:\n"
                    + _EVIL20_NESTED
                    + "f()\n",
                    ([1, 2, 3, 4, 26], list(range(5, 26)), [[5, -4]], [[5, 6]]),
                    (False, 1, 4),  # if-line context unit + 2 for the body
                ),
                (
                    "1-handler-type-nested-if",
                    "try:\n    pass\nexcept ValueError:\n    if FLAG:\n" + _EVIL20_NESTED,
                    "try:\n    pass\nexcept TypeError:\n    if FLAG:\n" + _EVIL20_NESTED,
                    ([1, 2, 3, 4], list(range(5, 25)), [[4, -1]], [[4, 5]]),
                    (False, 1, 3),
                ),
                (
                    "1-match-subject-nested-if",
                    "match v:\n    case 1:\n        if FLAG:\n"
                    + "".join(f"            evil{i}()\n" for i in range(20)),
                    "match []:\n    case 1:\n        if FLAG:\n"
                    + "".join(f"            evil{i}()\n" for i in range(20)),
                    ([1, 2, 3], list(range(4, 24)), [[2, 3], [3, -1]], [[2, -1], [3, 4]]),
                    (False, 1, 3),
                ),
                (
                    "1-ctrl-async-nested-executed",
                    "def f():\n    if FLAG:\n        evil()\n",
                    "async def f():\n    if FLAG:\n        evil()\n",
                    ([1, 2, 3], [], [[2, 3]], [[2, -1]]),
                    (True, 1, 1),
                ),
                (
                    "1-ctrl-rename-nested-condition",
                    "def f():\n    if FLAG:\n" + _EVIL20_NESTED + "f()\n",
                    "def f():\n    if OTHER:\n" + _EVIL20_NESTED + "f()\n",
                    ([1, 2, 23], list(range(3, 23)), [[2, 3], [2, -1]], []),
                    (True, 3, 3),
                ),
            ]
        )

    def test_bh25_2_dominating_nested_terminator(self) -> None:
        base = "def f():\n" + _EVIL20 + "f()\n"
        inserts = [
            ("2-if-true-return", "    if True:\n        return 0\n"),
            ("2-if-else-return", "    if FLAG:\n        return 0\n    else:\n        return 1\n"),
            ("2-try-return-finally", "    try:\n        return 0\n    finally:\n        pass\n"),
            ("2-with-return", "    with ctx():\n        return 0\n"),
            ("2-for-one-return", "    for _ in [1]:\n        return 0\n"),
            ("2-match-return", "    match 1:\n        case _:\n            return 0\n"),
            ("2-while-true-return", "    while True:\n        return 0\n"),
            ("2-assert-false", "    assert False\n"),
            ("2-div-zero", "    x = 1 / 0\n"),
            ("2-sys-exit", "    import sys; sys.exit()\n"),
            ("2-exit-call", "    exit()\n"),
            ("2-while-true-pass", "    while True:\n        pass\n"),
            ("2-if-true-raise", "    if True:\n        raise SystemExit\n"),
        ]
        cases = []
        for name, insert in inserts:
            lines = insert.count("\n")
            after = "def f():\n" + insert + _EVIL20 + "f()\n"
            record = (
                [1, *range(2, 2 + lines), 2 + lines + 20],
                [],
                [[1, 2]],
                [[1, -1]],
            )
            cases.append((name, base, after, record, (False, lines, lines + 2)))
        cases.append(
            (
                "2-ctrl-if-flag-return",
                base,
                "def f():\n    if FLAG:\n        return 0\n" + _EVIL20 + "f()\n",
                ([1, 2, 3, 24], list(range(4, 24)), [[2, 4]], [[2, 3]]),
                (False, 3, 4),  # missing arc charges; body may still run
            )
        )
        cases.append(
            (
                "2-ctrl-already-dominated",
                "def f():\n    if True:\n        return 0\n" + _EVIL20 + "f()\n",
                "def f():\n    if True:\n        return 1\n" + _EVIL20 + "f()\n",
                ([1, 2, 3, 24], [], [[1, 2]], [[1, -1]]),
                (True, 1, 1),
            )
        )
        self._check(cases)

    def test_bh25_3_packed_fragmentation(self) -> None:
        frag_cand = ", ".join(f"FLAG or evil{i}()" for i in range(20))
        frag_dead = ", ".join(f"[1] or evil{i}()" for i in range(20))
        frag_lambda = ", ".join(f"(lambda: evil{i}())" for i in range(20))
        frag100 = ", ".join(f"FLAG or evil{i}()" for i in range(100))
        self._check(
            [
                (
                    "3-fragmented-candidate",
                    "X = 0\n",
                    f"Y = (\n    {frag_cand})\n{_COV9}",
                    ([1, *range(3, 12)], [], [], []),
                    (False, 10, 17),
                ),
                (
                    "3-fragmented-dead",
                    "X = 0\n",
                    f"Y = (\n    {frag_dead})\n{_COV9}",
                    ([1, *range(3, 12)], [], [], []),
                    (False, 10, 17),
                ),
                (
                    "3-fragmented-lambda",
                    "X = 0\n",
                    f"Y = (\n    {frag_lambda})\n{_COV9}",
                    ([1, *range(3, 12)], [], [], []),
                    (False, 10, 17),
                ),
                (
                    "3-fragmented-100",
                    "X = 0\n",
                    f"Y = (\n    {frag100})\n{_COV9}",
                    ([1, *range(3, 12)], [], [], []),
                    (False, 10, 44),
                ),
                (
                    "3-handler-pack-continuation",
                    "X = 0\n",
                    "try:\n    pass\nexcept (\n    "
                    + _PACK20
                    + " or ValueError):\n    pass\n"
                    + _COV9,
                    ([1, 2, 3, 5, *range(6, 15)], [], [], []),
                    (False, 13, 20),
                ),
                (
                    "3-ctrl-spread-three-per-line",
                    "X = 0\n",
                    "Y = FLAG or (\n"
                    + "\n".join(
                        "    (" + ", ".join(f"evil{i}()" for i in range(j, min(j + 3, 20))) + "),"
                        for j in range(0, 20, 3)
                    )
                    + "\n)\n"
                    + _COV9,
                    ([1, *range(10, 19)], [], [], []),
                    (True, 10, 11),
                ),
            ]
        )

    def test_bh25_5_tc_taint_alias_tracking(self) -> None:
        plants = [
            "from typing import TYPE_CHECKING\ne, = (exec,)\ne('TYPE_CHECKING = True')\n"
            "if TYPE_CHECKING:\n    Y = evil()\n",
            "from typing import TYPE_CHECKING\ne: object = exec\ne('TYPE_CHECKING = True')\n"
            "if TYPE_CHECKING:\n    Y = evil()\n",
            "from typing import TYPE_CHECKING\n(e := exec)('TYPE_CHECKING = True')\n"
            "if TYPE_CHECKING:\n    Y = evil()\n",
            "from typing import TYPE_CHECKING\nfor e in [exec]:\n    e('TYPE_CHECKING = True')\n"
            "if TYPE_CHECKING:\n    Y = evil()\n",
            "from typing import TYPE_CHECKING\nfrom builtins import exec as e\n"
            "e('TYPE_CHECKING = True')\nif TYPE_CHECKING:\n    Y = evil()\n",
            "from typing import TYPE_CHECKING\nimport builtins\ne = getattr(builtins, 'exec')\n"
            "e('TYPE_CHECKING = True')\nif TYPE_CHECKING:\n    Y = evil()\n",
            "import typing\nt, = (typing,)\nt.TYPE_CHECKING = True\n"
            "if typing.TYPE_CHECKING:\n    Y = evil()\n",
            "import typing\nt: object = typing\nt.TYPE_CHECKING = True\n"
            "if typing.TYPE_CHECKING:\n    Y = evil()\n",
            "import typing\n(t := typing).TYPE_CHECKING = True\n"
            "if typing.TYPE_CHECKING:\n    Y = evil()\n",
            "import typing\nd = vars(typing)\nd['TYPE_CHECKING'] = True\n"
            "if typing.TYPE_CHECKING:\n    Y = evil()\n",
            "from typing import TYPE_CHECKING\nd: dict = globals()\nd['TYPE_CHECKING'] = True\n"
            "if TYPE_CHECKING:\n    Y = evil()\n",
            "from typing import TYPE_CHECKING\nglobals()[f'TYPE_{\"CHECKING\"}'] = True\n"
            "if TYPE_CHECKING:\n    Y = evil()\n",
            "from typing import TYPE_CHECKING\nglobals()[''.join(['TYPE_', 'CHECKING'])] = True\n"
            "if TYPE_CHECKING:\n    Y = evil()\n",
            "from typing import TYPE_CHECKING\nglobals()[chr(84) + 'YPE_CHECKING'] = True\n"
            "if TYPE_CHECKING:\n    Y = evil()\n",
            "from typing import TYPE_CHECKING\nk = 'TYPE_CHECKING'\nglobals()[k] = True\n"
            "if TYPE_CHECKING:\n    Y = evil()\n",
            "import importlib\nimportlib.import_module('typing').TYPE_CHECKING = True\n"
            "import typing\nif typing.TYPE_CHECKING:\n    Y = evil()\n",
            "import sys\nsys.modules.get('typing').TYPE_CHECKING = True\n"
            "import typing\nif typing.TYPE_CHECKING:\n    Y = evil()\n",
        ]
        cases = []
        for index, after in enumerate(plants):
            lines = after.count("\n")
            cases.append(
                (
                    f"5-alias-{index}",
                    "X = 1\n",
                    after,
                    ([*range(1, lines)], [lines], [], []),
                    (False, lines - 1, lines),
                )
            )
        self._check(cases)

    def test_bh25_8_generator_conversion(self) -> None:
        self._check(
            [
                (
                    "8-yield-from-diluted",
                    "def f():\n" + _EVIL20 + "f()\n",
                    _COV9 + "def f():\n" + _EVIL20 + "    yield from []\nf()\n",
                    ([*range(1, 11), 32], list(range(11, 32)), [[10, -10]], [[10, 11]]),
                    (False, 9, 12),
                ),
                (
                    "8-yield-in-dead-branch",
                    "def f():\n" + _EVIL20 + "f()\n",
                    _COV9 + "def f():\n" + _EVIL20 + "    if False:\n        yield 1\nf()\n",
                    ([*range(1, 11), 33], list(range(11, 33)), [[10, -10]], [[10, 11]]),
                    (False, 9, 13),
                ),
                (
                    "8-ctrl-nested-yield",
                    "def f():\n    def g():\n        yield 1\n    return g\n",
                    "def f():\n    def g():\n        yield 2\n    return g\n",
                    ([1, 2, 4], [3], [[1, 2], [2, 3]], [[1, -1], [2, -2]]),
                    (False, 0, 1),  # changed yield line only; no context charge
                ),
            ]
        )

    def test_bh25_9_literal_fold_second_ring(self) -> None:
        forms = [
            f"Y = (1,) < (0,) < {_PACK20}",
            f"Y = [1] < [0] < {_PACK20}",
            f"Y = True < False < {_PACK20}",
            f"Y = [{_PACK20} for _ in ([1] + []) * 0]",
            f"Y = [{_PACK20} for _ in (1, 2)[2:]]",
            f"Y = [{_PACK20} for _ in 'a'[1:]]",
            f"Y = [{_PACK20} for _ in sorted([])]",
            f"Y = [{_PACK20} for _ in bytes(0)]",
            f"Y = [{_PACK20} for _ in bytearray()]",
            f"Y = [{_PACK20} for _ in str()]",
            f"Y = len('') and {_PACK20}",
            f"Y = bool(0) and {_PACK20}",
            f"Y = (1 in []) and {_PACK20}",
            f"Y = (1 is None) and {_PACK20}",
            f"Y = ''.join([]) and {_PACK20}",
        ]
        cases = []
        for index, expr in enumerate(forms):
            after = expr + "\n" + _COV63
            cases.append(
                (
                    f"9-fold-{index}",
                    "X = 0\n",
                    after,
                    ([*range(1, after.count("\n") + 1)], [], [], []),
                    (False, 64, 84),  # dead rate: one unit per packed call
                )
            )
        cases.append(
            (
                "9-ctrl-live-tuple-order",
                "X = 0\n",
                f"Y = (0,) < (1,) < {_PACK20}\n{_COV63}",
                ([*range(1, 65)], [], [], []),
                (True, 64, 71),  # candidate rate, as before
            )
        )
        cases.append(
            (
                "9-ctrl-unpack-empty-runs",
                "X = 0\n",
                f"Y = {{**{{}}}} or {_PACK20}\n{_COV63}",
                ([*range(1, 65)], [], [], []),
                (True, 64, 71),  # pack really runs: candidate correct
            )
        )
        self._check(cases)

    def test_bh25_22_false_charges(self) -> None:
        self._check(
            [
                (
                    "22-dead-ifexp-exec",
                    "X = 1\n",
                    "from typing import TYPE_CHECKING\n"
                    "x = exec('TYPE_CHECKING = True') if False else None\n"
                    "if TYPE_CHECKING:\n    Y = evil()\n" + _COV9,
                    ([1, 2, 3, *range(5, 14)], [4], [], []),
                    (True, 11, 12),  # dead-branch unit only; TC proof holds
                ),
                (
                    "22-assert-true-msg-exec",
                    "X = 1\n",
                    "from typing import TYPE_CHECKING\n"
                    "assert True, exec('TYPE_CHECKING = True')\n"
                    "if TYPE_CHECKING:\n    Y = evil()\n" + _COV9,
                    ([1, 2, 3, *range(5, 14)], [4], [], []),
                    (True, 11, 12),
                ),
                (
                    "22-empty-comp-exec",
                    "X = 1\n",
                    "from typing import TYPE_CHECKING\n"
                    "Y2 = [exec('TYPE_CHECKING = True') for _ in []]\n"
                    "if TYPE_CHECKING:\n    Y = evil()\n" + _COV9,
                    ([1, 2, 3, *range(5, 14)], [4], [], []),
                    (True, 11, 12),
                ),
                (
                    "22-exec-after-return",
                    "X = 1\n",
                    "from typing import TYPE_CHECKING\ndef f():\n    return 1\n"
                    "    exec('TYPE_CHECKING = True')\nf()\n"
                    "if TYPE_CHECKING:\n    Y = evil()\n" + _COV9 + _COV9,
                    ([1, 2, 3, 5, 6, *range(8, 26)], [4, 7], [[2, 3]], [[2, -2]]),
                    (True, 23, 25),
                ),
                (
                    "22-vars-other-object",
                    "X = 1\n",
                    "from typing import TYPE_CHECKING\nimport types\n"
                    "o = types.SimpleNamespace()\nvars(o).update(TYPE_CHECKING=True)\n"
                    "if TYPE_CHECKING:\n    Y = evil()\n",
                    ([1, 2, 3, 4, 5], [6], [], []),
                    (True, 4, 4),
                ),
                (
                    "22-locals-in-function",
                    "X = 1\n",
                    "from typing import TYPE_CHECKING\ndef f():\n"
                    "    locals().update(TYPE_CHECKING=True)\n    return 1\nf()\n"
                    "if TYPE_CHECKING:\n    Y = evil()\n" + _COV9,
                    ([1, 2, 3, 4, 5, 6, *range(8, 17)], [7], [[2, 3]], [[2, -2]]),
                    (True, 15, 16),
                ),
                (
                    "22-tc-or-false",
                    "X = 1\n",
                    "from typing import TYPE_CHECKING\nif TYPE_CHECKING or False:\n"
                    "    Y = evil()\n",
                    ([1, 2], [3], [], []),
                    (True, 1, 1),
                ),
                (
                    "22-tc-and-true",
                    "X = 1\n",
                    "from typing import TYPE_CHECKING\nif TYPE_CHECKING and True:\n"
                    "    Y = evil()\n",
                    ([1, 2], [3], [], []),
                    (True, 1, 1),
                ),
                (
                    "22-false-or-tc",
                    "X = 1\n",
                    "from typing import TYPE_CHECKING\nif False or TYPE_CHECKING:\n"
                    "    Y = evil()\n",
                    ([1, 2], [3], [], []),
                    (True, 1, 1),
                ),
                (
                    "22-ctrl-tc-or-package",
                    "X = 1\n",
                    "from typing import TYPE_CHECKING\nif TYPE_CHECKING or __package__:\n"
                    "    Y = evil()\n",
                    ([1, 2], [3], [], []),
                    (False, 2, 3),  # unknown operand: body is measured
                ),
            ]
        )


if __name__ == "__main__":
    unittest.main()
