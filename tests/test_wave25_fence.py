"""Wave-25 fence/discrimination repairs (BH25-6/10/23/24/25/26/27).

Every plant names the refusal it must produce; every control is the
genuine shape that must keep passing, so removing a guard (the
named mutant for each class) fails a named test.
"""

from __future__ import annotations

import ast
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tests.test_a3_error_taxonomy import _evasive_raises_in_source  # noqa: E402
from tests.test_cycle282_test_integrity_conventions import (  # noqa: E402
    _direct_collections,
    _hypothesis_census,
)
from tests.test_cycle318_wave23_fence import (  # noqa: E402
    _genuine_tar,
    _pax_record,
    _sdist_bytes,
    _tar_member,
)
from tools import artifact_census as ac  # noqa: E402
from tools import artifact_manifest as am  # noqa: E402
from tools.lock_hash_truth import EXPECTED_LOCK_FILES, load_manifest  # noqa: E402

_HEADER = (
    "from hypothesis import given, settings\n"
    "from tests._test_conventions import property_settings\n"
)


def _census(source: str) -> tuple[list[str], int]:
    return _hypothesis_census(ast.parse(source))


class DiscriminationThirdOrderTests(unittest.TestCase):
    """BH25-6: extraction closure third-order (mutant: drop the
    third-order layer and every plant below goes census-clean)."""

    def test_extraction_verbs_refused(self) -> None:
        for plant in (
            "from operator import itemgetter\nitemgetter(0)([exec])('g=given')\n",
            "from operator import itemgetter\na=itemgetter(0)\na([exec])('g=given')\n",
            "next(map(id,[exec]))('g=given')\n",
            "next(filter(None,[exec]))('g=given')\n",
            "[exec].pop()('g=given')\n",
            "{'e':exec}.pop('e')('g=given')\n",
            "{exec}.pop()('g=given')\n",
            "(*[exec],)[0]('g=given')\n",
            "[exec].copy()[0]('g=given')\n",
            "{k:v for k,v in [('e',exec)]}['e']('g=given')\n",
            "from collections import deque\ndeque([exec]).pop()('g=given')\n",
            "from itertools import chain\nnext(chain([exec]))('g=given')\n",
            "from functools import reduce\nreduce(lambda a,b:b,[exec])('g=given')\n",
        ):
            violations, _given = _census(_HEADER + plant)
            self.assertTrue(violations, plant)

    def test_selector_and_dict_access_refused(self) -> None:
        for plant in (
            "import builtins\nfrom operator import attrgetter\n"
            "attrgetter('exec','eval')(builtins)[0]('g=given')\n",
            "import builtins\nfrom operator import attrgetter\n"
            "[attrgetter('exec')][0](builtins)('g=given')\n",
            "import builtins\nfrom functools import partial\nfrom operator import attrgetter\n"
            "partial(attrgetter,'exec')()(builtins)('g=given')\n",
            "from functools import partial\n"
            "partial(partial(getattr,__builtins__))('exec')('g=given')\n",
            "globals().__getitem__('__builtins__')['exec']('g=given')\n",
            "from operator import getitem\ngetitem(globals(),'__builtins__')['exec']('g=given')\n",
            "getattr(globals(),'get')('__builtins__')['exec']('g=given')\n",
            "dict.get(globals(),'__builtins__')['exec']('g=given')\n",
            "from operator import methodcaller\n"
            "methodcaller('get','__builtins__')(globals())['exec']('g=given')\n",
            "from operator import call\ncall(exec,'g=given')\n",
            "def f(): pass\nf.__globals__['__builtins__']['exec']('g=given')\n",
            "import sys\n"
            "next(v for v in sys.modules.values() if v.__name__=='builtins')"
            ".exec('g=given')\n",
        ):
            violations, _given = _census(_HEADER + plant)
            self.assertTrue(violations, plant)

    def test_return_carriage_refused(self) -> None:
        for plant in (
            "f=lambda: exec\nf()('g=given')\n",
            "def make():\n    return [exec]\nmake()[0]('g=given')\n",
            "def ident(x):\n    return x\nident(exec)('g=given')\n",
            "class C:\n    @property\n    def e(self):\n        return exec\nC().e('g=given')\n",
            "class D:\n    def __get__(self,obj,objtype=None):\n        return exec\n"
            "class C:\n    e=D()\nC().e('g=given')\n",
            "class M(type):\n    def __getattr__(cls,name):\n        return exec\n"
            "class C(metaclass=M):\n    pass\nC.e('g=given')\n",
        ):
            violations, _given = _census(_HEADER + plant)
            self.assertTrue(violations, plant)

    def test_applied_given_and_settings_mutation_refused(self) -> None:
        for plant in (
            "from functools import partial\ndef f(x): pass\npartial(given,x=1)(f)\n",
            "def f(x): pass\ngiven(x=1).__call__(f)\n",
            "from operator import call\ndef f(x): pass\ncall(given(x=1),f)\n",
            "from operator import itemgetter\ndef f(x): pass\nitemgetter(0)([given(x=1)])(f)\n",
            "[given(x=1)].pop()(lambda x: None)\n",
        ):
            violations, given = _census(_HEADER + plant)
            self.assertTrue(violations, plant)
            self.assertGreaterEqual(given, 1, plant)
        for plant in (
            "from operator import setitem\nFUZZ=property_settings(50)\n"
            "setitem(vars(FUZZ),'_derandomize',False)\n",
            "from operator import methodcaller\nFUZZ=property_settings(50)\n"
            "methodcaller('update',{'_derandomize':False})(vars(FUZZ))\n",
            "FUZZ=property_settings(50)\nd=vars(FUZZ)\nd['_derandomize']=False\n",
            "FUZZ=property_settings(50)\nd=vars(FUZZ)\nd.update({'_derandomize':False})\n",
        ):
            violations, _given = _census(_HEADER + plant)
            self.assertTrue(any("mutated" in item for item in violations), (plant, violations))

    def test_controls_clean_and_collections_found(self) -> None:
        violations, given = _census(
            _HEADER + "@given(x=1)\n@property_settings(50)\ndef t(x): pass\n"
        )
        self.assertEqual((violations, given), ([], 1))
        violations, _given = _census(
            _HEADER + "from operator import itemgetter\nx=itemgetter(0)([1,2])\n"
            "y=[1].pop()\nz={'a':1}.get('a')\n"
        )
        self.assertEqual(violations, [])
        for source in (
            "from pathlib import Path\nfrom operator import itemgetter\n"
            "ROOT=Path('.')\nitemgetter(0)([ROOT.glob])('*')\n",
            "from pathlib import Path\nROOT=Path('.')\n[ROOT.glob].pop()('*')\n",
            "from pathlib import Path\nfrom operator import call\n"
            "ROOT=Path('.')\ncall(ROOT.glob,'*')\n",
            "from pathlib import Path\nfrom collections import deque\n"
            "ROOT=Path('.')\ndeque([ROOT.glob]).pop()('*')\n",
        ):
            self.assertTrue(_direct_collections(source), source)


class A3ThirdOrderTests(unittest.TestCase):
    """BH25-10: A3 closure third-order."""

    def test_evasive_plants_flagged_controls_clean(self) -> None:
        for plant in (
            "def f():\n    raise globals().__getitem__('ValueError')('x')\n",
            "from operator import getitem\n"
            "def f():\n    raise getitem(globals(),'ValueError')('x')\n",
            "import builtins\ndef f():\n    raise dict.get(vars(builtins),'ValueError')('x')\n",
            "import builtins\nfrom operator import attrgetter\n"
            "def f():\n    raise [attrgetter('ValueError')][0](builtins)('x')\n",
            "import builtins\nfrom functools import partial\nfrom operator import attrgetter\n"
            "def f():\n    raise partial(attrgetter,'ValueError')()(builtins)('x')\n",
            "def g(): pass\ndef f():\n    raise g.__globals__['ValueError']('x')\n",
            "from operator import itemgetter\n"
            "def f():\n    itemgetter(0)([exec])(\"raise ValueError('x')\")\n",
            "def f():\n    [exec].pop()(\"raise ValueError('x')\")\n",
            "from operator import call\ndef f():\n    call(exec,\"raise ValueError('x')\")\n",
            "from operator import methodcaller\n"
            "def f():\n    methodcaller('get','exec')(globals())"
            "(\"raise ValueError('x')\")\n",
            "g=lambda: exec\ndef f():\n    g()(\"raise ValueError('x')\")\n",
            "g=lambda: ValueError\ndef f():\n    raise g()('x')\n",
            "def apply(fn):\n    fn(ValueError)\n"
            "cb=lambda e: (_ for _ in ()).throw(e('x'))\ndef f():\n    apply(cb)\n",
            "from functools import partial\ndef apply(fn):\n    fn(ValueError)\n"
            "def f():\n    partial(apply)(lambda e: (_ for _ in ()).throw(e('x')))\n",
            "def apply(fn):\n    fn(ValueError)\n"
            "def f():\n    apply([lambda e: (_ for _ in ()).throw(e('x'))][0])\n",
            "def apply(fn):\n    fn(ValueError)\n"
            "def f():\n    next(map(lambda e:e,[apply]))"
            "(lambda e: (_ for _ in ()).throw(e('x')))\n",
        ):
            self.assertNotEqual(_evasive_raises_in_source(plant, "x.py"), [], plant)
        for control in (
            "def f():\n    raise ValueError('x')\n",
            "def f():\n    d={'a':1}\n    return d.get('a')\n",
            "def f():\n    return [1,2].pop()\n",
        ):
            self.assertEqual(_evasive_raises_in_source(control, "x.py"), [], control)


class LockCellTests(unittest.TestCase):
    """BH25-23: platform_machine per platform; deep marker."""

    def test_platform_machine_and_deep_marker(self) -> None:
        from packaging.markers import Marker

        from tests.test_wave21_wiring_pins import _lock_marker_problem, _marker_env_cells

        cells = _marker_env_cells()
        machines = {cell["sys_platform"]: cell["platform_machine"] for cell in cells}
        self.assertEqual(machines, {"linux": "x86_64", "win32": "AMD64", "darwin": "arm64"})
        marker = Marker('platform_machine == "x86_64"')
        self.assertEqual(
            [marker.evaluate(cell) for cell in cells],
            [True, False, False] * 3,
        )
        deep = "(" * 2000 + 'os_name == "posix"' + ")" * 2000
        self.assertIsNotNone(_lock_marker_problem(deep))
        self.assertIsNone(_lock_marker_problem('platform_machine == "AMD64"'))


def _producer_pax(records: bytes, member: bytes) -> bytes:
    """Pax header with the producer's own zero fields."""
    header = bytearray(_tar_member(b"././@PaxHeader", records, b"x"))
    header[100:108] = b"0000000\0"
    header[148:156] = b"        "
    header[148:156] = b"%06o\0 " % sum(header[:512])
    return bytes(header) + member


class ContainerTests(unittest.TestCase):
    """BH25-24: pax/checksum/uid spelling residuals."""

    def _judge(self, tar: bytes) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model_protocol_lab-0.2.0.tar.gz"
            path.write_bytes(_sdist_bytes(tar))
            return ac._sdist_container_findings(path)

    def test_redundant_and_empty_pax_refused(self) -> None:
        genuine = _genuine_tar()
        self.assertEqual(self._judge(genuine), [])
        for records in (
            b"",
            _pax_record("hdrcharset", "BINARY"),
            _pax_record("path", "model_protocol_lab-0.2.0/CHANGELOG.md"),
            _pax_record("uname", "root"),
            _pax_record("mtime", "1700000000"),
            _pax_record("uid", "0"),
        ):
            self.assertTrue(self._judge(_producer_pax(records, genuine)), records[:40])
        # Genuine producer-shaped pax still accepts: fractional
        # mtime and a long uname the header truncates.
        self.assertEqual(
            self._judge(_producer_pax(_pax_record("mtime", "0.5"), genuine)),
            [],
        )

    def test_spellings_and_pax_own_fields_refused(self) -> None:
        genuine = _genuine_tar()
        self.assertIsNotNone(ac._pax_problem(b"015 uname=root\n"))
        self.assertIsNotNone(ac._pax_problem(b"+15 uname=root\n"))
        for mutate in (
            lambda raw: raw.__setitem__(slice(148, 156), raw[148:154] + b"\0X"),
            lambda raw: raw.__setitem__(slice(148, 156), b" " + raw[148:154] + b"\0"),
            lambda raw: raw.__setitem__(slice(108, 116), b"        "),
        ):
            raw = bytearray(genuine)
            mutate(raw)
            if raw[108:116] == b"        ":
                raw[148:156] = b"        "
                raw[148:156] = b"%06o\0 " % sum(raw[:512])
            self.assertTrue(self._judge(bytes(raw)))
        # Pax header's own mode/uname payload.
        header = bytearray(_producer_pax(_pax_record("mtime", "0.5"), genuine)[:1024])
        header[100:108] = b"0007777\0"
        header[265:273] = b"EVILUSER"
        header[148:156] = b"        "
        header[148:156] = b"%06o\0 " % sum(header[:512])
        self.assertTrue(self._judge(bytes(header) + genuine))


class SbomSemanticsTests(unittest.TestCase):
    """BH25-25: marker/version semantics; huge-digit fail-closed."""

    def test_marker_semantics(self) -> None:
        cases = {
            'sys_platform > "a"': False,
            'sys_platform <= "linux"': True,
            '"linux" != python_version': False,
            'python_version != "linux"': True,
            '"3.11" ~= python_version': False,
            'python_full_version ~= "3.11"': True,
            'python_version < "1!3.12"': True,
            'python_version >= "3.12a1"': True,
            '"3.12+local" == python_version': True,
            'python_version == "3.12+local"': False,
            '"3.12a1" < python_version': False,
            'python_version < "3.12+local"': False,
            'python_version === "3.12"': True,
            'python_version === "3.12.0"': False,
        }
        for marker, expected in cases.items():
            self.assertEqual(am._marker_eval(marker, frozenset()), expected, marker)
        with self.assertRaises(am.ManifestFailure):
            am._marker_eval('python_version == "3.' + "9" * 5000 + '"', frozenset())
        with self.assertRaises(am.ManifestFailure):
            am._marker_eval('sys_platform ~= "linux"', frozenset())

    def test_version_semantics(self) -> None:
        cases = (
            ("2.0a1", (("~=", "1.0"),), False),
            ("1.0+abc", (("<=", "1.0"),), True),
            ("1.0+abc", ((">=", "1.0"),), True),
            ("1.0", (("~=", "1.0"),), True),
            ("1." + "9" * 5000, (("==", "1.0"),), False),
            ("9" * 5000 + "!1.0", (("==", "1.0"),), False),
        )
        for version, specifiers, expected in cases:
            self.assertEqual(
                am._version_satisfies(version, specifiers), expected, (version[:20], specifiers)
            )
        key_abc = am._version_key("1.0+abc")
        key_one = am._version_key("1.0+1")
        assert key_abc is not None and key_one is not None
        self.assertLess(key_abc, key_one)


class MetadataTests(unittest.TestCase):
    """BH25-26: malformed [project] collapse."""

    _META = (
        "Metadata-Version: 2.4\nName: model-protocol-lab\nVersion: 0.2.0\n"
        "License-File: LICENSE\nDynamic: license-file\n"
    )

    def _source(self, tmp: str, extra: str, meta: str | None = None) -> list[str]:
        root = Path(tmp)
        (root / "LICENSE").write_text("MIT\n", encoding="utf-8")
        (root / "pyproject.toml").write_text(
            '[build-system]\nrequires=["setuptools==84.2.1"]\n[project]\n'
            'name="model-protocol-lab"\nversion="0.2.0"\n' + extra,
            encoding="utf-8",
        )
        return ac._metadata_findings(
            "wheel", "METADATA", meta or self._META, root, ac._project_table(root)
        )

    def test_declaration_shapes_refused_control_clean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self._source(tmp, ""), [])
        cases = (
            (
                'license="Not-A-License"\n',
                self._META.replace(
                    "License-File:", "License-Expression: Not-A-License\nLicense-File:"
                ),
            ),
            ('keywords=[""]\n', self._META + "Keywords: \n"),
            (
                'classifiers=["A :: B","A :: B"]\n',
                self._META + "Classifier: A :: B\nClassifier: A :: B\n",
            ),
            (
                '[project.urls]\n"a,b"="https://example.com"\n',
                self._META + "Project-URL: a,b, https://example.com\n",
            ),
            ('authors=[{name="Doe, Jane"}]\n', self._META + "Author: Doe, Jane\n"),
            (
                'dependencies=["alpha>=1","alpha>=1"]\n',
                self._META + "Requires-Dist: alpha>=1\nRequires-Dist: alpha>=1\n",
            ),
            ('description=""\n', self._META + "Summary: \n"),
            ('readme="/etc/hostname"\n', self._META + "\nbody\n"),
            ('readme="../outside.txt"\n', self._META + "\nbody\n"),
            (
                '[project.optional-dependencies]\nHF=["alpha>=1"]\nhf=["alpha>=1"]\n',
                self._META + "Provides-Extra: hf\nProvides-Extra: hf\n"
                'Requires-Dist: alpha>=1; extra == "hf"\n'
                'Requires-Dist: alpha>=1; extra == "hf"\n',
            ),
        )
        for extra, meta in cases:
            with tempfile.TemporaryDirectory() as tmp:
                self.assertTrue(self._source(tmp, extra, meta), extra)

    def test_entry_point_collision_and_empty_target(self) -> None:
        for extra, text in (
            (
                '[project.scripts]\nfoo="mod:foo"\n'
                '[project.entry-points.console_scripts]\nbar="mod:bar"\n',
                "[console_scripts]\nbar = mod:bar\n",
            ),
            ('[project.scripts]\nfoo=""\n', "[console_scripts]\nfoo = \n"),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "LICENSE").write_text("MIT\n", encoding="utf-8")
                (root / "pyproject.toml").write_text(
                    '[project]\nname="model-protocol-lab"\nversion="0.2.0"\n' + extra,
                    encoding="utf-8",
                )
                self.assertTrue(
                    ac._entry_points_findings(
                        "wheel", "entry_points.txt", text, ac._project_table(root)
                    ),
                    extra,
                )


class HashTruthShapeTests(unittest.TestCase):
    """BH25-27: offline shape layer (truth remains --check-only)."""

    def _doc(self) -> dict:
        return {
            "schema": "lock-hash-truth-3",
            "source": "https://pypi.org/pypi/<name>/<version>/json",
            "releases": {
                "name==1.0": {
                    "files": [{"filename": "name-1.0-py3-none-any.whl", "sha256": "a" * 64}],
                    "yanked_files": [],
                    "requires_python": ">=3.11",
                    "requires_dist": [],
                    "license": {"value": "MIT", "source": "pypi:license_expression"},
                }
            },
            "lock_pins": {
                Path(relative).name: [
                    {"name": "name", "version": "1.0", "extras": [], "marker": ""}
                ]
                for relative in EXPECTED_LOCK_FILES
            },
        }

    def _judge(self, doc: dict) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hash_truth.json"
            path.write_text(json.dumps(doc), encoding="utf-8")
            load_manifest(path)

    def test_shape_forgeries_refused_control_clean(self) -> None:
        self._judge(self._doc())
        # The genuine recorded manifest still loads.
        load_manifest(REPO_ROOT / "tools" / "requirements" / "hash_truth.json")
        mutations = []
        doc = self._doc()
        doc["releases"]["name==1.0"]["requires_dist"] = [
            {
                "name": "alpha",
                "extras": [],
                "specifier": "",
                "marker": "(" * 2000 + 'os_name == "posix"' + ")" * 2000,
            }
        ]
        mutations.append(doc)
        doc = self._doc()
        doc["releases"]["name==1.0.0"] = copy.deepcopy(doc["releases"]["name==1.0"])
        doc["releases"]["name==1.0.0"]["files"] = [
            {"filename": "name-1.0.0-py3-none-any.whl", "sha256": "b" * 64}
        ]
        mutations.append(doc)
        doc = self._doc()
        doc["releases"]["name==01.0"] = doc["releases"].pop("name==1.0")
        mutations.append(doc)
        doc = self._doc()
        doc["releases"]["name==1.0"]["files"][0]["filename"] = "NAME-1.0-py3-none-any.whl"
        mutations.append(doc)
        doc = self._doc()
        doc["releases"]["name==1.0"]["requires_dist"] = [
            {
                "name": "alpha",
                "extras": [],
                "specifier": ">=1",
                "marker": "",
                "url": "https://evil.example/alpha.whl",
            }
        ]
        mutations.append(doc)
        doc = self._doc()
        doc["releases"]["name==1.0"]["requires_dist"] = [
            {
                "name": "alpha",
                "extras": [],
                "specifier": "",
                "marker": "",
                "url": "file:///etc/passwd",
            }
        ]
        mutations.append(doc)
        doc = self._doc()
        next(iter(doc["lock_pins"].values()))[0]["name"] = "ghost"
        mutations.append(doc)
        doc = self._doc()
        next(iter(doc["lock_pins"].values()))[0]["version"] = "01.0"
        mutations.append(doc)
        for mutated in mutations:
            with self.assertRaises(ValueError):
                self._judge(mutated)


if __name__ == "__main__":
    unittest.main()
