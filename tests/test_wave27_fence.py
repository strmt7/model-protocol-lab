"""Wave-27 fence/discrimination regressions (BH27-6/10/12, B27-1..4).

Discrimination plants are the runtime-proven census-clean routes
from the wave-27 lane-B hunt. Extraction/construction spellings
flag per se, matching their already-flagged siblings (immediate
``exec.__call__``, ``getattr(builtins, 'exec')``, f-string/chr/
bytes payloads); plain-name stored forms stay payload-judged, so
the wave-26 clean-payload controls keep holding.
"""

from __future__ import annotations

import ast
import unittest

from tests.test_cycle282_test_integrity_conventions import (
    _direct_collections,
    _hypothesis_census,
)
from tools import artifact_manifest as am
from tools.release_policy import _native_dependency_scope

_HEADER = (
    "from hypothesis import given, settings\n"
    "from tests._test_conventions import property_settings\n"
    "FUZZ = property_settings(max_examples=10)\n"
)


def _census(body: str) -> tuple[list[str], int]:
    return _hypothesis_census(ast.parse(_HEADER + body))


class Bh276VarsUpdateTests(unittest.TestCase):
    """BH27-6(a): direct vars(FUZZ).update mutates the profile."""

    def test_vars_fuzz_update_flagged(self) -> None:
        for body in (
            "vars(FUZZ).update(_derandomize=False)\n",
            "vars(FUZZ).update(derandomize=False)\n",
            "vars(FUZZ).update({'_max_examples': 1})\n",
        ):
            with self.subTest(body=body):
                violations, _given = _census(body)
                self.assertTrue(
                    any("mutated after construction" in item for item in violations),
                    violations,
                )

    def test_vars_controls_clean(self) -> None:
        for body in (
            "d = vars(FUZZ)\nx = d.get('_derandomize')\n",
            "class C: pass\nc = C()\nvars(c).update(x=1)\n",
            "d = dict(vars(FUZZ))\nd.update(_derandomize=False)\n",
        ):
            with self.subTest(body=body):
                violations, _given = _census(body)
                self.assertEqual(violations, [], violations)


class Bh276DecoratorFactoryTests(unittest.TestCase):
    """BH27-6(b): a factory returning given(...) is a given."""

    def test_factory_given_counted_and_judged(self) -> None:
        plants = {
            "direct_return": "def deco():\n    return given(x=1)\n@deco()\ndef test_a(x): pass\n",
            "return_var": (
                "def deco():\n    g = given(x=1)\n    return g\n@deco()\ndef test_a(x): pass\n"
            ),
            "lambda_factory": "deco = lambda: given(x=1)\n@deco()\ndef test_a(x): pass\n",
            "conditional_return": (
                "def deco():\n    return given(x=1) if True else given(y=2)\n"
                "@deco()\ndef test_a(x): pass\n"
            ),
            "partial_given": (
                "from functools import partial\n"
                "def deco():\n    return partial(given, x=1)\n"
                "@deco()\ndef test_a(x): pass\n"
            ),
            "module_var_return": (
                "g = given(x=1)\ndef deco():\n    return g\n@deco()\ndef test_a(x): pass\n"
            ),
        }
        for name, body in plants.items():
            with self.subTest(plant=name):
                violations, given = _census(body)
                self.assertEqual(given, 1, f"{name}: given={given} {violations}")
                self.assertTrue(
                    any("without the shared profile" in item for item in violations),
                    f"{name}: {violations}",
                )

    def test_factory_settings_flagged(self) -> None:
        violations, given = _census(
            "def deco():\n    return settings(derandomize=False)\n@deco()\ndef test_a(x): pass\n"
        )
        self.assertEqual(given, 0)
        self.assertTrue(any("settings" in item for item in violations), violations)

    def test_factory_controls(self) -> None:
        violations, given = _census(
            "def deco():\n    return given(x=1)\n@FUZZ\n@deco()\ndef test_a(x): pass\n"
        )
        self.assertEqual((violations, given), ([], 1))
        violations, given = _census("def deco():\n    return FUZZ\n@deco()\ndef test_a(x): pass\n")
        self.assertEqual((violations, given), ([], 0))
        violations, given = _census("def deco():\n    return given(x=1)\n")
        self.assertEqual((violations, given), ([], 0))


class Bh276DynamicRouteTests(unittest.TestCase):
    """BH27-6(c)(d)(e): join payloads, stored __call__, module routes."""

    def test_join_built_payloads_flagged(self) -> None:
        plants = {
            "join_list": "exec(''.join(['x', '=', '1']))\n",
            "join_map_chr": "exec(''.join(map(chr, [120, 61, 49])))\n",
            "join_stored": "c = ''.join(['x', '=1'])\nexec(c)\n",
            "eval_join": "eval(''.join(['1', '+', '1']))\n",
            "join_tracked": "exec(''.join(['FU', 'ZZ=None']))\n",
        }
        for name, body in plants.items():
            with self.subTest(plant=name):
                violations, _given = _census(body)
                self.assertTrue(violations, f"{name} census-clean")

    def test_stored_bound_call_flagged(self) -> None:
        plants = {
            "stored_exec_call": "e = exec.__call__\ne('y=2')\n",
            "stored_eval_call": "e = eval.__call__\ne('1+1')\n",
            "getattr_exec_call": "e = getattr(exec, '__call__')\ne('FUZZ=None')\n",
            "getattr_eval_call_nonconst": (
                "e = getattr(eval, '__call__')\ncode = input()\ne(code)\n"
            ),
            "attrgetter_call": (
                "from operator import attrgetter\n"
                "e = attrgetter('__call__')(exec)\ne('FUZZ=None')\n"
            ),
            "getattribute_call": "e = exec.__getattribute__('__call__')\ne('FUZZ=None')\n",
        }
        for name, body in plants.items():
            with self.subTest(plant=name):
                violations, _given = _census(body)
                self.assertTrue(violations, f"{name} census-clean")

    def test_builtins_module_routes_flagged(self) -> None:
        plants = {
            "importlib_exec": (
                "import importlib\nimportlib.import_module('builtins').exec('z=3')\n"
            ),
            "sys_modules_exec": "import sys\nsys.modules['builtins'].exec('w=4')\n",
            "importlib_eval": (
                "import importlib\nimportlib.import_module('builtins').eval('1+1')\n"
            ),
            "sys_modules_eval": "import sys\nsys.modules['builtins'].eval('1+1')\n",
            "stored_module_route": (
                "import importlib\nb = importlib.import_module('builtins')\nb.exec('z=3')\n"
            ),
            "stored_sys_modules_route": (
                "import sys\nb = sys.modules['builtins']\nb.eval('1+1')\n"
            ),
        }
        for name, body in plants.items():
            with self.subTest(plant=name):
                violations, _given = _census(body)
                self.assertTrue(violations, f"{name} census-clean")

    def test_dynamic_controls_clean(self) -> None:
        controls = {
            "const_exec": "exec('x = 1')\n",
            "stored_exec_clean": "e = [exec].pop()\ndef t(): e('x = 1')\n",
            "join_str": "s = ''.join(['a', 'b'])\n",
            "builtins_import_exec_clean": "import builtins\nbuiltins.exec('z=3')\n",
            "importlib_other_module": (
                "import importlib\nm = importlib.import_module('json')\nx = m.dumps({})\n"
            ),
        }
        for name, body in controls.items():
            with self.subTest(control=name):
                violations, _given = _census(body)
                self.assertEqual(violations, [], f"{name}: {violations}")


class Bh276CollectionsGetattributeTests(unittest.TestCase):
    """BH27-6(f): __getattribute__ selection of a collection verb."""

    def test_getattribute_routes_found(self) -> None:
        plants = {
            "direct": (
                "from pathlib import Path\nroot = Path('.')\n"
                "found = list(root.__getattribute__('glob')('*'))\n"
            ),
            "rglob": (
                "from pathlib import Path\nroot = Path('.')\n"
                "found = list(root.__getattribute__('rglob')('*'))\n"
            ),
            "object_form": (
                "from pathlib import Path\nroot = Path('.')\n"
                "found = list(object.__getattribute__(root, 'glob')('*'))\n"
            ),
            "getattr_form": (
                "from pathlib import Path\nroot = Path('.')\n"
                "found = list(getattr(root, '__getattribute__')('glob')('*'))\n"
            ),
            "stored": (
                "from pathlib import Path\nroot = Path('.')\n"
                "g = root.__getattribute__('glob')\nfound = list(g('*'))\n"
            ),
            "nonconst_path_base": (
                "from pathlib import Path\nroot = Path('.')\nname = input()\n"
                "found = list(root.__getattribute__(name)('*'))\n"
            ),
        }
        for name, source in plants.items():
            with self.subTest(plant=name):
                self.assertTrue(_direct_collections(source), f"{name} census-clean")

    def test_getattribute_controls_clean(self) -> None:
        controls = {
            "innocent_attr": "class C:\n    pass\nc = C()\nx = c.__getattribute__('real')\n",
            "object_innocent": (
                "class C:\n    def __getattribute__(self, name):\n"
                "        return object.__getattribute__(self, name)\n"
            ),
            "nonconst_generic": "def t(obj, name):\n    return obj.__getattribute__(name)\n",
        }
        for name, source in controls.items():
            with self.subTest(control=name):
                self.assertEqual(_direct_collections(source), [], name)


_BASE = (
    "[build-system]\n"
    'requires = ["setuptools==84.2.1"]\n'
    'build-backend = "setuptools.build_meta"\n'
    "[project]\n"
    'name = "model-protocol-lab"\n'
    'version = "0.2.0"\n'
    "dependencies = []\n"
)


def _status(extra: str) -> str:
    return str(_native_dependency_scope(_BASE + extra)["status"])


class B271FlitSiblingTests(unittest.TestCase):
    """B27-1: flit requires-extra/dev-requires match requires."""

    def test_flit_siblings_unqualified(self) -> None:
        self.assertEqual(
            _status('[tool.flit.metadata]\nrequires = ["vllm==0.33.0"]\n'), "unqualified"
        )
        self.assertEqual(
            _status('[tool.flit.metadata.requires-extra]\nserve = ["vllm==0.33.0"]\n'),
            "unqualified",
        )
        self.assertEqual(
            _status('[tool.flit.metadata]\ndev-requires = ["vllm==0.33.0"]\n'),
            "unqualified",
        )

    def test_flit_control_excluded(self) -> None:
        self.assertEqual(_status(""), "excluded")
        self.assertEqual(_status('[tool.flit.metadata]\nauthor = "x"\n'), "excluded")


class B272UvBuildConstraintTests(unittest.TestCase):
    """B27-2: uv build-constraint-dependencies scanned like constraints."""

    def test_build_constraint_blocked(self) -> None:
        self.assertEqual(
            _status('[tool.uv]\nconstraint-dependencies = ["vllm==0.33.0"]\n'), "blocked"
        )
        self.assertEqual(
            _status('[tool.uv]\nbuild-constraint-dependencies = ["vllm==0.33.0"]\n'),
            "blocked",
        )
        self.assertEqual(
            _status('[tool.uv]\nbuild-constraint-dependencies = ["vllm>=0.33"]\n'),
            "unqualified",
        )

    def test_build_constraint_control_excluded(self) -> None:
        self.assertEqual(
            _status('[tool.uv]\nbuild-constraint-dependencies = ["setuptools==84.2.1"]\n'),
            "excluded",
        )


class LeadL1WrapperNameTests(unittest.TestCase):
    """L1: declared vllm-* wrapper dists fail closed (unqualified)."""

    def test_wrapper_names_unqualified(self) -> None:
        for name in (
            "vllm-metal",
            "vllm-ascend",
            "vllm-omni",
            "vllm-tpu",
            "vllm-rocm",
            "vllm-xpu",
            "vllm-cpu-extra",
        ):
            with self.subTest(name=name):
                self.assertEqual(
                    _status(f'[project.optional-dependencies]\nserve = ["{name}==0.33.0"]\n'),
                    "unqualified",
                )

    def test_native_controls_hold(self) -> None:
        self.assertEqual(
            _status('[project.optional-dependencies]\nserve = ["vllm==0.33.0"]\n'),
            "blocked",
        )
        self.assertEqual(
            _status('[project.optional-dependencies]\nserve = ["innocent==1.0"]\n'),
            "excluded",
        )


class B274SbomMarkerSpellingTests(unittest.TestCase):
    """B27-4: marker version literals match packaging semantics."""

    def test_spellings_match_packaging(self) -> None:
        from packaging.markers import Marker

        markers = [
            'python_version == "v3.12"',
            'python_version != "v3.12"',
            'python_version == "V3.12"',
            'python_version == " 3.12"',
            'python_version == "3.12 "',
            'python_version < "3.12-1"',
            'python_version == "3.12-1"',
            'python_full_version == "3.12-1"',
            'python_version == "v3.12.*"',
            'python_version == " 3.12.*"',
            'python_version == "3.12.* "',
            'python_version ~= "v3.12"',
            'python_version ~= " 3.12 "',
            'python_version ~= "3.12-1"',
            'python_version == "3.12-a1"',
            'python_version != "3.12-a1"',
            'python_version == "3.12dev1"',
            'python_version === "3.12 "',
            'python_version === "v3.12"',
            '"3.12 " === python_version',
            '"3.12.*" ~= python_version',
            '"3.12+local" ~= python_version',
        ]
        env = dict(am._SBOM_ENV)
        env["extra"] = ""
        for marker in markers:
            with self.subTest(marker=marker):
                self.assertEqual(
                    am._marker_eval(marker, frozenset()),
                    Marker(marker).evaluate(env),
                    marker,
                )

    def test_undefined_compatible_refuses(self) -> None:
        for marker in (
            'python_version ~= "3.12.*"',
            'python_version ~= "3.12+local"',
            'python_version ~= "v3.12.*"',
        ):
            with self.subTest(marker=marker), self.assertRaises(am.ManifestFailure):
                am._marker_eval(marker, frozenset())

    def test_version_key_spellings(self) -> None:
        self.assertEqual(am._version_key("v3.12"), am._version_key("3.12"))
        self.assertEqual(am._version_key(" 3.12 "), am._version_key("3.12"))
        self.assertEqual(am._version_key("3.12-1"), am._version_key("3.12.post1"))
        self.assertEqual(am._version_key("3.12.post"), am._version_key("3.12.post0"))
        self.assertEqual(am._version_key("3.12.dev"), am._version_key("3.12.dev0"))
        self.assertIsNone(am._version_key("3.12_1"))
        self.assertIsNone(am._version_key("v"))


if __name__ == "__main__":
    unittest.main()
