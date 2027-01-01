"""Wave-28 fence/discrimination regressions (BH28-6/14/15/16).

BH28-6 is the next-order census-clean ring around the wave-27
repairs: profile-dict mutation through ``__setitem__`` /
``dict.update`` / ``getattr`` / a stored bound ``update``, decorator
factories whose given rides a container, an alias, a class
``__call__``, a staticmethod, an annotated lambda or a generator,
the builtins module extracted from a container, and a stored
``__getattribute__`` selecting a collection verb. BH28-14/15 are
the uv index-redirection settings and the hatch build /
poetry requires-plugins dependency placements that read
``excluded`` while their siblings were scanned. BH28-16 is the
SBOM marker residual measured differentially against packaging:
prefix ``!=`` with a pre/post/dev/local segment under-included,
and a tab inside a quoted literal over-refused.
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


class Bh286ProfileDictTests(unittest.TestCase):
    """BH28-6(a): profile-dict mutation one spelling further out."""

    def test_profile_dict_mutation_flagged(self) -> None:
        plants = {
            "setitem_method": "vars(FUZZ).__setitem__('_derandomize', False)\n",
            "dict_setitem_method": "FUZZ.__dict__.__setitem__('_derandomize', False)\n",
            "dict_update_unbound": "dict.update(vars(FUZZ), _derandomize=False)\n",
            "getattr_update": "getattr(vars(FUZZ), 'update')(_derandomize=False)\n",
            "stored_update": "u = vars(FUZZ).update\nu(_derandomize=False)\n",
            "delitem_method": "vars(FUZZ).__delitem__('_derandomize')\n",
            "dict_setitem_unbound": "dict.__setitem__(vars(FUZZ), '_derandomize', False)\n",
            "getattr_setitem": "getattr(vars(FUZZ), '__setitem__')('_derandomize', False)\n",
            "stored_setdefault": "u = vars(FUZZ).setdefault\nu('_derandomize', False)\n",
            "alias_stored_update": "d = vars(FUZZ)\nu = d.update\nu(_derandomize=False)\n",
            "container_stored_update": "u = [vars(FUZZ).update][0]\nu(_derandomize=False)\n",
            "stored_update_alias": "u = vars(FUZZ).update\nv = u\nv(_derandomize=False)\n",
        }
        for name, body in plants.items():
            with self.subTest(plant=name):
                violations, _given = _census(body)
                self.assertTrue(
                    any("mutated after construction" in item for item in violations),
                    f"{name}: {violations}",
                )

    def test_profile_dict_controls_clean(self) -> None:
        controls = {
            "copy_stored_update": "d = dict(vars(FUZZ))\nu = d.update\nu(_derandomize=False)\n",
            "copy_setitem": "d = dict(vars(FUZZ))\nd.__setitem__('_derandomize', False)\n",
            "innocent_setitem": "d = {}\nd.__setitem__('x', 1)\n",
            "innocent_stored_update": "d = {}\nu = d.update\nu(x=1)\n",
            "innocent_getattr_update": "d = {}\ngetattr(d, 'update')(x=1)\n",
            "innocent_dict_update": "d = {}\ndict.update(d, x=1)\n",
            "read_only": "d = vars(FUZZ)\nx = d.get('_derandomize')\n",
        }
        for name, body in controls.items():
            with self.subTest(control=name):
                violations, _given = _census(body)
                self.assertEqual(violations, [], f"{name}: {violations}")


class Bh286DecoratorFactoryTests(unittest.TestCase):
    """BH28-6(b): factory forms that evaded the given denominator."""

    def test_factory_forms_counted_and_judged(self) -> None:
        plants = {
            "container_return": (
                "def deco():\n    return [given(x=1)][0]\n@deco()\ndef test_a(x): pass\n"
            ),
            "dict_return": (
                "def deco():\n    return {'g': given(x=1)}['g']\n@deco()\ndef test_a(x): pass\n"
            ),
            "alias_factory": (
                "def deco():\n    return given(x=1)\nd = deco\n@d()\ndef test_a(x): pass\n"
            ),
            "container_factory": (
                "def deco():\n    return given(x=1)\n@[deco][0]()\ndef test_a(x): pass\n"
            ),
            "class_call": (
                "class Deco:\n    def __call__(self):\n        return given(x=1)\n"
                "@Deco()()\ndef test_a(x): pass\n"
            ),
            "staticmethod": (
                "class C:\n    @staticmethod\n    def deco():\n        return given(x=1)\n"
                "@C.deco()\ndef test_a(x): pass\n"
            ),
            "annassign_lambda": "deco: object = lambda: given(x=1)\n@deco()\ndef test_a(x): pass\n",
            "generator": (
                "def deco():\n    yield given(x=1)\n@next(deco())\ndef test_a(x): pass\n"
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
            "def deco():\n    return [settings(derandomize=False)][0]\n"
            "@deco()\ndef test_a(x): pass\n"
        )
        self.assertEqual(given, 0)
        self.assertTrue(any("settings" in item for item in violations), violations)

    def test_factory_controls(self) -> None:
        controls = {
            "profiled_container": (
                "def deco():\n    return [given(x=1)][0]\n@FUZZ\n@deco()\ndef test_a(x): pass\n"
            ),
            "profiled_alias": (
                "def deco():\n    return given(x=1)\nd = deco\n@FUZZ\n@d()\ndef test_a(x): pass\n"
            ),
            "profiled_class_call": (
                "class Deco:\n    def __call__(self):\n        return given(x=1)\n"
                "@FUZZ\n@Deco()()\ndef test_a(x): pass\n"
            ),
            "profiled_generator": (
                "def deco():\n    yield given(x=1)\n@FUZZ\n@next(deco())\ndef test_a(x): pass\n"
            ),
        }
        for name, body in controls.items():
            with self.subTest(control=name):
                self.assertEqual(_census(body), ([], 1), name)
        violations, given = _census("def deco():\n    return [given(x=1)][0]\n")
        self.assertEqual((violations, given), ([], 0))
        violations, given = _census(
            "def deco():\n    return lambda f: f\n@deco()\ndef test_a(x): pass\n"
        )
        self.assertEqual((violations, given), ([], 0))


class Bh286BuiltinsContainerTests(unittest.TestCase):
    """BH28-6(c): the builtins module extracted from a container."""

    def test_container_builtins_flagged(self) -> None:
        plants = {
            "container_module": (
                "import importlib\nb = [importlib.import_module('builtins')][0]\nb.exec('z=3')\n"
            ),
            "dict_container_module": (
                "import importlib\nb = {'m': importlib.import_module('builtins')}['m']\n"
                "b.eval('1+1')\n"
            ),
            "direct_container": (
                "import importlib\n[importlib.import_module('builtins')][0].exec('z=3')\n"
            ),
            "alias_chain": (
                "import importlib\nb = importlib.import_module('builtins')\nc = b\nc.exec('z=3')\n"
            ),
            "sys_modules_container": (
                "import sys\nb = [sys.modules['builtins']][0]\nb.exec('z=3')\n"
            ),
        }
        for name, body in plants.items():
            with self.subTest(plant=name):
                violations, _given = _census(body)
                self.assertTrue(violations, f"{name} census-clean")

    def test_container_controls_clean(self) -> None:
        controls = {
            "container_json": (
                "import importlib\nm = [importlib.import_module('json')][0]\nx = m.dumps({})\n"
            ),
            "innocent_list": "xs = [1, 2]\ny = xs[0]\n",
        }
        for name, body in controls.items():
            with self.subTest(control=name):
                violations, _given = _census(body)
                self.assertEqual(violations, [], f"{name}: {violations}")


class Bh286StoredGetattributeTests(unittest.TestCase):
    """BH28-6(d): a stored __getattribute__ selecting a glob verb."""

    def test_stored_getattribute_found(self) -> None:
        plants = {
            "stored": (
                "from pathlib import Path\nroot = Path('.')\n"
                "ga = root.__getattribute__\nfound = list(ga('glob')('*'))\n"
            ),
            "stored_alias": (
                "from pathlib import Path\nroot = Path('.')\n"
                "ga = root.__getattribute__\ngb = ga\nfound = list(gb('rglob')('*'))\n"
            ),
            "stored_object": (
                "from pathlib import Path\nroot = Path('.')\n"
                "ga = object.__getattribute__\nfound = list(ga(root, 'glob')('*'))\n"
            ),
            "stored_container": (
                "from pathlib import Path\nroot = Path('.')\n"
                "ga = [root.__getattribute__][0]\nfound = list(ga('glob')('*'))\n"
            ),
            "stored_getattr_form": (
                "from pathlib import Path\nroot = Path('.')\n"
                "ga = getattr(root, '__getattribute__')\nfound = list(ga('glob')('*'))\n"
            ),
            "stored_then_bound": (
                "from pathlib import Path\nroot = Path('.')\n"
                "ga = root.__getattribute__\ng = ga('glob')\nfound = list(g('*'))\n"
            ),
            "stored_nonconst_path_base": (
                "from pathlib import Path\nroot = Path('.')\nname = input()\n"
                "ga = root.__getattribute__\nfound = list(ga(name)('*'))\n"
            ),
        }
        for name, source in plants.items():
            with self.subTest(plant=name):
                self.assertTrue(_direct_collections(source), f"{name} census-clean")

    def test_stored_getattribute_controls_clean(self) -> None:
        controls = {
            "innocent_attr": (
                "class C:\n    pass\nc = C()\nga = c.__getattribute__\nx = ga('real')\n"
            ),
            "nonconst_generic": (
                "def t(obj, name):\n    ga = obj.__getattribute__\n    return ga(name)\n"
            ),
            "object_innocent": (
                "class C:\n    def __getattribute__(self, name):\n"
                "        return object.__getattribute__(self, name)\n"
            ),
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


class Bh2814UvIndexRedirectionTests(unittest.TestCase):
    """BH28-14: uv index-redirection settings match [[tool.uv.index]]."""

    def test_uv_index_settings_unqualified(self) -> None:
        for extra in (
            '[tool.uv]\nindex-url = "https://example.invalid/simple"\n',
            '[tool.uv]\nextra-index-url = ["https://example.invalid/simple"]\n',
            '[tool.uv]\nfind-links = ["https://example.invalid/links"]\n',
            '[tool.uv.pip]\nindex-url = "https://example.invalid/simple"\n',
            '[tool.uv.pip]\nextra-index-url = ["https://example.invalid/simple"]\n',
            '[tool.uv.pip]\nfind-links = ["https://example.invalid/links"]\n',
        ):
            with self.subTest(extra=extra):
                self.assertEqual(_status(extra), "unqualified")

    def test_uv_index_controls_excluded(self) -> None:
        self.assertEqual(_status(""), "excluded")
        self.assertEqual(_status("[tool.uv]\nmanaged = false\n"), "excluded")
        self.assertEqual(_status('[tool.uv.pip]\npython = "3.12"\n'), "excluded")


class Bh2815HatchPoetryPlacementTests(unittest.TestCase):
    """BH28-15: hatch build deps and poetry requires-plugins scanned."""

    def test_hatch_build_dependencies_scanned(self) -> None:
        for extra in (
            '[tool.hatch.build.hooks.custom]\ndependencies = ["vllm==0.33.0"]\n',
            '[tool.hatch.build.targets.wheel]\ndependencies = ["vllm==0.33.0"]\n',
            '[tool.hatch.build.targets.wheel.hooks.custom]\ndependencies = ["vllm==0.33.0"]\n',
        ):
            with self.subTest(extra=extra):
                self.assertEqual(_status(extra), "blocked")
        self.assertEqual(
            _status('[tool.hatch.build.hooks.custom]\ndependencies = ["vllm-metal==0.33.0"]\n'),
            "unqualified",
        )

    def test_hatch_build_controls_excluded(self) -> None:
        self.assertEqual(
            _status('[tool.hatch.build.hooks.custom]\ndependencies = ["innocent==1.0"]\n'),
            "excluded",
        )
        self.assertEqual(
            _status('[tool.hatch.build.targets.wheel]\npackages = ["model_protocol_lab"]\n'),
            "excluded",
        )

    def test_poetry_requires_plugins_scanned(self) -> None:
        self.assertEqual(
            _status('[tool.poetry.requires-plugins]\nvllm = "0.33.0"\n'), "unqualified"
        )
        self.assertEqual(
            _status('[tool.poetry.requires-plugins]\nvllm-metal = "0.33.0"\n'),
            "unqualified",
        )
        self.assertEqual(
            _status(
                "[tool.poetry.requires-plugins]\n"
                'innocent = {git = "https://example.invalid/x.git"}\n'
            ),
            "unqualified",
        )
        self.assertEqual(
            _status('[tool.poetry]\nrequires-plugins = ["vllm==0.33.0"]\n'),
            "unqualified",
        )

    def test_poetry_requires_plugins_control_excluded(self) -> None:
        self.assertEqual(_status('[tool.poetry.requires-plugins]\ninnocent = "1.0"\n'), "excluded")


class Bh2816SbomMarkerResidualTests(unittest.TestCase):
    """BH28-16: prefix-!= and tab literals match packaging."""

    def test_markers_match_packaging(self) -> None:
        from packaging.markers import Marker

        markers = [
            'python_version != "3.12a1.*"',
            'python_version == "3.12a1.*"',
            'python_version != "3.12.post1.*"',
            'python_version == "3.12.post1.*"',
            'python_version != "3.12+local.*"',
            'python_version == "3.12+local.*"',
            'python_version != "3.12.dev1.*"',
            'python_full_version != "3.12a1.*"',
            'python_full_version == "3.12a1.*"',
            'python_version == "3.12\t"',
            'python_version != "3.12\t"',
            'python_version < "3.12\t"',
            'python_version >= "3.12\t"',
            '"3.12\t" == python_version',
            '"3.12\t" != python_version',
            'sys_platform == "lin\tux"',
            'sys_platform != "lin\tux"',
            'extra == "hf\t"',
            'python_version\t==\t"3.12"',
            'python_version == "3.12.*"',
            'python_version != "3.12.*"',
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

    def test_version_satisfies_prefix_inequality(self) -> None:
        self.assertTrue(am._version_satisfies("3.12", (("!=", "3.12a1.*"),)))
        self.assertFalse(am._version_satisfies("3.12", (("==", "3.12a1.*"),)))
        self.assertTrue(am._version_satisfies("3.12", (("!=", "3.12+local.*"),)))
        self.assertFalse(am._version_satisfies("3.12", (("!=", "3.12.*"),)))


if __name__ == "__main__":
    unittest.main()
