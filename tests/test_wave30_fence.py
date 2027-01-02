"""Wave-30 fence/discrimination regressions (BH30-13/14/17).

BH30-13 is the next census-clean ring: profile-mutator selection
through set/frozenset/tuple/setdefault/append-pop/deque/reversed/
itemgetter-list/conditional/boolop/lambda/generator/star/
enumerate/zip/min homes, and given-denominator evasion through
set-pop, comprehension-applied, property, descriptor and
itemgetter factories -- each runtime-proven unprofiled in the
wave-30 hunt. The helper-argument carriage residual is wider
than its wave-29 pin stated (it also carries ``given`` and an
applied ``given``); the widened extent is pinned here, not
claimed closed. BH30-14 is ``[[tool.uv.dependency-metadata]]``
injecting a blocked pin into uv resolution while the fence read
``excluded`` and the wiring raw census did not refuse the table.
BH30-17 is setuptools ``package-data`` / ``data-files`` shipping
prebuilt native code in the wheel while the fence read
``excluded`` (the ``finalize_distribution_options`` entry-point
sibling shares the bound).
"""

from __future__ import annotations

import ast
import pathlib
import tempfile
import unittest

from tests.test_cycle282_test_integrity_conventions import _hypothesis_census
from tests.test_wave21_wiring_pins import layer_a_raw_violations
from tools.release_policy import _native_dependency_scope

_HEADER = (
    "from hypothesis import given, settings\n"
    "from hypothesis import strategies as st\n"
    "from tests._test_conventions import property_settings\n"
    "FUZZ = property_settings(max_examples=10)\n"
)
_M = "vars(FUZZ).update"


def _census(body: str) -> tuple[list[str], int]:
    return _hypothesis_census(ast.parse(_HEADER + body))


class Bh3013MutatorSelectorTests(unittest.TestCase):
    """BH30-13(a): mutator selection homes census-clean in wave 30."""

    _PLANTS = {
        "set_next_iter": f"next(iter({{{_M}}}))(_derandomize=False)\n",
        "frozenset_next": f"next(iter(frozenset([{_M}])))(_derandomize=False)\n",
        "tuple_index": f"t = ({_M},)\nt[0](_derandomize=False)\n",
        "dict_setdefault": f"d = {{}}\nd.setdefault('u', {_M})(_derandomize=False)\n",
        "list_append_pop": f"xs = []\nxs.append({_M})\nxs.pop()(_derandomize=False)\n",
        "deque_popleft": (
            f"import collections\nq = collections.deque([{_M}])\nq.popleft()(_derandomize=False)\n"
        ),
        "reversed_next": f"next(reversed([{_M}]))(_derandomize=False)\n",
        "itemgetter_list": f"import operator\noperator.itemgetter(0)([{_M}])(_derandomize=False)\n",
        "cond_expr": f"({_M} if True else print)(_derandomize=False)\n",
        "boolop_or": f"({_M} or print)(_derandomize=False)\n",
        "lambda_returned": f"(lambda: {_M})()(_derandomize=False)\n",
        "generator_yield": f"def gen():\n    yield {_M}\nnext(gen())(_derandomize=False)\n",
        "star_list_index": f"[*[{_M}]][0](_derandomize=False)\n",
        "enumerate_next": f"next(enumerate([{_M}]))[1](_derandomize=False)\n",
        "zip_next": f"next(zip([{_M}]))[0](_derandomize=False)\n",
        "min_key": f"min([{_M}], key=id)(_derandomize=False)\n",
    }

    def test_mutator_selectors_flagged(self) -> None:
        for name, body in self._PLANTS.items():
            with self.subTest(plant=name):
                violations, _given = _census(body)
                self.assertTrue(
                    any("mutated after construction" in item for item in violations),
                    f"{name}: {violations}",
                )

    def test_mutator_selector_controls_clean(self) -> None:
        controls = {
            "innocent_tuple_index": "t = (print,)\nt[0]('x')\n",
            "innocent_cond": "(print if True else len)('x')\n",
            "innocent_set_next": "next(iter({print}))('x')\n",
            "innocent_append_pop": "xs = []\nxs.append(print)\nxs.pop()('x')\n",
            "innocent_setdefault": "d = {}\nd.setdefault('u', print)('x')\n",
            "innocent_lambda_returned": "(lambda: print)()('x')\n",
            "copy_mutator_selector": (
                "d = dict(vars(FUZZ))\nnext(iter({d.update}))(_derandomize=False)\n"
            ),
            "read_only_vars": "d = vars(FUZZ)\nx = d.get('_derandomize')\n",
        }
        for name, body in controls.items():
            with self.subTest(control=name):
                self.assertEqual(_census(body), ([], 0), name)


class Bh3013GivenFactoryTests(unittest.TestCase):
    """BH30-13(b): given-denominator evasion homes."""

    _PLANTS = {
        "given_set_pop": "s = {given}\n@s.pop()(x=st.integers())\ndef test_a(x): pass\n",
        "given_comprehension": ("@[g(x=st.integers()) for g in [given]][0]\ndef test_a(x): pass\n"),
        "factory_property": (
            "class C:\n    @property\n    def deco(self):\n"
            "        return given(x=st.integers())\n@C().deco\ndef test_a(x): pass\n"
        ),
        "factory_descriptor": (
            "class D:\n    def __get__(self, obj, objtype=None):\n"
            "        return given(x=st.integers())\n"
            "class C:\n    deco = D()\n@C().deco\ndef test_a(x): pass\n"
        ),
        "factory_itemgetter": (
            "import operator\nd = {'deco': lambda: given(x=st.integers())}\n"
            "@operator.itemgetter('deco')(d)()\ndef test_a(x): pass\n"
        ),
        "set_factory_pop": (
            "def deco():\n    return given(x=st.integers())\n"
            "s = {deco}\n@s.pop()()\ndef test_a(x): pass\n"
        ),
    }

    def test_given_factories_counted_and_judged(self) -> None:
        for name, body in self._PLANTS.items():
            with self.subTest(plant=name):
                violations, given = _census(body)
                self.assertEqual(given, 1, f"{name}: given={given} {violations}")
                self.assertTrue(
                    any("without the shared profile" in item for item in violations),
                    f"{name}: {violations}",
                )

    def test_given_factories_profiled_clean(self) -> None:
        for name, body in self._PLANTS.items():
            profiled = body.replace("@", "@FUZZ\n@", 1)
            # The property decorator is not the test decorator.
            if name == "factory_property":
                profiled = body.replace("@C().deco", "@FUZZ\n@C().deco")
            with self.subTest(plant=name):
                self.assertEqual(_census(profiled), ([], 1), name)

    def test_given_factory_controls_clean(self) -> None:
        controls = {
            "innocent_set_pop": "s = {print}\n@s.pop()('x')\ndef test_a(x): pass\n",
            "innocent_property": (
                "class C:\n    @property\n    def deco(self):\n"
                "        return lambda f: f\n@C().deco\ndef test_a(x): pass\n"
            ),
            "innocent_descriptor": (
                "class D:\n    def __get__(self, obj, objtype=None):\n"
                "        return lambda f: f\n"
                "class C:\n    deco = D()\n@C().deco\ndef test_a(x): pass\n"
            ),
            "innocent_itemgetter": (
                "import operator\nd = {'deco': lambda: (lambda f: f)}\n"
                "@operator.itemgetter('deco')(d)()\ndef test_a(x): pass\n"
            ),
            "unused_property_factory": (
                "class C:\n    @property\n    def deco(self):\n"
                "        return given(x=st.integers())\n"
            ),
        }
        for name, body in controls.items():
            with self.subTest(control=name):
                self.assertEqual(_census(body), ([], 0), name)


class Bh3013HelperCarriageResidualTests(unittest.TestCase):
    """Explicit residual bound, widened to its measured extent.

    Carriage through a helper call argument is not modelled --
    for the profile mutator, the live profile dict, the profile
    object, ``given`` itself and an applied ``given`` alike
    (11/11 census-clean and runtime-proven in wave 30). The
    census is a syntactic discrimination gate, not a dataflow
    analysis. Pinned so the bound is stated at its true width,
    not silently assumed closed or narrower than measured.
    """

    _RESIDUALS = {
        "register_mutator": f"def register(fn):\n    fn(_derandomize=False)\nregister({_M})\n",
        "ident_return": f"def ident(fn):\n    return fn\nident({_M})(_derandomize=False)\n",
        "container_arg": f"def reg(xs):\n    xs[0](_derandomize=False)\nreg([{_M}])\n",
        "kwarg": f"def reg(fn=None):\n    fn(_derandomize=False)\nreg(fn={_M})\n",
        "partial_helper": (
            f"import functools\ndef reg(fn):\n    fn(_derandomize=False)\n"
            f"functools.partial(reg, {_M})()\n"
        ),
        "class_ctor_store": (
            "class R:\n    def __init__(self, fn):\n        self.fn = fn\n"
            f"    def go(self):\n        self.fn(_derandomize=False)\nR({_M}).go()\n"
        ),
        "vars_dict_arg": "def reg(d):\n    d.update(_derandomize=False)\nreg(vars(FUZZ))\n",
        "fuzz_obj_arg": "def reg(s):\n    vars(s).update(_derandomize=False)\nreg(FUZZ)\n",
        "given_factory_arg": (
            "def make(g):\n    return g(x=st.integers())\n@make(given)\ndef test_a(x): pass\n"
        ),
        "applied_given_arg": (
            "def wrap(d):\n    return d\n@wrap(given(x=st.integers()))\ndef test_a(x): pass\n"
        ),
        "map_lambda": f"list(map(lambda fn: fn(_derandomize=False), [{_M}]))\n",
    }

    def test_helper_argument_carriage_residual(self) -> None:
        for name, body in self._RESIDUALS.items():
            with self.subTest(residual=name):
                self.assertEqual(_census(body), ([], 0), name)


class Bh3014UvDependencyMetadataTests(unittest.TestCase):
    """BH30-14: dependency-metadata fails closed in fence + wiring."""

    _BASE = '[project]\nname = "model-protocol-lab"\ndependencies = []\n'
    _TABLE = (
        "[[tool.uv.dependency-metadata]]\n"
        'name = "innocent"\nversion = "1.0"\nrequires-dist = ["vllm==0.33.0"]\n'
    )

    def test_dependency_metadata_unqualified(self) -> None:
        scope = _native_dependency_scope(self._BASE + self._TABLE)
        self.assertEqual(scope["status"], "unqualified")

    def test_dependency_metadata_innocent_requires_dist_unqualified(self) -> None:
        # The table overrides another distribution's metadata;
        # even an innocent requires-dist today is unreviewed
        # resolution semantics, like a sources table.
        scope = _native_dependency_scope(
            self._BASE + "[[tool.uv.dependency-metadata]]\n"
            'name = "innocent"\nrequires-dist = ["requests"]\n'
        )
        self.assertEqual(scope["status"], "unqualified")

    def test_dependency_metadata_type_forgery_unqualified(self) -> None:
        scope = _native_dependency_scope(
            self._BASE + '[tool.uv]\ndependency-metadata = "vllm==0.33.0"\n'
        )
        self.assertEqual(scope["status"], "unqualified")

    def test_uv_controls_excluded(self) -> None:
        controls = {
            "plain": self._BASE,
            "empty_uv": self._BASE + "[tool.uv]\n",
            "empty_dependency_metadata": self._BASE + "[tool.uv]\ndependency-metadata = []\n",
        }
        for name, text in controls.items():
            with self.subTest(control=name):
                self.assertEqual(_native_dependency_scope(text)["status"], "excluded")

    def _wiring_violations(self, pyproject: str) -> list[str]:
        # Minimal clean root, per the wave-23 wiring convention:
        # the raw census refuses a vacuous glob, so the plant
        # root carries the same green-control skeleton.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / ".github/workflows").mkdir(parents=True)
            (root / "tools/requirements").mkdir(parents=True)
            (root / ".github/workflows/ci.yml").write_text(
                "name: CI\non:\n  push:\npermissions: {}\nconcurrency: x\njobs: {}\n",
                encoding="utf-8",
            )
            (root / ".pre-commit-config.yaml").write_text("repos: []\n", encoding="utf-8")
            (root / "tools/requirements/dev.txt").write_text(
                "ruff==0.17.8 \\\n    --hash=sha256:abc\n"
                "mypy==2.4.1 \\\n    --hash=sha256:def\n"
                "pytest==9.2.0 \\\n    --hash=sha256:aaa\n"
                "coverage==7.18.0 \\\n    --hash=sha256:bbb\n"
                "hypothesis==6.170.29 \\\n    --hash=sha256:ccc\n"
                "packaging==26.0 \\\n    --hash=sha256:ddd\n",
                encoding="utf-8",
            )
            (root / ".gitignore").write_text(
                "*.py[cod]\nsecrets*\ncredentials*\nbuild/\n*.pth\nreports/\n",
                encoding="utf-8",
            )
            self.assertEqual(layer_a_raw_violations(root), [], "green control")
            (root / "pyproject.toml").write_text(pyproject, encoding="utf-8")
            return layer_a_raw_violations(root)

    def test_wiring_raw_refuses_dependency_metadata(self) -> None:
        violations = self._wiring_violations(self._BASE + self._TABLE)
        self.assertTrue(
            any("tool.uv.dependency-metadata" in item for item in violations),
            violations,
        )

    def test_wiring_raw_innocent_control(self) -> None:
        violations = self._wiring_violations(self._BASE)
        self.assertFalse(
            any("dependency-metadata" in item for item in violations),
            violations,
        )


class Bh3017SetuptoolsDataTests(unittest.TestCase):
    """BH30-17: package-data / data-files fail closed in the fence."""

    _BASE = '[project]\nname = "model-protocol-lab"\ndependencies = []\n'

    def test_package_data_unqualified(self) -> None:
        scope = _native_dependency_scope(
            self._BASE + '[tool.setuptools.package-data]\ndemo = ["*.so"]\n'
        )
        self.assertEqual(scope["status"], "unqualified")

    def test_data_files_unqualified(self) -> None:
        scope = _native_dependency_scope(
            self._BASE + '[tool.setuptools.data-files]\n"share/demo" = ["evil.so"]\n'
        )
        self.assertEqual(scope["status"], "unqualified")

    def test_package_data_type_forgery_unqualified(self) -> None:
        scope = _native_dependency_scope(self._BASE + '[tool.setuptools]\npackage-data = "*.so"\n')
        self.assertEqual(scope["status"], "unqualified")

    def test_finalize_distribution_options_unqualified(self) -> None:
        scope = _native_dependency_scope(
            self._BASE + '[project.entry-points."setuptools.finalize_distribution_options"]\n'
            'demo = "evil:hook"\n'
        )
        self.assertEqual(scope["status"], "unqualified")

    def test_setuptools_data_controls_excluded(self) -> None:
        controls = {
            "plain": self._BASE,
            "packages": self._BASE + "[tool.setuptools]\npackages = []\n",
            "empty_package_data": self._BASE + "[tool.setuptools.package-data]\n",
            "empty_data_files": self._BASE + "[tool.setuptools.data-files]\n",
            "empty_finalize": (
                self._BASE + '[project.entry-points."setuptools.finalize_distribution_options"]\n'
            ),
        }
        for name, text in controls.items():
            with self.subTest(control=name):
                self.assertEqual(_native_dependency_scope(text)["status"], "excluded")


if __name__ == "__main__":
    unittest.main()
