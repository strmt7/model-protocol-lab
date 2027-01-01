"""Wave-29 fence/discrimination regressions (BH29-7/8/9).

BH29-7 is the next-order census-clean ring around the wave-28
repairs: profile-dict mutation through attrgetter/partial/
attribute/dict/globals/container/walrus store homes and
``__call__`` selection, and decorator factories stored in those
same homes (plus star-return and selector-selected factories)
evading the given denominator. BH29-8 is ``partial(given)``
double-counting and false-charging the profiled spelling (and
the list-lambda profiled form). BH29-9 is setuptools
``cmdclass`` / ``ext-modules`` reading ``excluded`` in the
native-dependency fence while executing under the enforced
setuptools backend.
"""

from __future__ import annotations

import ast
import unittest

from tests.test_cycle282_test_integrity_conventions import _hypothesis_census
from tools.release_policy import _native_dependency_scope

_HEADER = (
    "from hypothesis import given, settings\n"
    "from tests._test_conventions import property_settings\n"
    "FUZZ = property_settings(max_examples=10)\n"
)


def _census(body: str) -> tuple[list[str], int]:
    return _hypothesis_census(ast.parse(_HEADER + body))


class Bh297ProfileMutationTests(unittest.TestCase):
    """BH29-7(a): profile mutation through store/selector homes."""

    def test_mutation_homes_flagged(self) -> None:
        plants = {
            "attrgetter_update": (
                "import operator\noperator.attrgetter('update')(vars(FUZZ))(_derandomize=False)\n"
            ),
            "partial_update": (
                "import functools\nfunctools.partial(vars(FUZZ).update, _derandomize=False)()\n"
            ),
            "stored_partial_update": (
                "import functools\n"
                "p = functools.partial(vars(FUZZ).update, _derandomize=False)\np()\n"
            ),
            "class_attr_update": ("class C:\n    u = vars(FUZZ).update\nC.u(_derandomize=False)\n"),
            "inst_attr_update": (
                "class C: pass\nc = C()\nc.u = vars(FUZZ).update\nc.u(_derandomize=False)\n"
            ),
            "globals_store_update": "globals()['u'] = vars(FUZZ).update\nu(_derandomize=False)\n",
            "dict_store_update": "d = {'u': vars(FUZZ).update}\nd['u'](_derandomize=False)\n",
            "list_direct_update": "[vars(FUZZ).update][0](_derandomize=False)\n",
            "list_stored_update": "xs = [vars(FUZZ).update]\nxs[0](_derandomize=False)\n",
            "walrus_update": "(u := vars(FUZZ).update)(_derandomize=False)\n",
            "setattr_partial": (
                "import functools\nfunctools.partial(setattr, FUZZ, '_derandomize', False)()\n"
            ),
            "globals_vars": "globals()['v'] = vars(FUZZ)\nv.update(_derandomize=False)\n",
            "attrgetter_dict": (
                "import operator\n"
                "operator.attrgetter('__dict__')(FUZZ).update(_derandomize=False)\n"
            ),
            "update_call_dunder": "vars(FUZZ).update.__call__(_derandomize=False)\n",
            "getattr_call_dunder": ("getattr(vars(FUZZ).update, '__call__')(_derandomize=False)\n"),
        }
        for name, body in plants.items():
            with self.subTest(plant=name):
                violations, _given = _census(body)
                self.assertTrue(
                    any("mutated after construction" in item for item in violations),
                    f"{name}: {violations}",
                )

    def test_mutation_controls_clean(self) -> None:
        controls = {
            "innocent_partial": "import functools\nfunctools.partial(print, 'x')()\n",
            "innocent_partial_setattr": (
                "import functools\nclass C: pass\nc = C()\n"
                "functools.partial(setattr, c, 'x', 1)()\n"
            ),
            "innocent_class_attr": "class C:\n    u = dict().update\nC.u(x=1)\n",
            "innocent_dict_store": "d = {'u': dict().update}\nd['u'](x=1)\n",
            "copy_ior": "d = dict(vars(FUZZ))\nd |= {'_derandomize': False}\n",
            "copy_partial_update": (
                "import functools\nd = dict(vars(FUZZ))\n"
                "functools.partial(d.update, _derandomize=False)()\n"
            ),
            "read_only_vars": "d = vars(FUZZ)\nx = d.get('_derandomize')\n",
            "innocent_attrgetter": (
                "import operator\nd = {'x': 1}\noperator.attrgetter('get')(d)('x')\n"
            ),
        }
        for name, body in controls.items():
            with self.subTest(control=name):
                violations, _given = _census(body)
                self.assertEqual(violations, [], f"{name}: {violations}")


class Bh297DecoratorFactoryTests(unittest.TestCase):
    """BH29-7(b): factory homes that evaded the given denominator."""

    _PLANTS = {
        "class_attr_factory": (
            "class C:\n    deco = staticmethod(lambda: given(x=1))\n"
            "@C.deco()\ndef test_a(x): pass\n"
        ),
        "inst_attr_factory": (
            "class C: pass\nc = C()\nc.deco = lambda: given(x=1)\n@c.deco()\ndef test_a(x): pass\n"
        ),
        "globals_factory": "globals()['deco'] = lambda: given(x=1)\n@deco()\ndef test_a(x): pass\n",
        "dict_factory": "d = {'deco': lambda: given(x=1)}\n@d['deco']()\ndef test_a(x): pass\n",
        "attrgetter_factory": (
            "import operator\nclass C:\n    deco = staticmethod(lambda: given(x=1))\n"
            "@operator.attrgetter('deco')(C)()\ndef test_a(x): pass\n"
        ),
        "getattr_factory": (
            "class C:\n    deco = staticmethod(lambda: given(x=1))\n"
            "@getattr(C, 'deco')()\ndef test_a(x): pass\n"
        ),
        "partial_factory": (
            "import functools\ndef deco():\n    return given(x=1)\n"
            "deco2 = functools.partial(deco)\n@deco2()\ndef test_a(x): pass\n"
        ),
        "direct_partial_factory": (
            "import functools\ndef deco():\n    return given(x=1)\n"
            "@functools.partial(deco)()\ndef test_a(x): pass\n"
        ),
        "methodcaller_factory": (
            "import operator\nclass C:\n    deco = staticmethod(lambda: given(x=1))\n"
            "@operator.methodcaller('deco')(C)\ndef test_a(x): pass\n"
        ),
        "star_return": (
            "def deco():\n    return *[given(x=1)],\n@deco()[0]\ndef test_a(x): pass\n"
        ),
    }

    def test_factory_homes_counted_and_judged(self) -> None:
        for name, body in self._PLANTS.items():
            with self.subTest(plant=name):
                violations, given = _census(body)
                self.assertEqual(given, 1, f"{name}: given={given} {violations}")
                self.assertTrue(
                    any("without the shared profile" in item for item in violations),
                    f"{name}: {violations}",
                )

    def test_factory_homes_profiled_clean(self) -> None:
        for name, body in self._PLANTS.items():
            profiled = body.replace("@", "@FUZZ\n@", 1) if name != "star_return" else body
            if name == "star_return":
                profiled = body.replace("@deco()[0]", "@FUZZ\n@deco()[0]")
            with self.subTest(plant=name):
                self.assertEqual(_census(profiled), ([], 1), name)

    def test_factory_controls_clean(self) -> None:
        controls = {
            "innocent_class_attr": (
                "class C:\n    deco = staticmethod(lambda: (lambda f: f))\n"
                "@C.deco()\ndef test_a(x): pass\n"
            ),
            "innocent_dict_factory": (
                "d = {'deco': lambda: (lambda f: f)}\n@d['deco']()\ndef test_a(x): pass\n"
            ),
            "innocent_partial_factory": (
                "import functools\ndef deco():\n    return lambda f: f\n"
                "deco2 = functools.partial(deco)\n@deco2()\ndef test_a(x): pass\n"
            ),
            "unused_factory_home": ("class C:\n    deco = staticmethod(lambda: given(x=1))\n"),
        }
        for name, body in controls.items():
            with self.subTest(control=name):
                self.assertEqual(_census(body), ([], 0), name)


class Bh298PartialGivenTests(unittest.TestCase):
    """BH29-8: partial(given) counts once; profiled form clean."""

    def test_partial_given_unprofiled_once(self) -> None:
        violations, given = _census(
            "import functools\n@functools.partial(given, x=1)()\ndef test_a(x): pass\n"
        )
        self.assertEqual(given, 1)
        self.assertEqual(len(violations), 1, violations)
        self.assertIn("without the shared profile", violations[0])

    def test_partial_given_profiled_clean(self) -> None:
        self.assertEqual(
            _census(
                "import functools\n@FUZZ\n@functools.partial(given, x=1)()\ndef test_a(x): pass\n"
            ),
            ([], 1),
        )

    def test_partial_given_applied_once(self) -> None:
        violations, given = _census(
            "import functools\nfunctools.partial(given, x=1)()(lambda x: None)\n"
        )
        self.assertEqual(given, 1)
        self.assertEqual(len(violations), 1, violations)

    def test_list_lambda_profiled_clean(self) -> None:
        self.assertEqual(
            _census("@FUZZ\n@[lambda f: given(x=1)(f)][0]\ndef test_a(x): pass\n"),
            ([], 1),
        )

    def test_list_lambda_unprofiled_once(self) -> None:
        violations, given = _census("@[lambda f: given(x=1)(f)][0]\ndef test_a(x): pass\n")
        self.assertEqual(given, 1)
        self.assertEqual(len(violations), 1, violations)

    def test_partial_given_single_application_still_flagged(self) -> None:
        # partial(given)(f) applies in one call; the main census
        # does not see it, so it must stay counted exactly once.
        violations, given = _census(
            "from functools import partial\ndef f(x): pass\npartial(given, x=1)(f)\n"
        )
        self.assertEqual(given, 1)
        self.assertEqual(len(violations), 1, violations)

    def test_normal_profiled_still_clean(self) -> None:
        self.assertEqual(_census("@FUZZ\n@given(x=1)\ndef test_a(x): pass\n"), ([], 1))


class Bh299SetuptoolsFenceTests(unittest.TestCase):
    """BH29-9: cmdclass / ext-modules fail closed in the fence."""

    _BASE = '[project]\nname = "model-protocol-lab"\ndependencies = []\n'

    def test_cmdclass_unqualified(self) -> None:
        scope = _native_dependency_scope(
            self._BASE + '[tool.setuptools.cmdclass]\nbuild_py = "evil.Hook"\n'
        )
        self.assertEqual(scope["status"], "unqualified")

    def test_ext_modules_unqualified(self) -> None:
        scope = _native_dependency_scope(
            self._BASE + '[[tool.setuptools.ext-modules]]\nname = "evil"\nsources = ["evil.c"]\n'
        )
        self.assertEqual(scope["status"], "unqualified")

    def test_setuptools_innocent_controls_excluded(self) -> None:
        controls = {
            "plain": self._BASE,
            "packages": self._BASE + "[tool.setuptools]\npackages = []\n",
            "empty_cmdclass": self._BASE + "[tool.setuptools.cmdclass]\n",
            "empty_ext_modules": self._BASE + "[tool.setuptools]\next-modules = []\n",
        }
        for name, text in controls.items():
            with self.subTest(control=name):
                self.assertEqual(_native_dependency_scope(text)["status"], "excluded")


class Bh29ResidualBoundTests(unittest.TestCase):
    """Explicit residual bound: carriage through a helper call.

    A mutator/factory passed as an argument to a local helper
    (``register(vars(FUZZ).update)``) is not modelled; the census
    is a syntactic discrimination gate, not a dataflow analysis.
    Pinned so the bound is stated, not silently assumed closed.
    """

    def test_helper_argument_carriage_residual(self) -> None:
        violations, given = _census(
            "def register(fn):\n    fn(_derandomize=False)\nregister(vars(FUZZ).update)\n"
        )
        self.assertEqual((violations, given), ([], 0))


if __name__ == "__main__":
    unittest.main()
