"""Wave-26 fence/discrimination regressions (BH26-10/20/21/22).

Each plant names the defect it pins. Discrimination plants use a
tracked payload (``given=1``) or an applied-given application: a
stored ``exec`` with a clean payload is legitimate and stays clean
(control below), so identity loss is proven by the tracked form
slipping through, not by the bare spelling.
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


class Bh2610StoreThenUseTests(unittest.TestCase):
    """BH26-10: storage cannot launder a tracked identity."""

    def test_stored_exec_identity_survives_storage(self) -> None:
        plants = {
            "stored_pop": "e = [exec].pop()\ndef t(): e('given=1')\n",
            "stored_itemgetter": (
                "from operator import itemgetter\n"
                "e = itemgetter(0)([exec])\ndef t(): e('given=1')\n"
            ),
            "stored_itemgetter_bound": (
                "from operator import itemgetter\n"
                "s = itemgetter(0)\ne = s([exec])\ndef t(): e('given=1')\n"
            ),
            "stored_dict_values": (
                "d = {'e': exec}\nv = list(d.values())\ndef t(): v[0]('given=1')\n"
            ),
            "stored_dict_items": (
                "d = {'e': exec}\np = list(d.items())[0]\ndef t(): p[1]('given=1')\n"
            ),
            "class_attr_via_dict": "class C:\n    e = exec\ndef t(): C.__dict__['e']('given=1')\n",
            "class_attr_via_vars": "class C:\n    e = exec\ndef t(): vars(C)['e']('given=1')\n",
            "walrus_stored": "def t():\n    (e := [exec].pop())\n    e('given=1')\n",
            "comprehension_var": "es = [e for e in [exec]]\ndef t(): es[0]('given=1')\n",
            "aug_assign_list": "es = []\nes += [exec]\ndef t(): es[0]('given=1')\n",
            "list_append": "es = []\nes.append(exec)\ndef t(): es[0]('given=1')\n",
            "list_extend": "es = []\nes.extend([exec])\ndef t(): es[0]('given=1')\n",
            "dict_setdefault": "d = {}\nd.setdefault('e', exec)\ndef t(): d['e']('given=1')\n",
            "dict_update_stored": "d = {}\nd.update(e=exec)\ndef t(): d['e']('given=1')\n",
            "dict_update_mapping": "d = {}\nd.update({'e': exec})\ndef t(): d['e']('given=1')\n",
        }
        for name, body in plants.items():
            with self.subTest(plant=name):
                violations, _given = _census(body)
                self.assertTrue(
                    any("exec may rebind" in item for item in violations),
                    f"{name}: {violations}",
                )

    def test_stored_applied_given_is_counted_and_judged(self) -> None:
        plants = {
            "given_class_attr": (
                "class C:\n    g = given(x=1)\ndef test_a(x): pass\nC.g(test_a)\n"
            ),
            "given_class_attr_via_dict": (
                "class C:\n    g = given(x=1)\ndef test_a(x): pass\nC.__dict__['g'](test_a)\n"
            ),
            "append_given": (
                "gs = []\ngs.append(given(x=1))\ndef test_a(x): pass\ngs[0](test_a)\n"
            ),
            "aug_given": "gs = []\ngs += [given(x=1)]\ndef test_a(x): pass\ngs[0](test_a)\n",
            "setdefault_given": (
                "d = {}\nd.setdefault('g', given(x=1))\ndef test_a(x): pass\nd['g'](test_a)\n"
            ),
            "update_given": (
                "d = {}\nd.update(g=given(x=1))\ndef test_a(x): pass\nd['g'](test_a)\n"
            ),
            "for_given": "for g in [given(x=1)]: pass\ndef test_a(x): pass\ng(test_a)\n",
            "match_given": (
                "match [given(x=1)]:\n    case [g]: pass\ndef test_a(x): pass\ng(test_a)\n"
            ),
            "itemgetter_given": (
                "from operator import itemgetter\n"
                "g = itemgetter(0)([given(x=1)])\ndef test_a(x): pass\ng(test_a)\n"
            ),
            "comprehension_given": (
                "gs = [g for g in [given(x=1)]]\ndef test_a(x): pass\ngs[0](test_a)\n"
            ),
        }
        for name, body in plants.items():
            with self.subTest(plant=name):
                violations, given_count = _census(body)
                self.assertGreaterEqual(given_count, 1, f"{name}: {violations}")
                self.assertTrue(
                    any("applied given" in item for item in violations),
                    f"{name}: {violations}",
                )

    def test_application_through_combinators(self) -> None:
        plants = {
            "methodcaller_call": (
                "from operator import methodcaller\n"
                "def t(): methodcaller('__call__', 'given=1')(exec)\n"
            ),
            "operator_truth_apply": (
                "import operator\ndef t(): operator.methodcaller('__call__', 'given=1')(exec)\n"
            ),
            "methodcaller_stored": (
                "from operator import methodcaller\n"
                "m = methodcaller('__call__', 'given=1')\ndef t(): m(exec)\n"
            ),
            "reduce_apply": (
                "from functools import reduce\n"
                "def t(): reduce(lambda a, f: f(a), [exec], 'given=1')\n"
            ),
            "map_apply_stored": "def t():\n    r = list(map(lambda f: f('given=1'), [exec]))\n",
            "map_exec_direct": "def t():\n    r = list(map(exec, ['given=1']))\n",
            "partial_attrgetter": (
                "from functools import partial\nfrom operator import attrgetter\n"
                "import builtins\npartial(attrgetter, 'exec')()(builtins)('given=1')\n"
            ),
        }
        for name, body in plants.items():
            with self.subTest(plant=name):
                violations, _given = _census(body)
                self.assertTrue(
                    any("exec may rebind" in item or "extraction" in item for item in violations),
                    f"{name}: {violations}",
                )
        violations, given_count = _census(
            "from operator import methodcaller\n"
            "def test_a(x): pass\nmethodcaller('__call__', test_a)(given(x=1))\n"
        )
        self.assertGreaterEqual(given_count, 1, violations)
        self.assertTrue(any("applied given" in item for item in violations), violations)

    def test_settings_dict_alias_fixpoint(self) -> None:
        plants = {
            "settings_alias_chain": "d = vars(FUZZ)\nd2 = d\nd2['_derandomize'] = False\n",
            "settings_alias_setdefault": "d = vars(FUZZ)\nd.setdefault('_derandomize', False)\n",
            "settings_alias_chain_setdefault": (
                "d = vars(FUZZ)\nd2 = d\nd2.setdefault('_derandomize', False)\n"
            ),
            "settings_direct_setdefault": "vars(FUZZ).setdefault('_derandomize', False)\n",
            "settings_alias_pop": "d = vars(FUZZ)\nd2 = d\nd2.pop('_derandomize', None)\n",
        }
        for name, body in plants.items():
            with self.subTest(plant=name):
                violations, _given = _census(body)
                self.assertTrue(
                    any("mutated after construction" in item for item in violations),
                    f"{name}: {violations}",
                )

    def test_profile_registry_still_flagged_and_env_lead_inert(self) -> None:
        # Registry carriage was already flagged 6/6 pre-fix; pin it.
        # HYPOTHESIS_PROFILE is inert in hypothesis 6.170.14 (no
        # reader in the installed package; the CI environment is
        # the real lever and is stricter), so no census rule is
        # added for the env spelling -- this control is the
        # tripwire if that ever changes.
        violations, _given = _census(
            "from hypothesis import settings\nr = settings.register_profile\nr('x')\n"
        )
        self.assertTrue(any("register_profile" in item for item in violations), violations)
        violations, _given = _census("import os\nos.environ['HYPOTHESIS_PROFILE'] = 'x'\n")
        self.assertEqual(violations, [])

    def test_legit_stored_forms_stay_clean(self) -> None:
        controls = {
            "profiled": "@given(x=1)\n@FUZZ\ndef test_a(x): pass\n",
            "stored_exec_clean_payload": "e = [exec].pop()\ndef t(): e('x = 1')\n",
            "stored_selector_innocent": (
                "from operator import attrgetter\n"
                "s = attrgetter('real')\ndef t(obj): return s(obj)\n"
            ),
            "stored_list_of_names": "names = []\nnames.append('a')\ndef t(): return names[0]\n",
            "map_str_over_exec": "def t(): return list(map(str, [exec]))\n",
            "map_lambda_clean": "def t(): return list(map(lambda x: x + 1, [1, 2]))\n",
            "methodcaller_clean_payload": (
                "from operator import methodcaller\n"
                "def t(): methodcaller('__call__', 'x = 1')(exec)\n"
            ),
            "settings_dict_copy_mutate": "d = dict(vars(FUZZ))\nd['_derandomize'] = False\n",
            "match_innocent_position": (
                "match [1, exec]:\n    case [a, b]: pass\ndef t(): return a\n"
            ),
        }
        for name, body in controls.items():
            with self.subTest(control=name):
                violations, _given = _census(body)
                self.assertEqual(violations, [], f"{name}: {violations}")


class Bh2620CollectionsTests(unittest.TestCase):
    """BH26-20: collections census store-then-use."""

    def test_stored_glob_is_found(self) -> None:
        plants = {
            "stored_glob": (
                "from pathlib import Path\nROOT = Path('.')\n"
                "g = [ROOT.glob].pop()\ndef t():\n    return list(g('*'))\n"
            ),
            "default_glob": (
                "from pathlib import Path\nROOT = Path('.')\n"
                "def t(g=ROOT.glob):\n    return list(g('*'))\n"
            ),
            "dict_values_glob": (
                "from pathlib import Path\nROOT = Path('.')\n"
                "d = {'g': ROOT.glob}\nv = list(d.values())\n"
                "def t():\n    return list(v[0]('*'))\n"
            ),
            "append_glob": (
                "from pathlib import Path\nROOT = Path('.')\n"
                "gs = []\ngs.append(ROOT.glob)\ndef t():\n    return list(gs[0]('*'))\n"
            ),
            "setdefault_glob": (
                "from pathlib import Path\nROOT = Path('.')\n"
                "d = {}\nd.setdefault('g', ROOT.glob)\n"
                "def t():\n    return list(d['g']('*'))\n"
            ),
            "itemgetter_glob": (
                "from pathlib import Path\nfrom operator import itemgetter\n"
                "ROOT = Path('.')\ng = itemgetter(0)([ROOT.glob])\n"
                "def t():\n    return list(g('*'))\n"
            ),
            "methodcaller_call_glob": (
                "from pathlib import Path\nfrom operator import methodcaller\n"
                "ROOT = Path('.')\ndef t():\n"
                "    return list(methodcaller('__call__', '*')(ROOT.glob))\n"
            ),
            "map_glob": (
                "from pathlib import Path\nROOT = Path('.')\n"
                "def t():\n    return list(map(lambda g: g('*'), [ROOT.glob]))\n"
            ),
            "comprehension_glob": (
                "from pathlib import Path\nROOT = Path('.')\n"
                "gs = [g for g in [ROOT.glob]]\ndef t():\n    return list(gs[0]('*'))\n"
            ),
        }
        for name, source in plants.items():
            with self.subTest(plant=name):
                found = _direct_collections(source)
                self.assertTrue(
                    any(kind == "glob" for kind, _qual, _pattern in found),
                    f"{name}: {found}",
                )

    def test_legit_stored_collections_stay_clean(self) -> None:
        controls = {
            "stored_nonempty_glob": (
                "from tests._test_conventions import nonempty_glob\n"
                "g = nonempty_glob\ndef t(root):\n    return g(root, '*')\n"
            ),
            "stored_selector_innocent": (
                "from operator import attrgetter\n"
                "s = attrgetter('real')\ndef t(obj):\n    return s(obj)\n"
            ),
            "stored_paths": "paths = []\npaths.append('a')\ndef t():\n    return paths[0]\n",
        }
        for name, source in controls.items():
            with self.subTest(control=name):
                self.assertEqual(_direct_collections(source), [], name)


def _project(dep: str) -> str:
    return f'[project]\nname = "model-protocol-lab"\ndependencies = [{dep!r}]\n'


class Bh2621NativeFenceTests(unittest.TestCase):
    """BH26-21: the native fence must not read ``excluded``."""

    def test_innocent_name_direct_refs_are_unqualified(self) -> None:
        cases = {
            "direct_innocent": _project(
                "innocent @ https://example.invalid/vllm-0.33.0-py3-none-any.whl"
            ),
            "direct_selfish": _project("requests @ https://example.invalid/vllm.whl"),
            "direct_file": _project("innocent @ file:///tmp/vllm.whl"),
            "paren_innocent_direct": _project("innocent (@ https://example.invalid/x.whl)"),
            "build_requires_direct": (
                '[project]\nname = "x"\ndependencies = []\n[build-system]\n'
                'requires = ["innocent @ https://example.invalid/vllm.whl"]\n'
                'build-backend = "setuptools.build_meta"\n'
            ),
        }
        for name, text in cases.items():
            with self.subTest(case=name):
                self.assertEqual(_native_dependency_scope(text)["status"], "unqualified", name)

    def test_index_and_source_tables_are_unqualified(self) -> None:
        cases = {
            "uv_index": (
                '[project]\nname = "x"\ndependencies = ["innocent>=1"]\n'
                '[[tool.uv.index]]\nname = "evil"\n'
                'url = "https://example.invalid/simple"\ndefault = true\n'
            ),
            "poetry_source": (
                '[project]\nname = "x"\ndependencies = ["innocent>=1"]\n'
                '[[tool.poetry.source]]\nname = "evil"\n'
                'url = "https://example.invalid/simple"\npriority = "primary"\n'
            ),
            "pdm_source": (
                '[project]\nname = "x"\ndependencies = ["innocent>=1"]\n'
                '[[tool.pdm.source]]\nname = "evil"\n'
                'url = "https://example.invalid/simple"\n'
            ),
            "poetry_dep_source_key": (
                '[project]\nname = "x"\ndependencies = []\n'
                "[tool.poetry.dependencies]\n"
                'innocent = {version = ">=1", source = "evil"}\n'
            ),
        }
        for name, text in cases.items():
            with self.subTest(case=name):
                self.assertEqual(_native_dependency_scope(text)["status"], "unqualified", name)

    def test_hatch_extra_dependencies_are_scanned(self) -> None:
        text = (
            '[project]\nname = "x"\ndependencies = []\n'
            "[tool.hatch.envs.default]\n"
            'extra-dependencies = ["vllm==0.33.0"]\n'
        )
        scope = _native_dependency_scope(text)
        self.assertEqual(scope["status"], "blocked", scope)
        self.assertEqual(scope["release"], "0.33.0", scope)

    def test_fence_controls_hold(self) -> None:
        self.assertEqual(_native_dependency_scope(_project("requests>=2"))["status"], "excluded")
        blocked = _native_dependency_scope(_project("vllm==0.33.0"))
        self.assertEqual(blocked["status"], "blocked", blocked)
        self.assertEqual(blocked["release"], "0.33.0", blocked)
        self.assertEqual(_native_dependency_scope(_project("vllm>=0.33"))["status"], "unqualified")


class Bh2622SbomMarkerTests(unittest.TestCase):
    """BH26-22: per-extra marker evaluation, packaging semantics."""

    def test_extra_substring_and_empty_string(self) -> None:
        cases = [
            ('"" in extra', frozenset({"hf"}), True),
            ('"" not in extra', frozenset({"hf"}), False),
            ('extra in "hf"', frozenset({"hf"}), True),
            ('extra not in "hf"', frozenset({"hf"}), False),
            ('"h" in extra', frozenset({"hf"}), True),
            ('extra in "h"', frozenset({"hf"}), False),
            ('"HF" in extra', frozenset({"hf"}), True),
            ('extra in "HF"', frozenset({"hf"}), True),
            ('extra == ""', frozenset(), True),
            ('extra != ""', frozenset(), False),
            ('"" in extra', frozenset(), True),
            ('extra in "hf"', frozenset(), True),
        ]
        for marker, extras, expected in cases:
            with self.subTest(marker=marker, extras=extras):
                self.assertEqual(am._marker_eval(marker, extras), expected, marker)

    def test_per_extra_evaluation(self) -> None:
        cases = [
            # No single extra is both hf and cpu.
            ('extra == "hf" and extra == "cpu"', frozenset({"hf", "cpu"}), False),
            ('extra == "hf" or extra == "cpu"', frozenset({"hf", "cpu"}), True),
            # Reachable through the second extra, not only the first.
            ('extra == "hf"', frozenset({"cpu", "hf"}), True),
            # The cpu assignment satisfies the negation.
            ('extra != "hf"', frozenset({"hf", "cpu"}), True),
            ('extra != "hf"', frozenset({"hf"}), False),
            # PEP 685 normalization on both sides.
            ('extra == "h_f"', frozenset({"h-f"}), True),
            ('"h_f" in extra', frozenset({"h-f"}), True),
            ('extra <= "hf"', frozenset({"hf"}), True),
            ('extra < "hf"', frozenset({"hf"}), False),
        ]
        for marker, extras, expected in cases:
            with self.subTest(marker=marker, extras=extras):
                self.assertEqual(am._marker_eval(marker, extras), expected, marker)
        with self.assertRaises(am.ManifestFailure):
            am._marker_eval('extra ~= "hf"', frozenset({"hf"}))


if __name__ == "__main__":
    unittest.main()
