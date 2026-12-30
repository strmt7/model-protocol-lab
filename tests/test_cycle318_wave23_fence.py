"""Wave-23 fence/discrimination repairs (BH23-8/15/16/19/25/26).

Every plant names the refusal it must produce; every control is the
genuine shape that must keep passing, so removing a guard fails a
named test. Plants are source strings judged by the cycle-282
census, or container bytes judged by the artifact census/manifest.
"""

from __future__ import annotations

import ast
import binascii
import gzip
import io
import json
import shutil
import struct
import sys
import tarfile
import tempfile
import unittest
import zipfile
import zlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tests.test_cycle282_test_integrity_conventions import (  # noqa: E402
    _direct_collections,
    _hypothesis_census,
)
from tools import artifact_census as ac  # noqa: E402
from tools import artifact_manifest as am  # noqa: E402

_HEADER = (
    "from hypothesis import given, settings\n"
    "from tests._test_conventions import property_settings\n"
)


def _census(source: str) -> tuple[list[str], int]:
    return _hypothesis_census(ast.parse(source))


class DiscriminationIdentityTests(unittest.TestCase):
    """BH23-8: identity selection one step further out."""

    def test_builtins_selection_refused_control_clean(self) -> None:
        for plant in (
            "__builtins__['exec']('g=given')\n",
            "__builtins__.exec('g=given')\n",
            "getattr(__builtins__, 'exec')('g=given')\n",
            "b = globals()['__builtins__']\nb['exec']('g=given')\n",
        ):
            violations, _given = _census(_HEADER + plant)
            self.assertTrue(
                any("exec may rebind" in item for item in violations), (plant, violations)
            )
        violations, given = _census(
            _HEADER + "@given(x=1)\n@property_settings(50)\ndef t(x): pass\n"
        )
        self.assertEqual((violations, given), ([], 1))

    def test_module_alias_refused(self) -> None:
        for plant in (
            "import importlib\nb = importlib.import_module('builtins')\nb.exec('g=given')\n",
            "b = __import__('builtins')\nb.exec('g=given')\n",
            "import sys\nb = sys.modules['builtins']\nb.exec('g=given')\n",
        ):
            violations, _given = _census(plant)
            self.assertTrue(
                any("exec may rebind" in item for item in violations), (plant, violations)
            )

    def test_binding_forms_refused(self) -> None:
        for plant in (
            "def f(e=exec):\n    e('g=given')\n",
            "f = lambda e=exec: e('g=given')\n",
            "def f():\n    e: object = exec\n    e('g=given')\n",
            "def f():\n    for e in [exec]:\n        e('g=given')\n",
            "def f():\n    match exec:\n        case e:\n            e('g=given')\n",
            "def f():\n    D = {'e': exec}\n    D['e']('g=given')\n",
            "type('X', (), {'e': exec}).e('g=given')\n",
            "(e := exec)('g=given')\n",
            "class Hook:\n    def __init_subclass__(cls, e=exec):\n        e('g=given')\n",
        ):
            violations, _given = _census(_HEADER + plant)
            self.assertTrue(
                any("exec may rebind" in item for item in violations), (plant, violations)
            )

    def test_selection_and_code_object_routes_refused(self) -> None:
        for plant in (
            "import builtins\nobject.__getattribute__(builtins, 'exec')('g=given')\n",
            "import builtins\nbuiltins.__getattribute__('exec')('g=given')\n",
            "c = compile('g=given', '<s>', 'exec')\n(lambda: None).__class__(c, {})()\n",
            "def f(): pass\nf.__code__ = compile('g=given', '<s>', 'exec')\nf()\n",
        ):
            violations, _given = _census(plant)
            self.assertTrue(violations, plant)
        violations, given = _census(
            _HEADER
            + "import hypothesis\nfrom functools import partial\n"
            + "g = partial(getattr, hypothesis, 'given')()\n"
            + "@g(x=1)\ndef t(x): pass\n"
        )
        self.assertEqual(given, 1)
        self.assertTrue(any("without the shared profile" in v for v in violations))

    def test_two_step_applied_given_counts(self) -> None:
        for plant in (
            "def f(x): pass\ng = given(x=1)\ntest_a = g(f)\n",
            "from functools import partial\ndef f(x): pass\n"
            "p = partial(given, x=1)\ntest_a = p(f)\n",
        ):
            violations, given = _census(_HEADER + plant)
            self.assertEqual(given, 1, plant)
            self.assertTrue(
                any("applied given" in item for item in violations), (plant, violations)
            )
        # Control: applied given with the profile on the inner call.
        violations, given = _census(
            _HEADER + "test_a = given(x=1)(property_settings(5)(lambda self, x: None))\n"
        )
        self.assertEqual((violations, given), ([], 1))

    def test_collections_identity_forms(self) -> None:
        for plant in (
            "from pathlib import Path\nROOT = Path('.')\n"
            "def f(ga=getattr):\n    return list(ga(ROOT, 'glob')('*'))\n",
            "from pathlib import Path\nROOT = Path('.')\n"
            "list(__builtins__['getattr'](ROOT, 'glob')('*'))\n",
        ):
            found = _direct_collections(plant)
            self.assertTrue(any(kind == "glob" for kind, _q, _p in found), (plant, found))
        self.assertEqual(
            _direct_collections(
                "from tests._test_conventions import nonempty_glob\n"
                "from pathlib import Path\nlist(nonempty_glob(Path('.'), '*'))\n"
            ),
            [],
        )


class FloorRegistryTests(unittest.TestCase):
    """BH23-15: call-selected floor, settings mutation, registry."""

    def test_call_selected_property_settings_floor(self) -> None:
        violations, given = _census(
            _HEADER
            + "import tests._test_conventions as conv\n"
            + "@given(x=1)\n@getattr(conv, 'property_settings')(1)\ndef t(x): pass\n"
        )
        self.assertEqual(given, 1)
        self.assertTrue(any("below floor" in item for item in violations), violations)
        violations, _given = _census(
            _HEADER
            + "import tests._test_conventions as conv\n"
            + "@given(x=1)\n@getattr(conv, 'property_settings')(50)\ndef t(x): pass\n"
        )
        self.assertEqual(violations, [])

    def test_settings_object_mutation_refused(self) -> None:
        for plant in (
            "FUZZ = property_settings(50)\nFUZZ.__dict__['_derandomize'] = False\n"
            "@given(x=1)\n@FUZZ\ndef t(x): pass\n",
            "FUZZ = property_settings(50)\nFUZZ.__dict__['_max_examples'] = 1\n"
            "@given(x=1)\n@FUZZ\ndef t(x): pass\n",
            "property_settings.__defaults__ = (1,)\n"
            "@given(x=1)\n@property_settings(50)\ndef t(x): pass\n",
        ):
            violations, _given = _census(_HEADER + plant)
            self.assertTrue(
                any("mutated after construction" in item for item in violations),
                (plant, violations),
            )

    def test_registry_selection_refused(self) -> None:
        for plant in (
            "object.__getattribute__(settings, 'register_profile')('evil')\n",
            "def f(ga=getattr):\n    ga(settings, 'register_profile')('evil')\n",
            "b = __builtins__\n"
            "ga = b['getattr'] if isinstance(b, dict) else b.getattr\n"
            "ga(settings, 'register_profile')('evil')\n",
            "from hypothesis._settings import register_profile as rp\nrp('evil', None)\n",
        ):
            violations, _given = _census(_HEADER + plant)
            self.assertTrue(
                any("profile registry" in item for item in violations), (plant, violations)
            )


def _pax_record(key: str, value: str) -> bytes:
    body = f" {key}={value}\n".encode()
    length = len(body) + 2
    while len(str(length)) + len(body) != length:
        length = len(str(length)) + len(body)
    return str(length).encode() + body


def _tar_member(name: bytes, data: bytes, typeflag: bytes = b"0") -> bytes:
    header = bytearray(512)
    header[0 : len(name)] = name
    header[100:108] = b"0000644\0"
    header[108:116] = b"0000000\0"
    header[116:124] = b"0000000\0"
    header[124:136] = b"%011o\0" % len(data)
    header[136:148] = b"00000000000\0"
    header[148:156] = b"        "
    header[156:157] = typeflag
    header[257:265] = b"ustar\0" + b"00"
    header[148:156] = b"%06o\0 " % sum(header)
    padding = b"\0" * ((512 - len(data) % 512) % 512)
    return bytes(header) + data + padding


def _sdist_bytes(tar_bytes: bytes, *, ftext: bool = False) -> bytes:
    buffer = io.BytesIO()
    with gzip.GzipFile(
        filename="model_protocol_lab-0.2.0.tar", mode="wb", fileobj=buffer, mtime=0
    ) as archive:
        archive.write(tar_bytes)
    raw = bytearray(buffer.getvalue())
    if ftext:
        raw[3] |= 0x01
    return bytes(raw)


def _genuine_tar() -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as archive:
        data = b"# changelog\n"
        info = tarfile.TarInfo("model_protocol_lab-0.2.0/CHANGELOG.md")
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


class HostileSdistTests(unittest.TestCase):
    """BH23-16: hostile pax sparse refuses by name, never crashes."""

    def test_sparse_pax_named_refusal_everywhere(self) -> None:
        records = (
            _pax_record("GNU.sparse.major", "1")
            + _pax_record("GNU.sparse.minor", "0")
            + _pax_record("GNU.sparse.name", "evil.py")
            + _pax_record("GNU.sparse.realsize", "5")
        )
        tar_bytes = _tar_member(b"PaxHeaders/first", records, b"x") + _genuine_tar()
        with tempfile.TemporaryDirectory() as tmp:
            sdist = Path(tmp) / "model_protocol_lab-0.2.0.tar.gz"
            sdist.write_bytes(_sdist_bytes(tar_bytes))
            findings = ac._sdist_container_findings(sdist)
            self.assertTrue(any("GNU.sparse.major" in item for item in findings), findings)
            with self.assertRaises(am.ManifestFailure):
                am._member_digests(sdist)
            with self.assertRaises(am.ManifestFailure):
                am._sdist_identity(sdist)
            # check_sdist against the real tree: named findings, no raise.
            version = ac._package_version(REPO_ROOT)
            named = Path(tmp) / f"model_protocol_lab-{version}.tar.gz"
            named.write_bytes(_sdist_bytes(tar_bytes))
            findings = ac.check_sdist(named, REPO_ROOT)
            self.assertTrue(
                any("unreadable" in item or "container" in item for item in findings),
                findings,
            )
        # Control: the genuine tar is container-clean.
        with tempfile.TemporaryDirectory() as tmp:
            sdist = Path(tmp) / "model_protocol_lab-0.2.0.tar.gz"
            sdist.write_bytes(_sdist_bytes(_genuine_tar()))
            self.assertEqual(ac._sdist_container_findings(sdist), [])


class MarkerTests(unittest.TestCase):
    """BH23-19: PEP 508 marker semantics for the SBOM environment."""

    def test_prefix_and_in_semantics(self) -> None:
        cases = {
            'python_version == "3.*"': True,
            'python_version == "3.12.*"': True,
            'python_version != "3.*"': False,
            '"lin" in sys_platform': True,
            'sys_platform in "linux"': True,
            'python_version in "3.12"': True,
            '"3.1" in python_version': True,
            '"win" in sys_platform': False,
            'python_version >= "3.11"': True,
            'python_version < "3.12"': False,
        }
        for marker, expected in cases.items():
            self.assertEqual(am._marker_eval(marker, frozenset({"hf"})), expected, marker)
        with self.assertRaises(am.ManifestFailure):
            am._marker_eval('sys_platform === "linux"', frozenset())


class ContainerTests(unittest.TestCase):
    """BH23-25: payload channels outside member content."""

    def _wheel(self, tmp: str, **overrides: object) -> Path:
        name = b"model_protocol_lab/a.py"
        data = b"# a\n"
        crc = binascii.crc32(data) & 0xFFFFFFFF
        method = int(overrides.get("method", 0))  # type: ignore[arg-type]
        payload = zlib.compress(data)[2:-4] if method == 8 else data
        if overrides.get("deflate_trailing"):
            payload = payload + b"EVIL-TRAILING"
        extra_local = bytes(overrides.get("extra_local", b""))  # type: ignore[arg-type]
        extra_central = bytes(overrides.get("extra_central", b""))  # type: ignore[arg-type]
        comment = bytes(overrides.get("comment", b""))  # type: ignore[arg-type]
        version_made = int(overrides.get("version_made", 0x0314))  # type: ignore[arg-type]
        internal = int(overrides.get("internal", 0))  # type: ignore[arg-type]
        external = int(overrides.get("external", 0o100644 << 16))  # type: ignore[arg-type]
        dos_time, dos_date = overrides.get("dos", (0, 0x21))  # type: ignore[assignment]
        local = (
            struct.pack(
                "<IHHHHHIIIHH",
                0x04034B50,
                20,
                0x800,
                method,
                dos_time,
                dos_date,
                crc,
                len(payload),
                len(data),
                len(name),
                len(extra_local),
            )
            + name
            + extra_local
            + payload
        )
        central = (
            struct.pack(
                "<IHHHHHHIIIHHHHHII",
                0x02014B50,
                version_made,
                20,
                0x800,
                method,
                dos_time,
                dos_date,
                crc,
                len(payload),
                len(data),
                len(name),
                len(extra_central),
                len(comment),
                0,
                internal,
                external,
                0,
            )
            + name
            + extra_central
            + comment
        )
        eocd = struct.pack("<IHHHHIIH", 0x06054B50, 0, 0, 1, 1, len(central), len(local), 0)
        path = Path(tmp) / "model_protocol_lab-0.2.0-py3-none-any.whl"
        path.write_bytes(local + central + eocd)
        return path

    def test_wheel_payload_channels_refused_control_clean(self) -> None:
        extra = struct.pack("<HH", 0x9999, 4) + b"EVIL"
        plants = (
            {"comment": b"EVILPAYLOAD"},
            {"extra_central": extra},
            {"extra_local": extra},
            {"version_made": 0xFFFF},
            {"internal": 0xFFFF},
            {"dos": (0, 0)},
            {"dos": (0xFFFF, 0xFFFF)},
            {"external": (0o100644 << 16) | 0x07},
            {"method": 8, "deflate_trailing": True},
        )
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(ac._wheel_container_findings(self._wheel(tmp)), [])
            self.assertEqual(ac._wheel_container_findings(self._wheel(tmp, method=8)), [])
            for plant in plants:
                findings = ac._wheel_container_findings(self._wheel(tmp, **plant))
                self.assertTrue(findings, plant)

    def test_tar_payload_channels_refused_control_clean(self) -> None:
        genuine = _genuine_tar()
        with tempfile.TemporaryDirectory() as tmp:
            sdist = Path(tmp) / "model_protocol_lab-0.2.0.tar.gz"
            sdist.write_bytes(_sdist_bytes(genuine))
            self.assertEqual(ac._sdist_container_findings(sdist), [])
            # Nonzero member-data padding.
            mutated = bytearray(genuine)
            mutated[512 + 12 : 512 + 16] = b"EVIL"
            sdist.write_bytes(_sdist_bytes(bytes(mutated)))
            self.assertTrue(
                any("padding is not zero" in item for item in ac._sdist_container_findings(sdist))
            )
            # Pax global, longlink, contiguous typeflags.
            for typeflag in (b"g", b"K", b"7", b"L"):
                planted = _tar_member(b"pax_global_header", b"EVIL", typeflag) + genuine
                sdist.write_bytes(_sdist_bytes(planted))
                self.assertTrue(
                    any("typeflag" in item for item in ac._sdist_container_findings(sdist)),
                    typeflag,
                )
            # Pax per-member comment key.
            planted = (
                _tar_member(b"PaxHeaders/first", _pax_record("comment", "EVIL"), b"x") + genuine
            )
            sdist.write_bytes(_sdist_bytes(planted))
            self.assertTrue(any("comment" in item for item in ac._sdist_container_findings(sdist)))
            # Gzip FTEXT.
            sdist.write_bytes(_sdist_bytes(genuine, ftext=True))
            self.assertTrue(any("ftext" in item for item in ac._sdist_container_findings(sdist)))


class SbomShapeTests(unittest.TestCase):
    """BH23-26: duplicate/shape residuals and license roundtrip."""

    def _synth(self, tmp: str) -> Path:
        root = Path(tmp)
        for relative in (
            "pyproject.toml",
            "pylock.toml",
            "tools/requirements/dev-hf.txt",
            "tools/requirements/hash_truth.json",
        ):
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO_ROOT / relative, target)
        return root

    def test_duplicate_and_shape_refusals_control_clean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._synth(tmp)
            self.assertEqual(len(am._expected_components(root)), 67)
        with tempfile.TemporaryDirectory() as tmp:
            root = self._synth(tmp)
            text = (root / "pylock.toml").read_text(encoding="utf-8")
            first = text.split("[[packages]]")[1]
            name = first.split('name = "')[1].split('"')[0]
            (root / "pylock.toml").write_text(
                text + f'\n[[packages]]\nname = "{name}"\nversion = "999.0"\n',
                encoding="utf-8",
            )
            with self.assertRaises(am.ManifestFailure):
                am._expected_components(root)
        with tempfile.TemporaryDirectory() as tmp:
            root = self._synth(tmp)
            path = root / "tools/requirements/hash_truth.json"
            document = json.loads(path.read_text(encoding="utf-8"))
            key = next(iter(document["releases"]))
            name, _sep, version = key.partition("==")
            document["releases"][f"{name.upper()}=={version}"] = json.loads(
                json.dumps(document["releases"][key])
            )
            document["releases"][f"{name.upper()}=={version}"]["license"] = {
                "value": "GPL-3.0-only",
                "source": "pypi:license",
            }
            path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaises(am.ManifestFailure):
                am._expected_components(root)
        with tempfile.TemporaryDirectory() as tmp:
            root = self._synth(tmp)
            path = root / "tools/requirements/hash_truth.json"
            document = json.loads(path.read_text(encoding="utf-8"))
            for key, record in document["releases"].items():
                if key.startswith("transformers==") and record.get("requires_dist"):
                    record["requires_dist"][0]["extras"] = "hf"
                    break
            path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaises(am.ManifestFailure):
                am._expected_components(root)

    def test_license_roundtrip_and_version_semantics(self) -> None:
        for license_value in (
            "ZPL-2.1",
            "CC-BY-4.0",
            "EPL-2.0",
            "BSD-3-Clause-Clear",
            "LicenseRef-Proprietary",
            "MIT",
        ):
            entry = am._license_entry(license_value)
            self.assertEqual(am._license_value([entry]), license_value)
        cases = (
            ("1.0a1", (("==", "1.0.*"),), True),
            ("1.0rc1", (("==", "1.0.*"),), True),
            ("1.0.dev1", (("<", "1.0a1"),), True),
            ("1.0+local", (("==", "1.0"),), True),
            ("1.0", (("==", "1.0+local"),), False),
            ("1.0", (("==", "1.*"),), True),
            ("2.0", (("~=", "1.0"),), False),
        )
        for version, specifiers, expected in cases:
            self.assertEqual(
                am._version_satisfies(version, specifiers), expected, (version, specifiers)
            )

    def test_wheel_zipfile_control(self) -> None:
        # A zipfile-produced member carries no extra/comment payload.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model_protocol_lab-0.2.0-py3-none-any.whl"
            with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("model_protocol_lab/a.py", "# a\n")
            self.assertEqual(ac._wheel_container_findings(path), [])


class Wave24DiscriminationTests(unittest.TestCase):
    """BH24-6: second-order selection routes census-clean."""

    def test_second_order_exec_selection_refused(self) -> None:
        for plant in (
            "globals().get('__builtins__')['exec']('g=given')\n",
            "import sys\nsys.modules.get('builtins').exec('g=given')\n",
            "getattr(__builtins__, '__dict__')['exec']('g=given')\n",
            "from operator import itemgetter\nitemgetter('exec')(__builtins__)('g=given')\n",
            "[__builtins__][0].exec('g=given')\n",
            "{'b': __builtins__}['b'].exec('g=given')\n",
            "(lambda b: b.exec('g=given'))(__builtins__)\n",
            "next(iter([exec]))('g=given')\n",
            "list({'e': exec}.values())[0]('g=given')\n",
            "[e for e in [exec]][0]('g=given')\n",
            "list(reversed([exec]))[0]('g=given')\n",
            "max([exec], key=id)('g=given')\n",
            "sorted([exec], key=id)[0]('g=given')\n",
            "from functools import partial\nimport builtins\n"
            "partial(getattr, builtins)('exec')('g=given')\n",
            "from operator import attrgetter\nimport builtins\n"
            "a = attrgetter('exec')\na(builtins)('g=given')\n",
            "from operator import methodcaller\nimport builtins\n"
            "methodcaller('exec', 'g=given')(builtins)\n",
            "class C:\n    e = exec\nclass D(C): pass\nD.e('g=given')\n",
            "from dataclasses import dataclass, field\n@dataclass\n"
            "class C:\n    e: object = field(default=exec)\nC().e('g=given')\n",
            "def make(e=exec):\n    return e\nmake()('g=given')\n",
            "import importlib, builtins\nimportlib.reload(builtins).exec('g=given')\n",
        ):
            violations, _given = _census(_HEADER + plant)
            self.assertTrue(
                any("exec may rebind" in item for item in violations), (plant, violations)
            )
        # Control: ordinary container/next/.get shapes stay clean.
        violations, given = _census(
            _HEADER
            + "d = {'a': 1}\nx = d.get('a')\ny = next(iter([1, 2]))\n"
            + "@given(x=1)\n@property_settings(50)\ndef t(x): pass\n"
        )
        self.assertEqual((violations, given), ([], 1))

    def test_second_order_given_registry_mutation_refused(self) -> None:
        for plant in (
            "def f(x): pass\n[given(x=1)][0](f)\n",
            "def f(x): pass\n{'g': given(x=1)}['g'](f)\n",
            "def f(x): pass\nimport hypothesis\nvars(hypothesis).get('given')(x=1)(f)\n",
            "def f(x): pass\nimport hypothesis\nhypothesis.__dict__['given'](x=1)(f)\n",
        ):
            violations, given = _census(_HEADER + plant)
            self.assertEqual(given, 1, (plant, violations))
            self.assertTrue(any("applied given" in v for v in violations), (plant, violations))
        violations, given = _census(
            _HEADER + "@(given(x=1) if True else given(x=1))\ndef t(x): pass\n"
        )
        self.assertEqual(given, 1)
        self.assertTrue(any("without the shared profile" in v for v in violations))
        for plant in (
            "from functools import partial\n"
            "partial(getattr, settings)('register_profile')('evil', settings())\n",
            "from operator import attrgetter\n"
            "a = attrgetter('load_profile')\na(settings)('evil')\n",
            "FUZZ = property_settings(50)\ngetattr(FUZZ, '__dict__')['_derandomize'] = False\n",
            "FUZZ = property_settings(50)\n"
            "object.__getattribute__(FUZZ, '__dict__')['_max_examples'] = 1\n",
        ):
            violations, _given = _census(_HEADER + plant)
            self.assertTrue(violations, plant)

    def test_second_order_collections_refused(self) -> None:
        for plant in (
            "from pathlib import Path\nROOT = Path('.')\nglobals()['getattr'](ROOT, 'glob')('*')\n",
            "from functools import partial\nfrom pathlib import Path\n"
            "ROOT = Path('.')\npartial(getattr, ROOT)('glob')('*')\n",
            "from pathlib import Path\nROOT = Path('.')\nnext(iter([ROOT.glob]))('*')\n",
            "import importlib\nim = importlib.import_module\nim('os').listdir('.')\n",
        ):
            found = _direct_collections(plant)
            self.assertTrue(found, plant)


class Wave24A3Tests(unittest.TestCase):
    """BH24-11: A3 closure second-order selection."""

    def test_second_order_raises_flagged_control_counted(self) -> None:
        from tests.test_a3_error_taxonomy import _evasive_raises_in_source

        for plant in (
            "def f():\n    raise globals().get('ValueError')('x')\n",
            "from model_protocol_lab import core\n"
            "def f():\n    raise vars(core).get('InvalidInputError')('x')\n",
            "import builtins\ndef f():\n    raise vars(builtins).get('ValueError')('x')\n",
            "from operator import itemgetter\n"
            "def f():\n    raise itemgetter('ValueError')(__builtins__)('x')\n",
            "import builtins\nfrom functools import partial\n"
            "def f():\n    raise partial(getattr, builtins)('ValueError')('x')\n",
            "from operator import attrgetter\nfrom model_protocol_lab import core\n"
            "a = attrgetter('InvalidInputError')\ndef f():\n    raise a(core)('x')\n",
            "import builtins\nfrom operator import methodcaller\n"
            "def f():\n    methodcaller('exec', \"raise ValueError('x')\")(builtins)\n",
            "def f():\n    next(iter([exec]))(\"raise ValueError('x')\")\n",
            "def apply(fn):\n    fn(ValueError)\n"
            "def f():\n    apply(lambda e: (_ for _ in ()).throw(e('x')))\n",
        ):
            self.assertNotEqual(_evasive_raises_in_source(plant, "x.py"), [], plant)
        self.assertEqual(
            _evasive_raises_in_source("def f():\n    raise ValueError('x')\n", "x.py"), []
        )
        self.assertEqual(
            _evasive_raises_in_source(
                "def f():\n    d = {'a': 1}\n    return d.get('a')\n", "x.py"
            ),
            [],
        )


class Wave24LockCellTests(unittest.TestCase):
    """BH24-9: usage cells must not leak host marker values."""

    def test_cells_bind_every_marker_variable(self) -> None:
        from packaging.markers import Marker, default_environment

        from tests.test_wave21_wiring_pins import _lock_marker_problem, _marker_env_cells

        cells = _marker_env_cells()
        self.assertEqual(len(cells), 9)
        for cell in cells:
            self.assertEqual(
                set(cell),
                set(default_environment()) | {"extra", "python_implementation"},
                cell,
            )
            self.assertEqual(cell["implementation_version"], cell["python_version"] + ".0")
            self.assertEqual(cell["python_implementation"], "CPython")
            self.assertEqual(cell["platform_python_implementation"], "CPython")
        by_version = {
            version: [c for c in cells if c["python_version"] == version]
            for version in ("3.11", "3.12", "3.13")
        }
        marker = Marker('implementation_version >= "3.12"')
        self.assertEqual([marker.evaluate(c) for c in by_version["3.11"]], [False] * 3)
        self.assertEqual([marker.evaluate(c) for c in by_version["3.12"]], [True] * 3)
        # Unmodelled host-shaped variables refuse by name, never leak.
        self.assertIsNotNone(_lock_marker_problem('platform_release == "x"'))
        self.assertIsNotNone(_lock_marker_problem('platform_version == "x"'))
        self.assertIsNone(_lock_marker_problem('python_version >= "3.12"'))


class Wave24ContainerTests(unittest.TestCase):
    """BH24-18: pax values, deflate encoding, stored-size lie."""

    def test_pax_values_bound(self) -> None:
        for key, value in (
            ("uname", "E" * 4000),
            ("gname", "E" * 4000),
            ("hdrcharset", "E" * 4000),
            ("hdrcharset", "UTF-8"),
            ("atime", "1." + "7" * 4000),
            ("uid", "9" * 4000),
            ("linkpath", "E" * 4000),
            ("mtime", "nan"),
            ("mtime", "inf"),
            ("mtime", "1e999"),
            ("size", "9" * 4000),
        ):
            self.assertIsNotNone(ac._pax_problem(_pax_record(key, value)), (key, value[:20]))
        self.assertIsNone(ac._pax_problem(_pax_record("hdrcharset", "BINARY")))
        self.assertIsNone(ac._pax_problem(_pax_record("mtime", "1700000000.5")))
        self.assertIsNone(ac._pax_problem(_pax_record("uname", "root")))

    def test_pax_cross_member_binding(self) -> None:
        genuine = _genuine_tar()
        plants = (
            # Two consecutive pax headers for one member.
            _tar_member(b"././@PaxHeader", _pax_record("uname", "first"), b"x")
            + _tar_member(b"././@PaxHeader", _pax_record("uname", "second"), b"x")
            + genuine,
            # Pax header name payload.
            _tar_member(b"PaxHeaders/" + b"E" * 80, _pax_record("uname", "x"), b"x") + genuine,
            # Pax path genuine, ustar header name freed.
            _tar_member(
                b"././@PaxHeader",
                _pax_record("path", "model_protocol_lab-0.2.0/CHANGELOG.md"),
                b"x",
            )
            + _tar_member(b"evil.py", b"# changelog\n")
            + genuine[1024:],
        )
        with tempfile.TemporaryDirectory() as tmp:
            sdist = Path(tmp) / "model_protocol_lab-0.2.0.tar.gz"
            for plant in plants:
                sdist.write_bytes(_sdist_bytes(plant))
                self.assertTrue(ac._sdist_container_findings(sdist), plant[:60])

    def test_wheel_stored_lie_and_padded_deflate_refused(self) -> None:
        def build(method: int, payload: bytes, uncomp: int) -> bytes:
            name = b"model_protocol_lab/a.py"
            data = b"# a\n"
            crc = binascii.crc32(data) & 0xFFFFFFFF
            local = (
                struct.pack(
                    "<IHHHHHIIIHH",
                    0x04034B50,
                    20,
                    0x800,
                    method,
                    0,
                    0x21,
                    crc,
                    len(payload),
                    uncomp,
                    len(name),
                    0,
                )
                + name
                + payload
            )
            central = (
                struct.pack(
                    "<IHHHHHHIIIHHHHHII",
                    0x02014B50,
                    0x0314,
                    20,
                    0x800,
                    method,
                    0,
                    0x21,
                    crc,
                    len(payload),
                    uncomp,
                    len(name),
                    0,
                    0,
                    0,
                    0,
                    0o100644 << 16,
                    0,
                )
                + name
            )
            eocd = struct.pack("<IHHHHIIH", 0x06054B50, 0, 0, 1, 1, len(central), len(local), 0)
            return local + central + eocd

        data = b"# a\n"
        padded = (
            b"\x00\x00\x00\xff\xff" * 2000
            + b"\x01"
            + struct.pack("<HH", len(data), 0xFFFF - len(data))
            + data
        )
        with tempfile.TemporaryDirectory() as tmp:
            wheel = Path(tmp) / "model_protocol_lab-0.2.0-py3-none-any.whl"
            wheel.write_bytes(build(0, data, len(data)))
            self.assertEqual(ac._wheel_container_findings(wheel), [])
            wheel.write_bytes(build(0, data, len(data) + 100))
            self.assertTrue(ac._wheel_container_findings(wheel))
            wheel.write_bytes(build(8, padded, len(data)))
            self.assertTrue(ac._wheel_container_findings(wheel))
            # DOS Feb-31 is not a calendar date.
            raw = bytearray(build(0, data, len(data)))
            struct.pack_into("<H", raw, 12, 31 | (2 << 5))
            central_at = raw.find(b"PK\x01\x02")
            struct.pack_into("<H", raw, central_at + 14, 31 | (2 << 5))
            wheel.write_bytes(bytes(raw))
            self.assertTrue(ac._wheel_container_findings(wheel))


class Wave24SbomTests(unittest.TestCase):
    """BH24-19: marker/version semantics match packaging; no recursion."""

    def test_marker_semantics(self) -> None:
        cases = {
            '"3.*" == python_version': False,
            '"3" ~= python_version': False,
            'python_version == "3.12.x"': False,
            'python_version != "3.12.x"': True,
            'python_version == "3.x.*"': False,
            'python_version == ".*"': False,
            'python_version ~= "3.12"': True,
        }
        for marker, expected in cases.items():
            self.assertEqual(am._marker_eval(marker, frozenset()), expected, marker)
        for marker in (
            'python_version ~= "3"',
            'sys_platform ~= "lin"',
            "(" * 2000 + 'os_name == "posix"' + ")" * 2000,
        ):
            with self.assertRaises(am.ManifestFailure, msg=marker[:40]):
                am._marker_eval(marker, frozenset())

    def test_version_semantics(self) -> None:
        cases = (
            ("1!1.0", (("==", "1.0.*"),), False),
            ("1!1.0", (("==", "1!1.0.*"),), True),
            ("2.0a1", (("<", "2.0"),), False),
            ("1.0.post1", ((">", "1.0"),), False),
            ("1.0.0.0.0.0.0.0.0", (("==", "1.0"),), True),
            ("1.0.0.0.0.0.0.0.0", ((">", "1.0"),), False),
            ("1.0a1", (("==", "1.0.*"),), True),
        )
        for version, specifiers, expected in cases:
            self.assertEqual(
                am._version_satisfies(version, specifiers), expected, (version, specifiers)
            )

    def test_resolve_license_hostile_classifiers(self) -> None:
        self.assertEqual(am._resolve_license({"classifiers": 123}), (None, "unresolved"))
        self.assertEqual(
            am._resolve_license({"classifiers": "License :: OSI Approved :: MIT License"}),
            (None, "unresolved"),
        )


class Wave24MetadataTests(unittest.TestCase):
    """BH24-20: malformed [project] shapes refuse, never collapse."""

    _META = (
        "Metadata-Version: 2.4\nName: model-protocol-lab\nVersion: 0.2.0\n"
        "License-File: LICENSE\nDynamic: license-file\n"
    )

    def _source(self, tmp: str, extra: str) -> Path:
        root = Path(tmp)
        (root / "LICENSE").write_text("MIT\n", encoding="utf-8")
        (root / "pyproject.toml").write_text(
            '[build-system]\nrequires = ["setuptools==84.2.1"]\n'
            '[project]\nname = "model-protocol-lab"\nversion = "0.2.0"\n' + extra,
            encoding="utf-8",
        )
        return root

    def test_malformed_project_shapes_refused_control_clean(self) -> None:
        shapes = (
            'dependencies = "evil>=1"\n',
            "dependencies = [1]\n",
            'dependencies = ["alpha>=1", 1]\n',
            'keywords = "a,b"\n',
            "keywords = [1]\n",
            'classifiers = "Development Status :: 3 - Alpha"\n',
            'urls = ["https://example.com"]\n',
            "[project.urls]\nHomepage = 123\n",
            "description = 123\n",
            "requires-python = 311\n",
            "readme = 123\n",
            'readme = {file = "README.md", evil = "x"}\n',
            '[project.optional-dependencies]\nhf = "alpha>=1"\n',
            "[project.optional-dependencies]\nhf = [1]\n",
        )
        for shape in shapes:
            with tempfile.TemporaryDirectory() as tmp:
                root = self._source(tmp, shape)
                findings = ac._metadata_findings(
                    "wheel", "METADATA", self._META, root, ac._project_table(root)
                )
                self.assertTrue(findings, shape)
        with tempfile.TemporaryDirectory() as tmp:
            root = self._source(tmp, "")
            self.assertEqual(
                ac._metadata_findings(
                    "wheel", "METADATA", self._META, root, ac._project_table(root)
                ),
                [],
            )

    def test_malformed_scripts_refused_control_clean(self) -> None:
        for extra, text in (
            ("[project.scripts]\nfoo = 123\n", "[console_scripts]\nfoo = 123\n"),
            ("[project.scripts]\nfoo = true\n", "[console_scripts]\nfoo = True\n"),
            ('scripts = ["foo"]\n', "[console_scripts]\nfoo = mod:main\n"),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                root = self._source(tmp, extra)
                self.assertTrue(
                    ac._entry_points_findings(
                        "wheel", "entry_points.txt", text, ac._project_table(root)
                    ),
                    extra,
                )
        with tempfile.TemporaryDirectory() as tmp:
            root = self._source(tmp, '[project.scripts]\nfoo = "mod:main"\n')
            self.assertEqual(
                ac._entry_points_findings(
                    "wheel",
                    "entry_points.txt",
                    "[console_scripts]\nfoo = mod:main\n",
                    ac._project_table(root),
                ),
                [],
            )


class Wave24HashTruthTests(unittest.TestCase):
    """BH24-21: offline-bindable manifest fields are bound."""

    def _doc(self) -> dict:
        from tools.lock_hash_truth import EXPECTED_LOCK_FILES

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

    def test_manifest_only_forgeries_refused_control_loads(self) -> None:
        from tools.lock_hash_truth import load_manifest

        def load(doc: dict) -> dict:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "hash_truth.json"
                path.write_text(json.dumps(doc), encoding="utf-8")
                return load_manifest(path)

        self.assertEqual(load(self._doc())["schema"], "lock-hash-truth-3")
        mutations = (
            lambda d: d["releases"]["name==1.0"]["files"][0].update(
                filename="evil-9.9.9-py3-none-any.whl"
            ),
            lambda d: d["releases"]["name==1.0"].update(
                license={"value": "Not-A-License", "source": "pypi:license"}
            ),
            lambda d: d["releases"]["name==1.0"].update(requires_python=">= 3.11"),
            lambda d: d["releases"]["name==1.0"].update(
                requires_dist=[
                    {
                        "name": "alpha",
                        "extras": ["HF"],
                        "specifier": ">= 1",
                        "marker": 'python_version ==  "3.12"',
                        "url": "",
                    }
                ]
            ),
            lambda d: next(iter(d["lock_pins"].values()))[0].update(
                marker='python_version ==  "3.12"'
            ),
            lambda d: next(iter(d["lock_pins"].values()))[0].update(extras=["HF"]),
        )
        for mutate in mutations:
            doc = self._doc()
            mutate(doc)
            with self.assertRaises(ValueError):
                load(doc)

    def test_parse_lock_extras_lowercased(self) -> None:
        from tools.lock_hash_truth import parse_lock

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.txt"
            path.write_text(
                f"ruff[HF_Extra]==0.17.8 \\\n    --hash=sha256:{'a' * 64}\n",
                encoding="utf-8",
            )
            self.assertEqual(parse_lock(path)[0]["extras"], ["hf_extra"])


if __name__ == "__main__":
    unittest.main()
