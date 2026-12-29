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


if __name__ == "__main__":
    unittest.main()
