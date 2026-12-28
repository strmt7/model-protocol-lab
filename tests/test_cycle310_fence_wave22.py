"""Wave-22 fence repairs: plant + legitimate-control regression tests.

Covers BH22-9/10/21/22/23 and B22-5/7/8 (design:
agents_out/bughunt22/design_fence.md). Every plant names the refusal
it must produce; every control is the genuine shape that must keep
passing, so removing a guard fails a named test. The genuine
fixture is cycle291's rebuilt source/dist set: declared MIT license,
a cli whose catalog output matches the receipt, a cli_parser with
the receipt's subcommand count, a selected test module carrying the
receipt's executed+skipped methods, and schema-3 hash truth.
"""

from __future__ import annotations

import base64
import binascii
import gzip
import hashlib
import io
import json
import struct
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tests import test_cycle291_wave19_fence as fx291  # noqa: E402
from tools import artifact_census as ac  # noqa: E402
from tools import artifact_manifest as am  # noqa: E402
from tools import release_policy as rp  # noqa: E402


def _failed(dist: Path, source: Path) -> list[str]:
    claims = am.verify_manifest(
        dist=dist, manifest_path=dist / "artifact-manifest.json", source=source
    )
    return [name for name, ok, _detail in claims if not ok]


def _rebind_sbom(dist: Path, mutate) -> None:  # type: ignore[no-untyped-def]
    """Mutate the SBOM and re-bind every manifest enumeration of it.

    A coherent forgery rebinds the digest, hf_components and
    licenses together; verify+source must still refuse it by
    recomputing the expected components from source (BH22-10).
    """
    sbom = json.loads((dist / "sbom.cdx.json").read_text(encoding="utf-8"))
    mutate(sbom)
    sbom_bytes = (json.dumps(sbom, indent=2, sort_keys=True) + "\n").encode()
    (dist / "sbom.cdx.json").write_bytes(sbom_bytes)
    manifest = json.loads((dist / "artifact-manifest.json").read_text(encoding="utf-8"))
    manifest["sbom"]["sha256"] = hashlib.sha256(sbom_bytes).hexdigest()
    manifest["sbom"]["hf_components"] = sorted(
        f"{component['name']}@{component['version']}"
        for component in sbom["components"]
        if any(
            prop.get("name") == "mpl:closure" and prop.get("value") == "hf"
            for prop in component["properties"]
        )
    )
    manifest["sbom"]["licenses"] = {
        component["name"]: {
            "license": am._license_value(component.get("licenses")),
            "source": next(
                prop["value"]
                for prop in component["properties"]
                if prop["name"] == "mpl:license-source"
            ),
        }
        for component in sbom["components"]
    }
    (dist / "artifact-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


class ContainerTests(unittest.TestCase):
    """BH22-9/21: second tar and hidden local file refuse by name."""

    def test_second_tar_after_eof_refused_zero_pad_clean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src, _dist, _wheel, sdist, _rp, _record, _kwargs = fx291._genuine_manifest(Path(tmp))
            self.assertEqual(ac.check_sdist(sdist, src), [])
            raw = gzip.decompress(sdist.read_bytes())
            evil = io.BytesIO()
            with tarfile.open(fileobj=evil, mode="w") as archive:
                data = b"evil\n"
                info = tarfile.TarInfo("model_protocol_lab-0.2.0/evil.py")
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
            planted = Path(tmp) / "planted" / sdist.name
            planted.parent.mkdir()
            planted.write_bytes(gzip.compress(raw + evil.getvalue(), mtime=0))
            findings = ac.check_sdist(planted, src)
            self.assertTrue(any("second tar" in finding for finding in findings), findings)
            # The benign producer shape: zero padding after EOF.
            padded = Path(tmp) / "padded" / sdist.name
            padded.parent.mkdir()
            padded.write_bytes(gzip.compress(raw + b"\0" * 10240, mtime=0))
            self.assertEqual(ac.check_sdist(padded, src), [])

    def test_hidden_local_file_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src, _dist, wheel, _sdist, _rp, _record, _kwargs = fx291._genuine_manifest(Path(tmp))
            self.assertEqual(ac.check_wheel(wheel, src), [])
            data = wheel.read_bytes()
            eocd = data[-22:]
            assert eocd[:4] == b"PK\x05\x06"
            cd_size, cd_offset = struct.unpack("<II", eocd[12:20])
            name, payload = b"model_protocol_lab/evil.py", b"evil\n"
            local = (
                struct.pack(
                    "<IHHHHHIIIHH",
                    0x04034B50,
                    20,
                    0,
                    0,
                    0,
                    0,
                    binascii.crc32(payload),
                    len(payload),
                    len(payload),
                    len(name),
                    0,
                )
                + name
                + payload
            )
            planted = (
                data[:cd_offset]
                + local
                + data[cd_offset : cd_offset + cd_size]
                + eocd[:16]
                + struct.pack("<I", cd_offset + len(local))
                + eocd[20:]
            )
            path = Path(tmp) / "planted" / wheel.name
            path.parent.mkdir()
            path.write_bytes(planted)
            findings = ac.check_wheel(path, src)
            self.assertTrue(
                any("not in the central directory" in finding for finding in findings),
                findings,
            )


class LicenseDerivationTests(unittest.TestCase):
    """BH22-22: licenses/* members derive from the source tree."""

    def test_notice_omission_refused_genuine_notice_clean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src, _dist, wheel, sdist, _rp, _record, _kwargs = fx291._genuine_manifest(Path(tmp))
            (src / "NOTICE").write_text("notice\n", encoding="utf-8")
            findings = ac.check_wheel(wheel, src)
            self.assertTrue(any("licenses/NOTICE" in finding for finding in findings), findings)
            sdist_findings = ac.check_sdist(sdist, src)
            self.assertTrue(any("NOTICE" in finding for finding in sdist_findings), sdist_findings)
            # The genuine NOTICE wheel: member shipped, header
            # declared, RECORD re-bound.
            with zipfile.ZipFile(wheel) as archive:
                contents = {name: archive.read(name) for name in archive.namelist()}
            dist_info = "model_protocol_lab-0.2.0.dist-info"
            contents[f"{dist_info}/licenses/NOTICE"] = b"notice\n"
            metadata = contents[f"{dist_info}/METADATA"].decode()
            contents[f"{dist_info}/METADATA"] = metadata.replace(
                "License-File: LICENSE\n", "License-File: LICENSE\nLicense-File: NOTICE\n"
            ).encode()
            record_member = f"{dist_info}/RECORD"
            rows = []
            for member in sorted(contents):
                if member == record_member:
                    rows.append(f"{member},,")
                else:
                    digest = base64.urlsafe_b64encode(hashlib.sha256(contents[member]).digest())
                    rows.append(
                        f"{member},sha256={digest.rstrip(b'=').decode()},{len(contents[member])}"
                    )
            contents[record_member] = ("\n".join(rows) + "\n").encode()
            genuine = Path(tmp) / "genuine" / wheel.name
            genuine.parent.mkdir()
            with zipfile.ZipFile(genuine, "w") as archive:
                for member, payload in contents.items():
                    archive.writestr(member, payload)
            self.assertEqual(ac.check_wheel(genuine, src), [])


class SbomDerivationTests(unittest.TestCase):
    """BH22-10: rebound SBOM forgeries fail verify+source."""

    def test_extra_component_and_license_swap_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src, dist, _wheel, _sdist, _rp, _record, kwargs = fx291._genuine_manifest(Path(tmp))
            am.emit_manifest(**kwargs)  # type: ignore[arg-type]
            self.assertEqual(_failed(dist, src), [])

            def extra(sbom: dict) -> None:
                sbom["components"].append(
                    {
                        "type": "library",
                        "name": "vllm-cpu",
                        "version": "0.33.0",
                        "scope": "optional",
                        "licenses": [{"license": {"id": "MIT"}}],
                        "purl": "pkg:pypi/vllm-cpu@0.33.0",
                        "properties": [
                            {"name": "mpl:closure", "value": "hf"},
                            {"name": "mpl:license-source", "value": "pypi:license"},
                        ],
                    }
                )

            _rebind_sbom(dist, extra)
            self.assertIn("source-tree", _failed(dist, src))
            am.emit_manifest(**kwargs)  # type: ignore[arg-type]

            def swap(sbom: dict) -> None:
                for component in sbom["components"]:
                    if component["name"] == "alpha":
                        component["licenses"] = [{"license": {"id": "Apache-2.0"}}]

            _rebind_sbom(dist, swap)
            self.assertIn("source-tree", _failed(dist, src))


class ReceiptBindingTests(unittest.TestCase):
    """BH22-23: receipt values bind to source derivations."""

    def test_rebound_receipt_lies_fail_bindings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src, dist, _wheel, _sdist, _rp, _record, kwargs = fx291._genuine_manifest(Path(tmp))
            am.emit_manifest(**kwargs)  # type: ignore[arg-type]
            self.assertEqual(_failed(dist, src), [])
            original = (dist / "artifact-manifest.json").read_bytes()
            lies = (
                ("origin_smoke", "version: installed 9.9.9 == wheel METADATA", "version:"),
                ("origin_smoke", "help: top level plus 99 subcommands render", "help:"),
                (
                    "origin_smoke",
                    "catalog: 99999 bytes, byte-identical to the source tree",
                    "catalog:",
                ),
                ("sdist_scope", "run: executed 99999, skipped 0", "run: executed"),
            )
            for block, lie, prefix in lies:
                manifest = json.loads(original)
                report = manifest["verification"][block]["report"]
                manifest["verification"][block]["report"] = [
                    lie if line.startswith(prefix) else line for line in report
                ]
                (dist / "artifact-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                with self.subTest(lie=lie):
                    self.assertIn("verification-bindings", _failed(dist, src))

    def test_emit_refuses_receipt_lie_and_extra_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _src, _dist, _wheel, _sdist, _rp, _record, kwargs = fx291._genuine_manifest(Path(tmp))
            smoke_path = kwargs["smoke_result_path"]
            receipt = json.loads(smoke_path.read_text(encoding="utf-8"))  # type: ignore[attr-defined]
            receipt["report"] = [
                "catalog: 99999 bytes, byte-identical to the source tree"
                if line.startswith("catalog:")
                else line
                for line in receipt["report"]
            ]
            smoke_path.write_text(json.dumps(receipt), encoding="utf-8")  # type: ignore[attr-defined]
            with self.assertRaisesRegex(am.ManifestFailure, "denominator"):
                am.emit_manifest(**kwargs)  # type: ignore[arg-type]
            receipt["report"] = fx291.SMOKE_REPORT
            receipt["extra"] = 1
            smoke_path.write_text(json.dumps(receipt), encoding="utf-8")  # type: ignore[attr-defined]
            with self.assertRaisesRegex(am.ManifestFailure, "producer shape"):
                am.emit_manifest(**kwargs)  # type: ignore[arg-type]


class NativeRedirectionTests(unittest.TestCase):
    """B22-7: source redirection never reads excluded."""

    def test_redirection_shapes_are_unqualified(self) -> None:
        base = '[project]\nname="x"\nversion="1"\ndependencies=["requests==2"]\n'
        self.assertEqual(rp._native_dependency_scope(base)["status"], "excluded")
        blocked = '[project]\nname="x"\nversion="1"\ndependencies=["vllm==0.33.0"]\n'
        self.assertEqual(rp._native_dependency_scope(blocked)["status"], "blocked")
        plants = {
            "bare url": '[project]\nname="x"\nversion="1"\n'
            'dependencies=["https://evil.example/pkg.whl"]\n',
            "git dep": '[project]\nname="x"\nversion="1"\n'
            'dependencies=["git+https://evil.example/repo"]\n',
            "uv sources": base + '[tool.uv.sources]\nrequests={git="https://evil.example/r"}\n',
            "pdm overrides": base + '[tool.pdm.resolution]\noverrides=["requests==2"]\n',
            "poetry git": '[project]\nname="x"\nversion="1"\n'
            '[tool.poetry.dependencies]\nrequests={git="https://evil.example/r"}\n',
            "evil backend": '[build-system]\nrequires=["setuptools"]\n'
            'build-backend="evil.backend"\n[project]\nname="x"\nversion="1"\n',
        }
        for label, text in plants.items():
            with self.subTest(label=label):
                self.assertEqual(rp._native_dependency_scope(text)["status"], "unqualified")


class IdentityTests(unittest.TestCase):
    """B22-8: evil-first dist-info refuses; identity is canonical."""

    def test_evil_first_and_noncanonical_dist_info_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _src, _dist, wheel, _sdist, _rp, _record, _kwargs = fx291._genuine_manifest(Path(tmp))
            self.assertEqual(am._wheel_identity(wheel), ("model-protocol-lab", "0.2.0"))
            with zipfile.ZipFile(wheel) as archive:
                members = [(name, archive.read(name)) for name in archive.namelist()]
            evil_metadata = b"Metadata-Version: 2.4\nName: evil\nVersion: 9.9\n"
            evil_first = Path(tmp) / "evil-first.whl"
            with zipfile.ZipFile(evil_first, "w") as archive:
                archive.writestr("evil-9.9.dist-info/METADATA", evil_metadata)
                for name, payload in members:
                    archive.writestr(name, payload)
            with self.assertRaises(am.ManifestFailure):
                am._wheel_identity(evil_first)
            noncanonical = Path(tmp) / "noncanonical.whl"
            with zipfile.ZipFile(noncanonical, "w") as archive:
                # The directory must be the canonical escaping of
                # the identity the METADATA declares.
                archive.writestr(
                    "evil-9.9.dist-info/METADATA",
                    b"Metadata-Version: 2.4\nName: model-protocol-lab\nVersion: 0.2.0\n",
                )
            with self.assertRaisesRegex(am.ManifestFailure, "canonical"):
                am._wheel_identity(noncanonical)


if __name__ == "__main__":
    unittest.main()
