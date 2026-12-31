"""W5-5: the artifact manifest + SBOM bind the readiness receipt to the artifacts.

The release artifacts are identified by their SHA-256 digests (PEP 740
and build-provenance attestations bind those digests). The manifest
(dist/artifact-manifest.json, emitted by the build job and attested
with the artifacts) binds the *evidence* to the same digests: the
double-build record, the archive census, the origin smoke and the
sdist-scope results, each naming the artifact hash it ran against, so
an independent verifier given only the artifacts + manifest + SBOM can
reproduce every claim or name the one that fails.

These tests pin that contract with synthetic artifacts and a
recorded hash-truth manifest (no network): the genuine set verifies;
a wrong-version manifest, an altered artifact, a swapped manifest, a
tampered SBOM and a member-level tamper with a re-written file hash
are each rejected by the named claim. The SBOM pins (BH22-10/23):
the dev closure is exactly pylock.toml's package set; the hf closure
and every license derive from the declared hf deps, the hash-pinned
dev-hf lock, and the schema-3 hash-truth records (the PyPI license
cascade is recorded by lock_hash_truth, not replayed at emit); a
license the primary source does not state unambiguously is
NOASSERTION in the SBOM and named in the manifest — never silently
dropped and never guessed. The smoke/scope receipts bind values
derived from the source tree (version, subcommand count, catalog
bytes, executed-test cap), so the fixture source carries a genuine
cli/cli_parser pair and a selected test module with enough methods.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import sys
import tarfile
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tools import artifact_manifest as manifest  # noqa: E402
from tools import lock_hash_truth  # noqa: E402

_VERSION = "0.2.0"
_DIST_INFO = f"model_protocol_lab-{_VERSION}.dist-info"
_DIST_FILES = (
    "METADATA",
    "WHEEL",
    "RECORD",
    "entry_points.txt",
    "top_level.txt",
    "licenses/LICENSE",
)
_ROOT_FILES = (
    "CHANGELOG.md",
    "CODE_OF_CONDUCT.md",
    "CONTRIBUTING.md",
    "LICENSE",
    "MANIFEST.in",
    "PKG-INFO",
    "README.md",
    "pyproject.toml",
    "setup.cfg",
)
_EGG_INFO_FILES = (
    "PKG-INFO",
    "SOURCES.txt",
    "dependency_links.txt",
    "entry_points.txt",
    "requires.txt",
    "top_level.txt",
)
# Genuine generated-member content (BH20-4): the fake pyproject
# declares only the hf extra, so METADATA/PKG-INFO carry exactly
# that extra and its two requirements, entry_points is empty, and
# RECORD/SOURCES are computed from the members actually written.
_METADATA = (
    f"Metadata-Version: 2.4\nName: model-protocol-lab\nVersion: {_VERSION}\n"
    "License-Expression: MIT\n"
    "License-File: LICENSE\n"
    "Dynamic: license-file\n"
    "Provides-Extra: hf\n"
    'Requires-Dist: alpha>=1; extra == "hf"\n'
    'Requires-Dist: beta>=2; extra == "hf"\n'
)
_WHEEL_FILE = (
    "Wheel-Version: 1.0\nGenerator: setuptools (84.2.1)\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
)
_SETUP_CFG = "[egg_info]\ntag_build = \ntag_date = 0\n\n"
_REQUIRES_TXT = "\n[hf]\nalpha>=1\nbeta>=2\n"
_COMMIT = "a" * 40
_EPOCH = 1794481907

# Canned PyPI metadata for the lock_hash_truth recording cascade,
# shaped like the responses measured on
# 2026-11-17 for the real packages (see the W5 work log): torch's
# composite license_expression, transformers' free-text license field,
# safetensors'/tokenizers' classifier-only Apache, jinja2's ambiguous
# "BSD License" classifier.
_PYPI: dict[str, dict] = {
    "alpha": {
        "info": {
            "name": "alpha",
            "version": "1.0",
            "license_expression": "Apache-2.0 AND MIT",
            "license": None,
            "classifiers": [],
            "requires_dist": ["delta>=1", "gamma>=1; extra == 'docs'"],
        }
    },
    "beta": {
        "info": {
            "name": "beta",
            "version": "2.0",
            "license_expression": None,
            "license": "Apache 2.0 License",
            "classifiers": [],
            "requires_dist": ["zeta>=1", "eta>=1"],
        }
    },
    "delta": {
        "info": {
            "name": "delta",
            "version": "3.0",
            "license_expression": None,
            "license": None,
            "classifiers": ["License :: OSI Approved :: Apache Software License"],
            "requires_dist": ["epsilon>=1"],
        }
    },
    "epsilon": {
        "info": {
            "name": "epsilon",
            "version": "4.0",
            "license_expression": None,
            "license": None,
            "classifiers": ["License :: OSI Approved :: BSD License"],
            "requires_dist": [],
        }
    },
    "gamma": {
        "info": {
            "name": "gamma",
            "version": "5.0",
            "license_expression": "MIT",
            "license": None,
            "classifiers": [],
            "requires_dist": [],
        }
    },
    "zeta": {
        "info": {
            "name": "zeta",
            "version": "6.0",
            "license_expression": "BSD-3-Clause AND 0BSD AND MIT",
            "license": None,
            "classifiers": [],
            "requires_dist": [],
        }
    },
    "eta": {
        "info": {
            "name": "eta",
            "version": "7.0",
            "license_expression": None,
            "license": "ISC License",
            "classifiers": [],
            "requires_dist": [],
        }
    },
    "devfake1": {
        "info": {
            "name": "devfake1",
            "version": "0.1",
            "license_expression": "MIT",
            "license": None,
            "classifiers": [],
            "requires_dist": [],
        }
    },
    "devfake2": {
        "info": {
            "name": "devfake2",
            "version": "0.2",
            "license_expression": None,
            "license": "MIT",
            "classifiers": [],
            "requires_dist": [],
        }
    },
}


# The schema-3 hash-truth records the SBOM derives from (BH22-10):
# requires_dist edges and the license the cascade resolved, recorded
# per release. gamma is deliberately absent: it is extra-gated in
# alpha's requires_dist and never enters the closure.
_TRUTH: dict[str, tuple[str, str | None, str, list[dict]]] = {
    "alpha": (
        "1.0",
        "Apache-2.0 AND MIT",
        "pypi:license_expression",
        [
            {"name": "delta", "extras": [], "specifier": ">=1", "marker": "", "url": ""},
            {
                "name": "gamma",
                "extras": [],
                "specifier": ">=1",
                "marker": 'extra == "docs"',
                "url": "",
            },
        ],
    ),
    "beta": (
        "2.0",
        "Apache-2.0",
        "pypi:license",
        [
            {"name": "zeta", "extras": [], "specifier": ">=1", "marker": "", "url": ""},
            {"name": "eta", "extras": [], "specifier": ">=1", "marker": "", "url": ""},
        ],
    ),
    "delta": (
        "3.0",
        "Apache-2.0",
        "pypi:classifier",
        [{"name": "epsilon", "extras": [], "specifier": ">=1", "marker": "", "url": ""}],
    ),
    "epsilon": ("4.0", None, "unresolved", []),
    "zeta": ("6.0", "BSD-3-Clause AND 0BSD AND MIT", "pypi:license_expression", []),
    "eta": ("7.0", "ISC", "pypi:license", []),
    "devfake1": ("0.1", "MIT", "pypi:license_expression", []),
    "devfake2": ("0.2", "MIT", "pypi:license", []),
}
_HF_PINS = ("alpha", "beta", "delta", "epsilon", "zeta", "eta")


def _hash_truth() -> dict:
    """Schema-3 hash truth for the fixture's dev+hf releases."""
    releases = {}
    for name, (version, license_value, license_source, edges) in _TRUTH.items():
        releases[f"{name}=={version}"] = {
            "files": [{"filename": f"{name}-{version}-py3-none-any.whl", "sha256": "a" * 64}],
            "yanked_files": [],
            "requires_python": ">=3.11",
            "requires_dist": edges,
            "license": {"value": license_value, "source": license_source},
        }

    def pins(names: tuple[str, ...]) -> list[dict]:
        return [
            {"name": name, "version": _TRUTH[name][0], "extras": [], "marker": ""} for name in names
        ]

    return {
        "schema": "lock-hash-truth-3",
        "source": "https://pypi.org/pypi/<name>/<version>/json",
        "releases": releases,
        "lock_pins": {
            "pip.txt": [{"name": "pip", "version": "26.3", "extras": [], "marker": ""}],
            "pip-setuptools.txt": [
                {"name": "setuptools", "version": "84.2.1", "extras": [], "marker": ""}
            ],
            "build.txt": [{"name": "build", "version": "1.3.0", "extras": [], "marker": ""}],
            "dev-hf.txt": pins(_HF_PINS),
        },
    }


def _fake_source(root: Path) -> Path:
    """Minimal source tree the census accepts, plus manifest inputs."""
    package = root / "model_protocol_lab"
    package.mkdir(parents=True)
    for name in ("__init__.py", "a.py", "b.py"):
        (package / name).write_text(f"# {name}\n", encoding="utf-8")
    # Genuine smoke derivations (BH22-23): catalog stdout is the
    # 8 bytes "catalog\n" and cli_parser registers the receipt's
    # 13 literal top-level subcommands.
    (package / "cli.py").write_text(
        '"""Fixture CLI."""\n\n\n'
        "def main(argv=None):\n"
        '    """Print the catalog."""\n'
        '    if argv == ["catalog"]:\n'
        '        print("catalog")\n'
        "    return 0\n",
        encoding="utf-8",
    )
    (package / "cli_parser.py").write_text(
        '"""Fixture parser."""\n\n\n'
        "def build(sub):\n"
        '    """Register subcommands."""\n'
        + "".join(f'    sub.add_parser("cmd{index:02d}")\n' for index in range(1, 14)),
        encoding="utf-8",
    )
    (package / "py.typed").write_text("", encoding="utf-8")
    (package / "pack.py").write_text(
        "MAX_BUNDLE_ZIP_BYTES = 288 * 1024 * 1024\n"
        "MAX_BUNDLE_ENTRIES = 1024\n"
        "MAX_BUNDLE_FILE_BYTES = 64 * 1024 * 1024\n"
        "MAX_BUNDLE_TOTAL_BYTES = 256 * 1024 * 1024\n",
        encoding="utf-8",
    )
    (root / "pyproject.toml").write_text(
        "[build-system]\n"
        'requires = ["setuptools==84.2.1"]\n'
        'build-backend = "setuptools.build_meta"\n'
        "[project]\n"
        'name = "model-protocol-lab"\n'
        f'version = "{_VERSION}"\n'
        'license = "MIT"\n'
        "[project.optional-dependencies]\n"
        'hf = ["alpha>=1", "beta>=2"]\n',
        encoding="utf-8",
    )
    (root / "pylock.toml").write_text(
        'lock-version = "1.0"\n'
        "[[packages]]\n"
        'name = "devfake1"\n'
        'version = "0.1"\n'
        "[[packages]]\n"
        'name = "devfake2"\n'
        'version = "0.2"\n',
        encoding="utf-8",
    )
    requirements = root / "tools" / "requirements"
    requirements.mkdir(parents=True)
    (requirements / "pip.txt").write_text("pip==26.3 \\\n    --hash=sha256:aa\n", encoding="utf-8")
    (requirements / "pip-setuptools.txt").write_text(
        "setuptools==84.2.1 \\\n    --hash=sha256:bb\n", encoding="utf-8"
    )
    (requirements / "build.txt").write_text(
        "build==1.3.0 \\\n    --hash=sha256:cc\n", encoding="utf-8"
    )
    # The hf closure's versions are lock-derived (BH22-10): pin
    # every closure member in dev-hf.txt and record its truth.
    (requirements / "dev-hf.txt").write_text(
        "".join(
            f"{name}=={_TRUTH[name][0]} \\\n    --hash=sha256:{'a' * 64}\n" for name in _HF_PINS
        ),
        encoding="utf-8",
    )
    (requirements / "hash_truth.json").write_text(
        json.dumps(_hash_truth(), indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    (root / "tools" / "release_build.py").write_text("# builder\n", encoding="utf-8")
    for name in _ROOT_FILES:
        if name in ("PKG-INFO", "setup.cfg", "pyproject.toml"):
            continue  # generated at build time / written above
        (root / name).write_text(f"# {name}\n", encoding="utf-8")
    tests = root / "tests"
    (tests / "data").mkdir(parents=True)
    # The selected module carries executed+skipped (5+1) methods:
    # the scope receipt cannot claim more than the census (BH22-23).
    (tests / "test_a.py").write_text(
        "".join(f"def test_{index}():\n    assert True\n\n\n" for index in range(6)),
        encoding="utf-8",
    )
    (tests / "test_b.py").write_text("# test b\n", encoding="utf-8")
    (tests / "_mutation_gate.py").write_text("# helper\n", encoding="utf-8")
    (tests / "_test_conventions.py").write_text("# helper\n", encoding="utf-8")
    (tests / "data" / "UnicodeData.txt").write_text("data\n", encoding="utf-8")
    # Genuine declarations (BH19-6): the scope denominator is
    # source-bound, so the fixture declares 1 selected of 2 dev
    # modules with test_b.py checkout-only -- and the scope receipt
    # below must say exactly that.
    (tests / "CHECKOUT_ONLY").write_text(
        "test_b.py | reads checkout-only state\n", encoding="utf-8"
    )
    (tests / "test_layers.json").write_text(
        json.dumps({"layers": {"base": ["test_a.py", "test_b.py"], "posix": [], "hf": []}}) + "\n",
        encoding="utf-8",
    )
    return root


def _wheel_members() -> list[str]:
    """Return the wheel members."""
    members = [
        f"model_protocol_lab/{name}"
        for name in (
            "__init__.py",
            "a.py",
            "b.py",
            "cli.py",
            "cli_parser.py",
            "pack.py",
            "py.typed",
        )
    ]
    members += [f"{_DIST_INFO}/{name}" for name in _DIST_FILES]
    return members


def _source_bytes(source: Path, member: str) -> str:
    """Genuine member content: the source file's own bytes (BH19-26)."""
    if member.endswith("/licenses/LICENSE"):
        return (source / "LICENSE").read_text(encoding="utf-8")
    candidate = source / member
    if candidate.is_file():
        return candidate.read_text(encoding="utf-8")
    return f"generated {member}\n"


def _generated_bytes(member: str) -> str | None:
    """Genuine generated content for one dist-info/egg-info member."""
    if member.endswith(("/METADATA", "/PKG-INFO")) or member == "PKG-INFO":
        return _METADATA
    if member.endswith("/WHEEL"):
        return _WHEEL_FILE
    if member.endswith("/entry_points.txt"):
        return ""
    if member.endswith("/top_level.txt"):
        return "model_protocol_lab\n"
    if member.endswith("/dependency_links.txt"):
        return "\n"
    if member.endswith("/requires.txt"):
        return _REQUIRES_TXT
    if member == "setup.cfg":
        return _SETUP_CFG
    return None


def _record_text(contents: dict[str, bytes], record_member: str) -> str:
    """RECORD rows binding every member's hash and size."""
    rows = []
    for member in sorted(contents):
        if member == record_member:
            rows.append(f"{member},,")
            continue
        digest = base64.urlsafe_b64encode(hashlib.sha256(contents[member]).digest())
        rows.append(f"{member},sha256={digest.rstrip(b'=').decode()},{len(contents[member])}")
    return "\n".join(rows) + "\n"


def _write_wheel(
    path: Path,
    content_overrides: dict[str, str] | None = None,
    source: Path | None = None,
) -> None:
    """Write the wheel, package members byte-equal to the source tree."""
    overrides = content_overrides or {}
    contents: dict[str, bytes] = {}
    for member in _wheel_members():
        if member in overrides:
            contents[member] = overrides[member].encode()
        elif (generated := _generated_bytes(member)) is not None:
            contents[member] = generated.encode()
        elif source is not None:
            contents[member] = _source_bytes(source, member).encode()
        else:
            contents[member] = f"content of {member}\n".encode()
    record_member = f"{_DIST_INFO}/RECORD"
    if record_member not in overrides:
        contents[record_member] = _record_text(contents, record_member).encode()
    with zipfile.ZipFile(path, "w") as archive:
        for member in _wheel_members():
            archive.writestr(member, contents[member])


def _write_sdist(path: Path, source: Path | None = None) -> None:
    """Write the sdist, members byte-equal to the source tree."""
    top = f"model_protocol_lab-{_VERSION}"
    members = [f"{top}/{name}" for name in _ROOT_FILES]
    members += [
        f"{top}/model_protocol_lab/{name}"
        for name in (
            "__init__.py",
            "a.py",
            "b.py",
            "cli.py",
            "cli_parser.py",
            "pack.py",
            "py.typed",
        )
    ]
    members += [f"{top}/model_protocol_lab.egg-info/{name}" for name in _EGG_INFO_FILES]
    members += [
        f"{top}/tests/test_a.py",
        f"{top}/tests/test_b.py",
        f"{top}/tests/_mutation_gate.py",
        f"{top}/tests/_test_conventions.py",
        f"{top}/tests/data/UnicodeData.txt",
        f"{top}/tests/CHECKOUT_ONLY",
        f"{top}/tests/test_layers.json",
    ]
    contents: dict[str, bytes] = {}
    for member in members:
        relative = member.split("/", 1)[1]
        generated = _generated_bytes(relative)
        if generated is not None:
            contents[member] = generated.encode()
        elif source is not None:
            contents[member] = _source_bytes(source, relative).encode()
        else:
            contents[member] = f"content of {member}\n".encode()
    sources_member = f"{top}/model_protocol_lab.egg-info/SOURCES.txt"
    contents[sources_member] = (
        "\n".join(
            sorted(
                member.split("/", 1)[1]
                for member in members
                if member.split("/", 1)[1] not in ("PKG-INFO", "setup.cfg")
            )
        )
        + "\n"
    ).encode()
    with tarfile.open(path, "w:gz") as archive:
        for member in members:
            data = contents[member]
            info = tarfile.TarInfo(member)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))


def _sha256(path: Path) -> str:
    """Return the sha256."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _result_json(path: Path, tool: str, artifact: Path) -> Path:
    """Write a result json."""
    data = {
        "tool": tool,
        "artifact": {"name": artifact.name, "sha256": _sha256(artifact)},
        "report": [
            "origin: package, cli and mcp_server resolve in the isolated venv",
            "version: installed 0.2.0 == wheel METADATA",
            "help: top level plus 13 subcommands render",
            "catalog: 8 bytes, byte-identical to the source tree",
            "fixtures build + inspect: round-trip on external inputs",
            "diff-reports: the sample report compares identical to its copy",
            "pack + verify --bundle: the sealed sample report verifies",
            "mcp: model-protocol-lab-mcp --self-test passes",
        ],
        "result": "passed",
    }
    if tool == "sdist_scope":
        data.update(
            phase="run",
            report=[
                "scope: 1 of 2 dev-layer modules (1 checkout-only, 0 hf-layer excluded by layer)",
                "origin: model_protocol_lab/__init__.py in the isolated venv site-packages",
                "collection: zero errors",
                "run: executed 5, skipped 1",
                "run: green",
            ],
        )
    path.write_text(
        json.dumps(data),
        encoding="utf-8",
    )
    return path


class _Fixture(unittest.TestCase):
    """A fake source tree + dist pair with matching result records."""

    def setUp(self) -> None:
        """Set up the fixture."""
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.source = _fake_source(root / "tree")
        self.dist = root / "dist"
        self.dist.mkdir()
        self.wheel = self.dist / f"model_protocol_lab-{_VERSION}-py3-none-any.whl"
        self.sdist = self.dist / f"model_protocol_lab-{_VERSION}.tar.gz"
        _write_wheel(self.wheel, source=self.source)
        _write_sdist(self.sdist, source=self.source)
        self.build_record = root / "build-record.json"
        self.build_record.write_text(
            json.dumps(
                {
                    "tool": "release_build",
                    "version": _VERSION,
                    "epoch": _EPOCH,
                    "sdist": {
                        "name": self.sdist.name,
                        "sha256_run1": _sha256(self.sdist),
                        "sha256_run2": _sha256(self.sdist),
                    },
                    "wheel": {
                        "name": self.wheel.name,
                        "sha256_run1": _sha256(self.wheel),
                        "sha256_run2": _sha256(self.wheel),
                    },
                    "verdict": "identical",
                    "source_tree_digest": manifest._tree_digest(self.source),
                    "census_findings": [],
                }
            ),
            encoding="utf-8",
        )
        self.smoke_result = _result_json(root / "smoke.json", "artifact_smoke", self.wheel)
        self.scope_result = _result_json(root / "scope.json", "sdist_scope", self.sdist)

    def emit(self, **overrides: object) -> Path:
        """Emit."""
        kwargs: dict[str, object] = {
            "dist": self.dist,
            "source": self.source,
            "commit": _COMMIT,
            "epoch": _EPOCH,
            "build_record_path": self.build_record,
            "smoke_result_path": self.smoke_result,
            "scope_result_path": self.scope_result,
        }
        kwargs.update(overrides)
        return manifest.emit_manifest(**kwargs)  # type: ignore[arg-type]

    def verify(self, **overrides: object) -> list[tuple[str, bool, str]]:
        """Verify."""
        kwargs: dict[str, object] = {
            "dist": self.dist,
            "manifest_path": self.dist / "artifact-manifest.json",
            "source": self.source,
        }
        kwargs.update(overrides)
        return manifest.verify_manifest(**kwargs)  # type: ignore[arg-type]

    @staticmethod
    def failed_claims(claims: list[tuple[str, bool, str]]) -> list[str]:
        """Return the failed claims."""
        return [name for name, ok, _detail in claims if not ok]


class EmitTests(_Fixture):
    """The emitted manifest carries every block, bound to the artifacts."""

    def test_emit_refuses_wheel_replaced_during_sbom_derivation(self) -> None:
        # BH22-10: there is no emit-time fetch to race; the guard
        # that remains is the post-derivation artifact re-hash, so
        # replace the wheel while the SBOM derives from source.
        replacement = Path(self._tmp.name) / self.wheel.name
        _write_wheel(replacement, {"model_protocol_lab/a.py": "# replacement\n"})
        self.assertNotEqual(_sha256(replacement), _sha256(self.wheel))
        derive = manifest.build_sbom

        def replacing_derive(source: Path, version: str) -> tuple[dict, list[str]]:
            if replacement.exists():
                replacement.replace(self.wheel)
            return derive(source, version)

        with (
            mock.patch.object(manifest, "build_sbom", replacing_derive),
            self.assertRaisesRegex(manifest.ManifestFailure, "changed during manifest generation"),
        ):
            self.emit()
        self.assertFalse(replacement.exists())
        self.assertFalse((self.dist / "artifact-manifest.json").exists())
        self.assertFalse((self.dist / "sbom.cdx.json").exists())

    def test_emit_writes_manifest_and_sbom(self) -> None:
        """Test emit writes manifest and sbom."""
        path = self.emit()
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], "artifact-manifest-1")
        self.assertEqual(data["package"], {"name": "model-protocol-lab", "version": _VERSION})
        by_name = {entry["name"]: entry for entry in data["artifacts"]}
        self.assertEqual(set(by_name), {self.wheel.name, self.sdist.name})
        for artifact in (self.wheel, self.sdist):
            entry = by_name[artifact.name]
            self.assertEqual(entry["sha256"], _sha256(artifact))
            self.assertEqual(entry["size"], artifact.stat().st_size)
        self.assertEqual(data["source"]["commit"], _COMMIT)
        self.assertEqual(data["source"]["source_date_epoch"], _EPOCH)
        self.assertTrue(data["source"]["tree_digest"].startswith("sha256:"))
        self.assertEqual(data["reproducibility"]["verdict"], "identical")
        self.assertEqual(data["verification"]["census"]["result"], "passed")
        self.assertEqual(data["verification"]["census"]["unexpected"], 0)
        self.assertEqual(
            data["verification"]["pack_ceilings"]["MAX_BUNDLE_ENTRIES"],
            1024,
        )
        self.assertEqual(
            data["verification"]["origin_smoke"]["artifact"]["sha256"],
            _sha256(self.wheel),
        )
        self.assertEqual(
            data["verification"]["sdist_scope"]["artifact"]["sha256"],
            _sha256(self.sdist),
        )
        sbom_path = self.dist / data["sbom"]["file"]
        self.assertTrue(sbom_path.is_file())
        self.assertEqual(data["sbom"]["sha256"], _sha256(sbom_path))
        self.assertEqual(data["sbom"]["unresolved_licenses"], ["epsilon"])

    def test_emit_is_deterministic(self) -> None:
        """Test emit is deterministic."""
        first = self.emit().read_bytes()
        second = self.emit().read_bytes()
        self.assertEqual(first, second)

    def test_emit_refuses_smoke_bound_to_another_wheel(self) -> None:
        """Test emit refuses smoke bound to another wheel."""
        self.smoke_result.write_text(
            json.dumps(
                {
                    "tool": "artifact_smoke",
                    "artifact": {"name": self.wheel.name, "sha256": "0" * 64},
                    "report": [],
                    "result": "passed",
                }
            ),
            encoding="utf-8",
        )
        with self.assertRaises(manifest.ManifestFailure) as caught:
            self.emit()
        self.assertIn("smoke", str(caught.exception))

    def test_emit_refuses_missing_scope_result(self) -> None:
        """Test emit refuses missing scope result."""
        self.scope_result.unlink()
        with self.assertRaises(manifest.ManifestFailure):
            self.emit()

    def test_emit_requires_an_executed_sdist_suite(self) -> None:
        # BH22-23: a collect-phase or phase-less receipt is not the
        # producer shape at all; a run-phase receipt whose report
        # proves no executed denominator fails the denominator.
        run = json.loads(self.scope_result.read_text(encoding="utf-8"))
        collected = {**run, "report": ["collection: zero errors"]}
        for records, refusal in (
            ({**collected, "phase": "collect"}, "producer shape"),
            ({key: value for key, value in collected.items() if key != "phase"}, "producer shape"),
            (collected, "denominator"),
        ):
            with self.subTest(records=records):
                self.scope_result.write_text(json.dumps(records), encoding="utf-8")
                with self.assertRaisesRegex(manifest.ManifestFailure, refusal):
                    self.emit()

    def test_emit_refuses_legacy_scope_receipt_with_scratch_origin(self) -> None:
        # BH19-6: the legacy scratch-path origin shape is retired; a
        # receipt must carry the exact producer origin line.
        legacy = json.loads(self.scope_result.read_text(encoding="utf-8"))
        scratch_path = self.dist.parent / "extraction" / "model_protocol_lab" / "__init__.py"
        legacy["report"] = [
            f"origin: {scratch_path}" if line.startswith("origin: ") else line
            for line in legacy["report"]
        ]
        self.scope_result.write_text(json.dumps(legacy), encoding="utf-8")
        with self.assertRaisesRegex(manifest.ManifestFailure, "denominator"):
            self.emit()

    def test_emit_refuses_mismatch_build_record(self) -> None:
        """Test emit refuses mismatch build record."""
        record = json.loads(self.build_record.read_text(encoding="utf-8"))
        record["verdict"] = "mismatch"
        self.build_record.write_text(json.dumps(record), encoding="utf-8")
        with self.assertRaises(manifest.ManifestFailure) as caught:
            self.emit()
        self.assertIn("reproducibility", str(caught.exception))

    def test_emit_refuses_an_epoch_different_from_the_build(self) -> None:
        with self.assertRaisesRegex(manifest.ManifestFailure, "epoch"):
            self.emit(epoch=_EPOCH + 1)

    def test_emit_refuses_a_source_changed_after_the_build(self) -> None:
        record = json.loads(self.build_record.read_bytes())
        record["source_tree_digest"] = manifest._tree_digest(self.source)
        self.build_record.write_text(json.dumps(record), encoding="utf-8")
        (self.source / "README.md").write_text("Edited after the build\n", encoding="utf-8")
        with self.assertRaisesRegex(manifest.ManifestFailure, "source tree"):
            self.emit()

    def test_emit_refuses_version_disagreement(self) -> None:
        """Test emit refuses version disagreement."""
        bad_metadata = "Metadata-Version: 2.4\nName: model-protocol-lab\nVersion: 9.9.9\n"
        _write_wheel(self.wheel, {f"{_DIST_INFO}/METADATA": bad_metadata})
        with self.assertRaises(manifest.ManifestFailure) as caught:
            self.emit()
        # B22-8: identity is canonical-only, so the 9.9.9 METADATA
        # inside the 0.2.0 dist-info refuses by name before the
        # version-agreement comparison is even reached.
        self.assertIn("canonical model_protocol_lab-9.9.9.dist-info", str(caught.exception))


class VerifyTests(_Fixture):
    """The verifier accepts the genuine set and rejects each control."""

    def test_verify_accepts_genuine(self) -> None:
        """Test verify accepts genuine."""
        self.emit()
        claims = self.verify()
        self.assertEqual(self.failed_claims(claims), [], claims)

    def test_verify_ignores_generated_state_while_checking_source_bytes(self) -> None:
        self.emit()
        cache = self.source / ".hypothesis" / "examples"
        cache.mkdir(parents=True)
        (cache / "fixture").write_bytes(b"generated test state")
        (self.source / ".git").write_text("gitdir: worktree-pointer\n", encoding="utf-8")
        for name in (".coverage", ".coverage.fixture-host.123.Xabcde"):
            (self.source / name).write_bytes(b"generated coverage data")
        self.assertEqual(self.failed_claims(self.verify()), [])
        (self.source / ".coveragerc").write_text("[run]\nbranch = True\n", encoding="utf-8")
        self.assertEqual(self.failed_claims(self.verify()), ["source-tree"])

    def test_root_build_output_names_are_excluded_but_nested_ones_bind(self) -> None:
        # BH19-10: legacy (v1/v2) verification is refused, so this
        # pins v3 semantics directly: root build-output names are
        # generated state even as ordinary files, while a nested
        # build-output name is source content and binds.
        self.emit()
        for name, expected in (
            ("dist", []),
            ("release-input.egg-info", []),
            ("tests/build", ["source-tree"]),
        ):
            with self.subTest(name=name):
                added = self.source / name
                added.write_text("source input\n", encoding="utf-8")
                self.assertEqual(self.failed_claims(self.verify()), expected)
                added.unlink()

    def test_verify_refuses_an_unreadable_source_tree(self) -> None:
        self.emit()
        with mock.patch("tools.release_tree.os.scandir", side_effect=PermissionError("unreadable")):
            claim = next(row for row in self.verify() if row[0] == "source-tree")
        self.assertFalse(claim[1])
        self.assertIn("unreadable source", claim[2])

    def test_verify_rejects_conflicting_reproducibility_epoch(self) -> None:
        path = self.emit()
        data = json.loads(path.read_bytes())
        data["reproducibility"]["epoch"] += 1
        path.write_text(json.dumps(data), encoding="utf-8")
        self.assertEqual(self.failed_claims(self.verify()), ["reproducibility-binding"])

    def test_verify_requires_a_passing_census_bound_to_the_archive_members(self) -> None:
        path = self.emit()
        original = path.read_bytes()
        for fields in (
            {"result": "failed"},
            {"unexpected": False},
            {"wheel_members": 0},
            {"sdist_members": 0},
        ):
            with self.subTest(fields=fields):
                data = json.loads(original)
                data["verification"]["census"].update(fields)
                path.write_text(json.dumps(data), encoding="utf-8")
                self.assertEqual(self.failed_claims(self.verify()), ["verification-bindings"])

    def test_verify_binds_versioned_source_digest_to_both_builds(self) -> None:
        record = json.loads(self.build_record.read_bytes())
        record["source_tree_digest"] = manifest._tree_digest(self.source)
        self.build_record.write_text(json.dumps(record), encoding="utf-8")
        path = self.emit()
        data = json.loads(path.read_bytes())
        self.assertEqual(data["source"]["tree_digest_version"], 4)
        self.assertEqual(data["source"]["tree_digest"], record["source_tree_digest"])
        self.assertEqual(self.failed_claims(self.verify()), [])
        data["reproducibility"]["source_tree_digest"] = "sha256:" + "a" * 64
        path.write_text(json.dumps(data), encoding="utf-8")
        self.assertEqual(self.failed_claims(self.verify()), ["reproducibility-binding"])

    def test_verify_rejects_wrong_version(self) -> None:
        """Test verify rejects wrong version."""
        path = self.emit()
        data = json.loads(path.read_text(encoding="utf-8"))
        data["package"]["version"] = "9.9.9"
        path.write_text(json.dumps(data), encoding="utf-8")
        self.assertIn("package-version", self.failed_claims(self.verify()))

    def test_verify_rejects_altered_artifact(self) -> None:
        """Test verify rejects altered artifact."""
        self.emit()
        with self.wheel.open("ab") as handle:
            handle.write(b"tamper")
        failed = self.failed_claims(self.verify())
        self.assertIn("artifact-hashes", failed)

    def test_verify_rejects_swapped_manifest(self) -> None:
        """Test verify rejects swapped manifest."""
        self.emit()
        other = Path(self._tmp.name) / "other"
        other.mkdir()
        other_dist = other / "dist"
        other_dist.mkdir()
        other_wheel = other_dist / self.wheel.name
        _write_wheel(other_wheel, {"model_protocol_lab/a.py": "# different content\n"})
        other_sdist = other_dist / self.sdist.name
        _write_sdist(other_sdist)
        claims = manifest.verify_manifest(
            dist=other_dist,
            manifest_path=self.dist / "artifact-manifest.json",
            source=self.source,
        )
        self.assertIn("artifact-hashes", self.failed_claims(claims))

    def test_verify_rejects_sbom_tamper(self) -> None:
        """Test verify rejects sbom tamper."""
        self.emit()
        sbom = self.dist / "sbom.cdx.json"
        sbom.write_text(sbom.read_text(encoding="utf-8") + " ", encoding="utf-8")
        self.assertIn("sbom-digest", self.failed_claims(self.verify()))

    def test_verify_rejects_sbom_path_outside_dist(self) -> None:
        """The declared SBOM file must be the canonical dist-local name.

        Movement review 2026-12-16: the verifier joined the
        declared path unchecked, so "../outside.json" attested a
        file outside dist.
        """
        path = self.emit()
        outside = self.dist.parent / "outside.json"
        outside.write_text(
            (self.dist / "sbom.cdx.json").read_text(encoding="utf-8"), encoding="utf-8"
        )
        data = json.loads(path.read_text(encoding="utf-8"))
        data["sbom"]["file"] = "../outside.json"
        data["sbom"]["sha256"] = _sha256(outside)
        path.write_text(json.dumps(data), encoding="utf-8")
        self.assertIn("sbom-digest", self.failed_claims(self.verify()))

    def test_verify_rejects_duplicate_artifact_entries(self) -> None:
        """Duplicate artifact entries are malformed, never last-wins.

        Movement review 2026-12-16.
        """
        path = self.emit()
        data = json.loads(path.read_text(encoding="utf-8"))
        data["artifacts"].append(dict(data["artifacts"][0]))
        path.write_text(json.dumps(data), encoding="utf-8")
        self.assertIn("artifacts-present", self.failed_claims(self.verify()))

    def test_verify_rejects_member_tamper_with_rewritten_hash(self) -> None:
        """Test verify rejects member tamper with rewritten hash."""
        path = self.emit()
        _write_wheel(self.wheel, {"model_protocol_lab/a.py": "# tampered member\n"})
        data = json.loads(path.read_text(encoding="utf-8"))
        for entry in data["artifacts"]:
            if entry["name"] == self.wheel.name:
                entry["sha256"] = _sha256(self.wheel)
                entry["size"] = self.wheel.stat().st_size
        path.write_text(json.dumps(data), encoding="utf-8")
        self.assertIn("artifact-members", self.failed_claims(self.verify()))


class _FakeOpener:
    """BH26-27: fetch routes through a proxy-free opener."""

    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def open(self, request: object, timeout: int = 0) -> object:
        import io

        return io.BytesIO(self._payload)


class SbomTests(_Fixture):
    """The SBOM's closures and license cascade are pinned."""

    def _sbom(self) -> dict:
        """Return the sbom."""
        sbom, _unresolved = manifest.build_sbom(self.source, _VERSION)
        return sbom

    def test_sbom_shape_and_root(self) -> None:
        """Test sbom shape and root."""
        sbom = self._sbom()
        self.assertEqual(sbom["bomFormat"], "CycloneDX")
        self.assertEqual(sbom["specVersion"], "1.5")
        root = sbom["metadata"]["component"]
        self.assertEqual(root["name"], "model-protocol-lab")
        self.assertEqual(root["licenses"], [{"license": {"id": "MIT"}}])

    def test_dev_closure_is_exactly_pylock(self) -> None:
        """Test dev closure is exactly pylock."""
        sbom = self._sbom()
        dev = {
            component["name"] for component in sbom["components"] if _closure(component) == "dev"
        }
        self.assertEqual(dev, {"devfake1", "devfake2"})

    def test_hf_licenses_come_from_recorded_truth(self) -> None:
        """BH22-10: SBOM licenses are the hash-truth records verbatim."""
        sbom = self._sbom()
        by_name = {component["name"]: component for component in sbom["components"]}
        self.assertEqual(
            by_name["alpha"]["licenses"],
            [{"expression": "Apache-2.0 AND MIT"}],
        )
        self.assertEqual(by_name["beta"]["licenses"], [{"license": {"id": "Apache-2.0"}}])
        self.assertEqual(by_name["delta"]["licenses"], [{"license": {"id": "Apache-2.0"}}])
        # Measured PyPI forms (2026-11-17): numpy's composite carries
        # 0BSD; shellingham's free-text field is "ISC License".
        self.assertEqual(
            by_name["zeta"]["licenses"],
            [{"expression": "BSD-3-Clause AND 0BSD AND MIT"}],
        )
        self.assertEqual(by_name["eta"]["licenses"], [{"license": {"id": "ISC"}}])
        # gamma is extra-gated in alpha's requires_dist: not in the closure.
        self.assertNotIn("gamma", by_name)
        sources = {
            component["name"]: next(
                prop["value"]
                for prop in component["properties"]
                if prop["name"] == "mpl:license-source"
            )
            for component in sbom["components"]
        }
        self.assertEqual(sources["alpha"], "pypi:license_expression")
        self.assertEqual(sources["beta"], "pypi:license")
        self.assertEqual(sources["delta"], "pypi:classifier")
        self.assertEqual(sources["epsilon"], "unresolved")

    def test_license_cascade_is_recorded_by_lock_hash_truth(self) -> None:
        """BH22-10: the cascade runs at recording time, not emit.

        Measured PyPI forms (2026-11-17): torch's composite
        license_expression, transformers' free-text license field,
        classifier-only Apache, jinja2's ambiguous "BSD License"
        classifier, numpy's 0BSD composite, shellingham's ISC field.
        """
        expected = {
            "alpha": ("Apache-2.0 AND MIT", "pypi:license_expression"),
            "beta": ("Apache-2.0", "pypi:license"),
            "delta": ("Apache-2.0", "pypi:classifier"),
            "epsilon": (None, "unresolved"),
            "zeta": ("BSD-3-Clause AND 0BSD AND MIT", "pypi:license_expression"),
            "eta": ("ISC", "pypi:license"),
        }
        for name, (value, source) in expected.items():
            info = _PYPI[name]["info"]
            payload = {
                "info": info,
                "urls": [
                    {
                        "filename": f"{name}-{info['version']}-py3-none-any.whl",
                        "digests": {"sha256": "a" * 64},
                        "yanked": False,
                    }
                ],
            }
            with mock.patch.object(
                lock_hash_truth.urllib.request,
                "build_opener",
                return_value=_FakeOpener(json.dumps(payload).encode("utf-8")),
            ):
                record = lock_hash_truth.fetch_release(name, info["version"])
            with self.subTest(name=name):
                self.assertEqual(record["license"], {"value": value, "source": source})
        # The recorded edges are structured, marker included.
        payload = {
            "info": _PYPI["alpha"]["info"],
            "urls": [
                {
                    "filename": "alpha-1.0-py3-none-any.whl",
                    "digests": {"sha256": "a" * 64},
                    "yanked": False,
                }
            ],
        }
        with mock.patch.object(
            lock_hash_truth.urllib.request,
            "build_opener",
            return_value=_FakeOpener(json.dumps(payload).encode("utf-8")),
        ):
            record = lock_hash_truth.fetch_release("alpha", "1.0")
        self.assertEqual(record["requires_dist"], _TRUTH["alpha"][3])

    def test_unresolved_license_is_noassertion_and_named(self) -> None:
        """Test unresolved license is noassertion and named."""
        sbom, unresolved = manifest.build_sbom(self.source, _VERSION)
        by_name = {component["name"]: component for component in sbom["components"]}
        self.assertEqual(
            by_name["epsilon"]["licenses"],
            [{"license": {"name": "NOASSERTION"}}],
        )
        self.assertEqual(unresolved, ["epsilon"])


def _closure(component: dict) -> str:
    """Return the closure."""
    for prop in component.get("properties", []):
        if prop["name"] == "mpl:closure":
            return str(prop["value"])
    return ""


class VerifyTotalityTests(_Fixture):
    """BH13-4: malformed manifests fail named claims, never tracebacks.

    The verifier's user story is checking a downloaded release's
    receipt, so type-confused JSON is the expected hostile case:
    every malformed shape must surface as a failed named claim.
    """

    def test_non_object_manifest_fails_readable_claim(self) -> None:
        """Test non object manifest fails readable claim."""
        path = self.dist / "artifact-manifest.json"
        path.write_text(json.dumps(["not", "an", "object"]), encoding="utf-8")
        claims = self.verify()
        self.assertEqual(self.failed_claims(claims), ["manifest-readable"])

    def test_string_artifact_entries_fail_present_claim(self) -> None:
        """Test string artifact entries fail present claim."""
        path = self.emit()
        data = json.loads(path.read_text(encoding="utf-8"))
        data["artifacts"] = ["wheel-name", "sdist-name"]
        path.write_text(json.dumps(data), encoding="utf-8")
        self.assertIn("artifacts-present", self.failed_claims(self.verify()))

    def test_int_artifact_name_fails_present_claim(self) -> None:
        """Test int artifact name fails present claim."""
        path = self.emit()
        data = json.loads(path.read_text(encoding="utf-8"))
        data["artifacts"][0]["name"] = 7
        path.write_text(json.dumps(data), encoding="utf-8")
        self.assertIn("artifacts-present", self.failed_claims(self.verify()))

    def test_string_package_fails_version_claims(self) -> None:
        """Test string package fails version claims."""
        path = self.emit()
        data = json.loads(path.read_text(encoding="utf-8"))
        data["package"] = "model-protocol-lab"
        path.write_text(json.dumps(data), encoding="utf-8")
        failed = self.failed_claims(self.verify())
        self.assertIn("package-version", failed)
        self.assertIn("sbom-package", failed)

    def test_non_utf8_wheel_metadata_fails_version_claim(self) -> None:
        """Test non utf8 wheel metadata fails version claim."""
        self.emit()
        with zipfile.ZipFile(self.wheel, "w") as archive:
            for member in _wheel_members():
                payload: bytes | str = (
                    b"\xff\xfe not utf-8"
                    if member.endswith("/METADATA")
                    else f"content of {member}\n"
                )
                archive.writestr(member, payload)
        self.assertIn("package-version", self.failed_claims(self.verify()))


class VerificationBindingTests(_Fixture):
    """BH13-5: verify re-validates the embedded results it displays.

    Emit enforces each embedded result's tool, pass status, artifact
    name and hash; verify must enforce the same, so a manifest cannot
    carry a failed (or foreign) verification record under a
    fully-verified receipt.
    """

    def test_embedded_failed_result_fails_bindings(self) -> None:
        """Test embedded failed result fails bindings."""
        path = self.emit()
        data = json.loads(path.read_text(encoding="utf-8"))
        data["verification"]["origin_smoke"]["result"] = "failed"
        path.write_text(json.dumps(data), encoding="utf-8")
        self.assertIn("verification-bindings", self.failed_claims(self.verify()))

    def test_embedded_foreign_tool_fails_bindings(self) -> None:
        """Test embedded foreign tool fails bindings."""
        path = self.emit()
        data = json.loads(path.read_text(encoding="utf-8"))
        data["verification"]["sdist_scope"]["tool"] = "something_else"
        path.write_text(json.dumps(data), encoding="utf-8")
        self.assertIn("verification-bindings", self.failed_claims(self.verify()))

    def test_embedded_wrong_artifact_name_fails_bindings(self) -> None:
        """Test embedded wrong artifact name fails bindings."""
        path = self.emit()
        data = json.loads(path.read_text(encoding="utf-8"))
        data["verification"]["origin_smoke"]["artifact"]["name"] = "other.whl"
        path.write_text(json.dumps(data), encoding="utf-8")
        self.assertIn("verification-bindings", self.failed_claims(self.verify()))

    def test_embedded_collect_only_scope_fails_bindings(self) -> None:
        path = self.emit()
        data = json.loads(path.read_text(encoding="utf-8"))
        result = data["verification"]["sdist_scope"]
        result.update(phase="collect", report=["collection: zero errors"])
        path.write_text(json.dumps(data), encoding="utf-8")
        self.assertIn("verification-bindings", self.failed_claims(self.verify()))


class MemberCeilingTests(unittest.TestCase):
    """BH13-6: _member_digests reads are ceiling-bound, refusing by name.

    A crafted archive member must not amplify into unbounded memory:
    the reader streams under ceilings mirroring pack.py's RTI-02
    producer ceilings and refuses by name over a ceiling.
    """

    def test_member_ceiling_names_the_member(self) -> None:
        """Test member ceiling names the member."""
        with TemporaryDirectory() as tmp:
            wheel = Path(tmp) / "x.whl"
            with zipfile.ZipFile(wheel, "w", zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("model_protocol_lab/big.py", b"\0" * 4096)
            with (
                mock.patch.object(manifest, "_MAX_MEMBER_BYTES", 1024),
                self.assertRaises(manifest.ManifestFailure) as caught,
            ):
                manifest._member_digests(wheel)
        self.assertIn("model_protocol_lab/big.py", str(caught.exception))

    def test_aggregate_ceiling_names_the_archive(self) -> None:
        """Test aggregate ceiling names the archive."""
        with TemporaryDirectory() as tmp:
            wheel = Path(tmp) / "x.whl"
            with zipfile.ZipFile(wheel, "w") as archive:
                archive.writestr("model_protocol_lab/a.py", b"a" * 800)
                archive.writestr("model_protocol_lab/b.py", b"b" * 800)
            with (
                mock.patch.object(manifest, "_MAX_MEMBER_BYTES", 4096),
                mock.patch.object(manifest, "_MAX_TOTAL_MEMBER_BYTES", 1024),
                self.assertRaises(manifest.ManifestFailure) as caught,
            ):
                manifest._member_digests(wheel)
        self.assertIn("x.whl", str(caught.exception))

    def test_count_ceiling_names_the_archive(self) -> None:
        """Test count ceiling names the archive."""
        with TemporaryDirectory() as tmp:
            wheel = Path(tmp) / "x.whl"
            with zipfile.ZipFile(wheel, "w") as archive:
                for index in range(5):
                    archive.writestr(f"model_protocol_lab/m{index}.py", b"x")
            with (
                mock.patch.object(manifest, "_MAX_MEMBERS", 3),
                self.assertRaises(manifest.ManifestFailure) as caught,
            ):
                manifest._member_digests(wheel)
        self.assertIn("x.whl", str(caught.exception))

    def test_sdist_member_ceiling_names_the_member(self) -> None:
        """Test sdist member ceiling names the member."""
        with TemporaryDirectory() as tmp:
            sdist = Path(tmp) / "x.tar.gz"
            data = b"\0" * 4096
            with tarfile.open(sdist, "w:gz") as archive:
                info = tarfile.TarInfo("model_protocol_lab-0.2.0/model_protocol_lab/big.py")
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
            with (
                mock.patch.object(manifest, "_MAX_MEMBER_BYTES", 1024),
                self.assertRaises(manifest.ManifestFailure) as caught,
            ):
                manifest._member_digests(sdist)
        self.assertIn("model_protocol_lab/big.py", str(caught.exception))


class CeilingParityTests(_Fixture):
    """BH13-6: the manifest reader's ceilings equal pack.py's RTI-02 values."""

    def test_ceilings_match_pack(self) -> None:
        """Test ceilings match pack."""
        ceilings = manifest._pack_ceilings(self.source)
        self.assertEqual(manifest._MAX_MEMBER_BYTES, ceilings["MAX_BUNDLE_FILE_BYTES"])
        self.assertEqual(manifest._MAX_TOTAL_MEMBER_BYTES, ceilings["MAX_BUNDLE_TOTAL_BYTES"])
        self.assertEqual(manifest._MAX_MEMBERS, ceilings["MAX_BUNDLE_ENTRIES"])

    def test_verify_fails_members_claim_over_ceiling(self) -> None:
        """Test verify fails members claim over ceiling."""
        self.emit()
        with mock.patch.object(manifest, "_MAX_MEMBER_BYTES", 8):
            failed = self.failed_claims(self.verify())
        self.assertIn("artifact-members", failed)


class SpdxExpressionTests(unittest.TestCase):
    """BH13-7: the SPDX validator implements the expression grammar.

    Dangling, doubled or bare operators are not expressions; a
    malformed license_expression falls through the cascade to
    classifiers / NOASSERTION instead of landing in the SBOM as an
    invalid license id.
    """

    def test_valid_expressions(self) -> None:
        """Test valid expressions."""
        for text in (
            "MIT",
            "MIT+",
            "MIT OR Apache-2.0",
            "Apache-2.0 AND MIT",
            "(MIT OR Apache-2.0) AND BSD-3-Clause",
            "BSD-3-Clause AND 0BSD AND MIT",
            "Apache-2.0 WITH LLVM-exception",
            "GPL-2.0-only WITH Classpath-exception-2.0",
        ):
            self.assertTrue(manifest._is_spdx_expression(text), text)

    def test_invalid_expressions(self) -> None:
        """Test invalid expressions."""
        for text in (
            "",
            "OR",
            "AND",
            "WITH MIT",
            "MIT OR",
            "OR MIT",
            "MIT AND",
            "MIT AND AND MIT",
            "MIT OR OR MIT",
            "MIT WITH",
            "MIT WITH AND",
            "MIT OR (Apache-2.0",
            "MIT)",
            "()",
            "FooBar",
        ):
            self.assertFalse(manifest._is_spdx_expression(text), text)

    def test_bare_operator_resolves_unresolved(self) -> None:
        """Test bare operator resolves unresolved."""
        info = {"license_expression": "OR", "license": None, "classifiers": []}
        self.assertEqual(manifest._resolve_license(info), (None, "unresolved"))

    def test_bare_operator_falls_through_to_classifier(self) -> None:
        """Test bare operator falls through to classifier."""
        info = {
            "license_expression": "OR",
            "license": None,
            "classifiers": ["License :: OSI Approved :: MIT License"],
        }
        self.assertEqual(manifest._resolve_license(info), ("MIT", "pypi:classifier"))


class WorkflowTests(unittest.TestCase):
    """The release workflow emits the manifest and records the recipe."""

    def test_release_yml_wires_the_manifest(self) -> None:
        """Test release yml wires the manifest."""
        text = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
        self.assertIn("tools/artifact_manifest.py emit", text)
        self.assertIn("--build-record", text)
        self.assertIn("--result-json", text)
        self.assertIn("artifact-manifest.json", text)
        self.assertIn("gh attestation verify", text)

    def test_release_evidence_stays_outside_the_source_checkout(self) -> None:
        text = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
        self.assertEqual(text.count('--build-record "$RUNNER_TEMP/build-record.json"'), 2)
        for check in ("smoke", "scope"):
            with self.subTest(check=check):
                path = f'"$RUNNER_TEMP/{check}-result.json"'
                self.assertIn(f"--result-json {path}", text)
                self.assertIn(f"--{check}-result {path}", text)


if __name__ == "__main__":
    unittest.main()
