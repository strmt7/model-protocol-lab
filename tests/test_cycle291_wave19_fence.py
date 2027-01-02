"""Wave-19 fence repairs: plant + legitimate-control regression tests.

Covers BH19-5/6/7/10/11/22/23/24/25/26/30/31/32/33 (design:
agents_out/bughunt19/design_fence.md). Every plant names the refusal
it must produce; every control is the genuine shape that must keep
passing, so removing a guard fails a named test.

BH19-11 grammar provenance: real ``ccc`` output captured 2026-12-24
in an isolated project (ccc 0.2.42 from the cached venv; the pinned
0.2.44 venv on this host is incomplete and carries no ``ccc``
binary, so the capture is one patch release behind the pin -- the
grammar must be re-captured when 0.2.44 installs cleanly). Captured
index output (stdout+stderr merged, as ``_run`` merges them)::

    Project: <dir>

    Index stats:
      Chunks: 1
      Files:  1
      Languages:
        python: 1 chunks
    Indexing: 1 files listed | 1 added, 0 deleted, 0 reprocessed, 0 unchanged, error: 0

A second run reports ``0 added, ..., 1 unchanged``. Captured search
JSON carries ``content`` as the exact source lines start..end joined
by newlines (no trailing newline, no line-number prefixes) and a
float ``score`` (0.8495... for the capture query).
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import sys
import tarfile
import tempfile
import unittest
import warnings
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tools import agent_context as ag  # noqa: E402
from tools import artifact_census as ac  # noqa: E402
from tools import artifact_manifest as am  # noqa: E402
from tools import artifact_smoke as smoke  # noqa: E402
from tools import callable_contract_audit as ca  # noqa: E402
from tools import cocoindex_agent_search as cc  # noqa: E402
from tools import deepsource_inventory as ds  # noqa: E402
from tools import lock_hash_truth as lh  # noqa: E402
from tools import release_build as rb  # noqa: E402
from tools import release_policy as rp  # noqa: E402
from tools import release_tree as rt  # noqa: E402
from tools import sdist_scope as ss  # noqa: E402

# Captured real ccc index output (see module docstring), 1 file.
CCC_INDEX_OK = (
    "Project: /capture/proj\n\nIndex stats:\n  Chunks: 1\n  Files:  1\n"
    "  Languages:\n    python: 1 chunks\n"
    "Indexing: 1 files listed | 1 added, 0 deleted, 0 reprocessed, "
    "0 unchanged, error: 0\n"
)
CCC_INDEX_ZERO = (
    "Index stats:\n  Files:  0\n"
    "Indexing: 0 files listed | 0 added, 0 deleted, 0 reprocessed, "
    "0 unchanged, error: 0\n"
)
# Captured real ccc search JSON shape (1 hit, exact source lines).
CCC_SEARCH = json.dumps(
    {
        "type": "search",
        "success": True,
        "results": [
            {
                "file_path": "sample.py",
                "language": "python",
                "content": "def alpha():\n    return 1\n\ndef beta():\n    return alpha() + 1",
                "start_line": 1,
                "end_line": 5,
                "score": 0.8495421274940824,
            }
        ],
        "total_returned": 1,
        "offset": 0,
        "message": None,
    }
)

SMOKE_REPORT = [
    "origin: package, cli and mcp_server resolve in the isolated venv",
    "version: installed 0.2.0 == wheel METADATA",
    "help: top level plus 13 subcommands render",
    "catalog: 8 bytes, byte-identical to the source tree",
    "fixtures build + inspect: round-trip on external inputs",
    "diff-reports: the sample report compares identical to its copy",
    "pack + verify --bundle: the sealed sample report verifies",
    "mcp: model-protocol-lab-mcp --self-test passes",
]
SCOPE_REPORT = [
    "scope: 1 of 2 dev-layer modules (1 checkout-only, 0 hf-layer excluded by layer)",
    "origin: model_protocol_lab/__init__.py in the isolated venv site-packages",
    "collection: zero errors",
    "run: executed 5, skipped 1",
    "run: green",
]


class NativeFenceTests(unittest.TestCase):
    """BH19-5: PEP 503 separator runs cannot respell the blocked closure."""

    def test_separator_run_spellings_are_unqualified(self) -> None:
        for spelling in (
            "vllm--cpu==0.33.0",
            "vllm-_-cpu==0.33.0",
            "vllm..cpu==0.33.0",
            "VLLM__GPU==1",
            "vllm[cpu]==1",
        ):
            text = f'[project]\nname="x"\nversion="1"\ndependencies=["{spelling}"]\n'
            with self.subTest(spelling=spelling):
                self.assertEqual(rp._native_dependency_scope(text)["status"], "unqualified")

    def test_blocked_pin_and_excluded_controls(self) -> None:
        blocked = '[project]\nname="x"\nversion="1"\ndependencies=["vllm==0.33.0"]\n'
        self.assertEqual(rp._native_dependency_scope(blocked)["status"], "blocked")
        excluded = '[project]\nname="x"\nversion="1"\ndependencies=["requests==2"]\n'
        self.assertEqual(rp._native_dependency_scope(excluded)["status"], "excluded")


class DuplicateJobIdTests(unittest.TestCase):
    """BH19-24: recorded evidence cannot reuse one job id everywhere."""

    def _bundle(self, job_id: int) -> dict:
        sha = "a" * 40
        bundle: dict = {
            "sha": sha,
            "runs": {},
            "ci_jobs": [],
            "workflow_jobs": {},
            "version_at_sha": "1.0",
        }
        counter = 0
        for index, (key, workflow) in enumerate(rp.REQUIRED_WORKFLOWS.items()):
            bundle["runs"][key] = {"id": 100 + index, "run_attempt": 1, "workflow": workflow}
            jobs = []
            for name in rp.REQUIRED_JOBS[key]:
                counter += 1
                jobs.append(
                    {
                        "id": job_id or counter,
                        "run_id": 100 + index,
                        "run_attempt": 1,
                        "name": name,
                    }
                )
            if key == "ci":
                bundle["ci_jobs"] = jobs
            else:
                bundle["workflow_jobs"][key] = jobs
        return bundle

    def test_duplicate_job_ids_refused(self) -> None:
        with self.assertRaisesRegex(rp.PolicyError, "duplicate job ids"):
            rp._validate_bundle_shape(self._bundle(999))

    def test_unique_job_ids_validate(self) -> None:
        self.assertIsNone(rp._validate_bundle_shape(self._bundle(0)))


class ReceiptDenominatorTests(unittest.TestCase):
    """BH19-6/32: receipts prove their denominator or fail."""

    def test_genuine_receipts_pass(self) -> None:
        scope = {"phase": "run", "report": SCOPE_REPORT}
        self.assertTrue(am._result_report_ok("sdist_scope", scope, (1, 2, 1, 0)))
        self.assertTrue(am._result_report_ok("artifact_smoke", {"report": SMOKE_REPORT}))

    def test_shrunk_scope_receipt_fails(self) -> None:
        report = list(SCOPE_REPORT)
        report[0] = (
            "scope: 9 of 10 dev-layer modules (1 checkout-only, 0 hf-layer excluded by layer)"
        )
        report[3] = "run: executed 1, skipped 999999"
        scope = {"phase": "run", "report": report}
        self.assertFalse(am._result_report_ok("sdist_scope", scope, (9, 10, 1, 0)))

    def test_bare_smoke_prefixes_fail(self) -> None:
        report = [
            "origin:",
            "version:",
            "help:",
            "catalog:",
            "fixtures build",
            "diff-reports:",
            "pack + verify",
            "mcp:",
        ]
        self.assertFalse(am._result_report_ok("artifact_smoke", {"report": report}))

    def test_junit_suite_totals_must_agree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            junit = Path(tmp) / "j.xml"
            junit.write_text(
                '<testsuite tests="1" failures="1" errors="1" skipped="0">'
                '<testcase classname="tests.test_a" name="t"/></testsuite>',
                encoding="utf-8",
            )
            with self.assertRaises(ss.ScopeFailure):
                ss._verify_executed(junit, ["tests/test_a.py"])
            junit.write_text(
                '<testsuite tests="2" failures="0" errors="0" skipped="1">'
                '<testcase classname="tests.test_a" name="t"/>'
                '<testcase classname="tests.test_a" name="u"><skipped/></testcase>'
                "</testsuite>",
                encoding="utf-8",
            )
            self.assertEqual(ss._verify_executed(junit, ["tests/test_a.py"]), (1, 1))


def _scope_fixture(root: Path, sdist_checkout: str) -> tuple[Path, Path]:
    """Sdist + source whose declarations differ only as directed.

    Genuine sdist shape (BH20-10): the execution-tree binding
    requires the declared members with source-equal pyproject,
    package and test-helper bytes and the inert setup.cfg stub.
    """
    layers = json.dumps({"layers": {"base": ["test_a.py", "test_b.py"], "posix": [], "hf": []}})
    shared = {
        "pyproject.toml": (
            '[build-system]\nrequires=["setuptools==84.2.1"]\n'
            'build-backend="setuptools.build_meta"\n'
            '[project]\nname="model-protocol-lab"\nversion="0.2.0"\n'
        ),
        "CHANGELOG.md": "c\n",
        "CODE_OF_CONDUCT.md": "c\n",
        "CONTRIBUTING.md": "c\n",
        "LICENSE": "MIT\n",
        "MANIFEST.in": "m\n",
        "README.md": "r\n",
        "model_protocol_lab/__init__.py": "",
        "model_protocol_lab/py.typed": "",
        "tests/test_a.py": "def test_x():\n    assert True\n",
        "tests/test_b.py": "def test_x():\n    assert True\n",
        "tests/_mutation_gate.py": "# helper\n",
        "tests/_test_conventions.py": "# helper\n",
        "tests/data/UnicodeData.txt": "data\n",
        "tests/test_layers.json": layers,
    }
    pkg = root / "pkg-1.0"
    for relative, text in shared.items():
        path = pkg / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    (pkg / "tests/CHECKOUT_ONLY").write_text(sdist_checkout, encoding="utf-8")
    (pkg / "setup.cfg").write_text("[egg_info]\ntag_build = \ntag_date = 0\n\n", encoding="utf-8")
    metadata = (
        "Metadata-Version: 2.4\nName: model-protocol-lab\nVersion: 0.2.0\n"
        "License-File: LICENSE\nDynamic: license-file\n"
    )
    (pkg / "PKG-INFO").write_text(metadata, encoding="utf-8")
    egg = pkg / "model_protocol_lab.egg-info"
    egg.mkdir()
    (egg / "PKG-INFO").write_text(metadata, encoding="utf-8")
    (egg / "dependency_links.txt").write_text("\n", encoding="utf-8")
    (egg / "entry_points.txt").write_text("", encoding="utf-8")
    (egg / "requires.txt").write_text("", encoding="utf-8")
    (egg / "top_level.txt").write_text("model_protocol_lab\n", encoding="utf-8")
    members = sorted(str(path.relative_to(pkg)) for path in pkg.rglob("*") if path.is_file())
    (egg / "SOURCES.txt").write_text(
        "\n".join(
            sorted(
                (set(members) | {"model_protocol_lab.egg-info/SOURCES.txt"})
                - {"PKG-INFO", "setup.cfg"}
            )
        )
        + "\n",
        encoding="utf-8",
    )
    sdist = root / "pkg-1.0.tar.gz"
    with tarfile.open(sdist, "w:gz") as archive:
        archive.add(pkg, arcname="pkg-1.0")
    source = root / "source"
    requirements = source / "tools/requirements"
    requirements.mkdir(parents=True)
    for name in ("pip.txt", "pip-setuptools.txt", "build.txt", "dev-hf.txt"):
        (requirements / name).write_text("x==1\n", encoding="utf-8")
    for relative, text in shared.items():
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    (source / "tests/CHECKOUT_ONLY").write_text("test_b.py | because\n", encoding="utf-8")
    return sdist, source


class SdistScopeBindingTests(unittest.TestCase):
    """BH19-6: the sdist cannot declare its own denominator."""

    def test_sdist_declared_scope_refused_pre_venv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sdist, source = _scope_fixture(Path(tmp), "test_a.py | x\ntest_b.py | y\n")
            with self.assertRaises(ss.ScopeFailure):
                ss.run_scope(sdist, source, Path(tmp) / "w", "run")

    def test_source_bound_scope_runs_green(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sdist, source = _scope_fixture(Path(tmp), "test_b.py | because\n")

            def fake(argv, *, cwd, env, label, timeout=0, failure_output=None):  # type: ignore[no-untyped-def]
                result = mock.Mock(stdout=b"", stderr=b"", returncode=0)
                if label == "package origin probe":
                    result.stdout = b"model_protocol_lab/__init__.py\n"
                if label == "sdist-only run":
                    junit = [a.split("=", 1)[1] for a in argv if a.startswith("--junitxml=")][0]
                    Path(junit).write_text(
                        '<testsuites><testsuite tests="1" failures="0" errors="0" '
                        'skipped="0"><testcase classname="tests.test_a" name="test_x"/>'
                        "</testsuite></testsuites>",
                        encoding="utf-8",
                    )
                return result

            with mock.patch.object(ss, "_run", fake):
                report = ss.run_scope(sdist, source, Path(tmp) / "w", "run")
            self.assertEqual(report[-1], "run: green")
            self.assertIn("1 of 2", report[0])


def _genuine_manifest(root: Path) -> tuple[Path, Path, Path, Path, Path, dict, dict]:
    """A genuine source/dist/record set the manifest accepts."""
    src = root / "src"
    files = {
        "model_protocol_lab/__init__.py": "# genuine\n",
        # Genuine smoke derivations (BH22-23): catalog stdout is
        # the 8 bytes "catalog\n"; cli_parser registers the
        # receipt's 13 literal top-level subcommands.
        "model_protocol_lab/cli.py": (
            '"""Fixture CLI."""\n\n\n'
            "def main(argv=None):\n"
            '    """Print the catalog."""\n'
            '    if argv == ["catalog"]:\n'
            '        print("catalog")\n'
            "    return 0\n"
        ),
        "model_protocol_lab/cli_parser.py": (
            '"""Fixture parser."""\n\n\ndef build(sub):\n'
            '    """Register subcommands."""\n'
            + "".join(f'    sub.add_parser("cmd{index:02d}")\n' for index in range(1, 14))
        ),
        "model_protocol_lab/py.typed": "",
        "model_protocol_lab/pack.py": (
            "MAX_BUNDLE_ZIP_BYTES=1\nMAX_BUNDLE_ENTRIES=2\n"
            "MAX_BUNDLE_FILE_BYTES=3\nMAX_BUNDLE_TOTAL_BYTES=4\n"
        ),
        "LICENSE": "MIT\n",
        "CHANGELOG.md": "c\n",
        "CODE_OF_CONDUCT.md": "c\n",
        "CONTRIBUTING.md": "c\n",
        "MANIFEST.in": "m\n",
        "README.md": "r\n",
        "pyproject.toml": (
            '[build-system]\nrequires=["setuptools==84.2.1"]\nbuild-backend="setuptools.build_meta"\n'
            '[project]\nname="model-protocol-lab"\nversion="0.2.0"\nlicense="MIT"\n'
            '[project.optional-dependencies]\nhf=["alpha>=1"]\n'
        ),
        "pylock.toml": 'lock-version="1.0"\n[[packages]]\nname="devfake1"\nversion="0.1"\n',
        # Selected module carries executed+skipped (5+1) methods
        # for the scope receipt's denominator cap (BH22-23).
        "tests/test_a.py": "".join(
            f"def test_{index}():\n    assert True\n\n\n" for index in range(6)
        ),
        "tests/test_b.py": "# b\n",
        "tests/_mutation_gate.py": "# h\n",
        "tests/_test_conventions.py": "# h\n",
        "tests/data/UnicodeData.txt": "d\n",
        "tests/CHECKOUT_ONLY": "test_b.py | because\n",
        "tests/test_layers.json": json.dumps(
            {"layers": {"base": ["test_a.py", "test_b.py"], "posix": [], "hf": []}}
        ),
        "tools/release_build.py": "# builder\n",
        "tools/requirements/pip.txt": "pip==1 \\\n --hash=sha256:aa\n",
        "tools/requirements/pip-setuptools.txt": ("setuptools==1 \\\n --hash=sha256:bb\n"),
        "tools/requirements/build.txt": "build==1 \\\n --hash=sha256:cc\n",
        # BH22-10: hf versions derive from the dev-hf lock and
        # licenses/edges from schema-3 hash truth (below).
        "tools/requirements/dev-hf.txt": f"alpha==1.0 \\\n --hash=sha256:{'a' * 64}\n",
    }
    truth_releases = {
        f"{name}=={version}": {
            "files": [{"filename": f"{name}-{version}-py3-none-any.whl", "sha256": "a" * 64}],
            "yanked_files": [],
            "requires_python": ">=3.11",
            "requires_dist": [],
            "license": {"value": "MIT", "source": "pypi:license_expression"},
        }
        for name, version in (("alpha", "1.0"), ("devfake1", "0.1"))
    }
    files["tools/requirements/hash_truth.json"] = (
        json.dumps(
            {
                "schema": "lock-hash-truth-3",
                "source": "https://pypi.org/pypi/<name>/<version>/json",
                "releases": truth_releases,
                "lock_pins": {
                    "dev-hf.txt": [{"name": "alpha", "version": "1.0", "extras": [], "marker": ""}]
                },
            },
            indent=1,
            sort_keys=True,
        )
        + "\n"
    )
    for relative, text in files.items():
        path = src / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    dist = root / "dist"
    dist.mkdir()
    wheel = dist / "model_protocol_lab-0.2.0-py3-none-any.whl"
    # Genuine generated content (BH20-4): hf extra declared above.
    metadata = (
        "Metadata-Version: 2.4\nName: model-protocol-lab\nVersion: 0.2.0\n"
        "License-Expression: MIT\nLicense-File: LICENSE\nDynamic: license-file\n"
        'Provides-Extra: hf\nRequires-Dist: alpha>=1; extra == "hf"\n'
    )
    generated = {
        "METADATA": metadata,
        "WHEEL": (
            "Wheel-Version: 1.0\nGenerator: setuptools (84.2.1)\n"
            "Root-Is-Purelib: true\nTag: py3-none-any\n"
        ),
        "entry_points.txt": "",
        "top_level.txt": "model_protocol_lab\n",
        "licenses/LICENSE": files["LICENSE"],
    }
    wheel_contents: dict[str, bytes] = {
        relative: files[relative].encode()
        for relative in (
            "model_protocol_lab/__init__.py",
            "model_protocol_lab/cli.py",
            "model_protocol_lab/cli_parser.py",
            "model_protocol_lab/py.typed",
            "model_protocol_lab/pack.py",
        )
    }
    for name in ac._DIST_FILES:
        if name != "RECORD":
            wheel_contents[f"model_protocol_lab-0.2.0.dist-info/{name}"] = generated[name].encode()
    record_member = "model_protocol_lab-0.2.0.dist-info/RECORD"
    rows = []
    for member in sorted([*wheel_contents, record_member]):
        if member == record_member:
            rows.append(f"{member},,")
        else:
            digest = base64.urlsafe_b64encode(hashlib.sha256(wheel_contents[member]).digest())
            rows.append(
                f"{member},sha256={digest.rstrip(b'=').decode()},{len(wheel_contents[member])}"
            )
    wheel_contents[record_member] = ("\n".join(rows) + "\n").encode()
    with zipfile.ZipFile(wheel, "w") as archive:
        for member, data in wheel_contents.items():
            archive.writestr(member, data)
    sdist = dist / "model_protocol_lab-0.2.0.tar.gz"
    members = (
        list(ac._ROOT_FILES)
        + [
            "model_protocol_lab/__init__.py",
            "model_protocol_lab/cli.py",
            "model_protocol_lab/cli_parser.py",
            "model_protocol_lab/py.typed",
            "model_protocol_lab/pack.py",
        ]
        + [f"model_protocol_lab.egg-info/{name}" for name in ac._EGG_INFO_FILES]
        + [
            "tests/test_a.py",
            "tests/test_b.py",
            "tests/_mutation_gate.py",
            "tests/_test_conventions.py",
            "tests/data/UnicodeData.txt",
            "tests/CHECKOUT_ONLY",
            "tests/test_layers.json",
        ]
    )
    sdist_generated = {
        "PKG-INFO": metadata,
        "setup.cfg": "[egg_info]\ntag_build = \ntag_date = 0\n\n",
        "model_protocol_lab.egg-info/PKG-INFO": metadata,
        "model_protocol_lab.egg-info/SOURCES.txt": (
            "\n".join(sorted(m for m in members if m not in ("PKG-INFO", "setup.cfg"))) + "\n"
        ),
        "model_protocol_lab.egg-info/dependency_links.txt": "\n",
        "model_protocol_lab.egg-info/entry_points.txt": "",
        "model_protocol_lab.egg-info/requires.txt": "\n[hf]\nalpha>=1\n",
        "model_protocol_lab.egg-info/top_level.txt": "model_protocol_lab\n",
    }
    with tarfile.open(sdist, "w:gz") as archive:
        for relative in members:
            data = sdist_generated.get(relative, files.get(relative, "gen\n")).encode()
            info = tarfile.TarInfo(f"model_protocol_lab-0.2.0/{relative}")
            info.size = len(data)
            info.mode = 0o644
            archive.addfile(info, io.BytesIO(data))

    def sha(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    record = {
        "tool": "release_build",
        "version": "0.2.0",
        "epoch": 100,
        "source_tree_digest": am._tree_digest(src),
        "census_findings": [],
        "wheel": {"name": wheel.name, "sha256_run1": sha(wheel), "sha256_run2": sha(wheel)},
        "sdist": {"name": sdist.name, "sha256_run1": sha(sdist), "sha256_run2": sha(sdist)},
        "verdict": "identical",
    }
    record_path = root / "record.json"
    record_path.write_text(json.dumps(record), encoding="utf-8")

    def result(name: str, tool: str, artifact: Path, report: list[str], **extra: object) -> Path:
        path = root / name
        path.write_text(
            json.dumps(
                {
                    "tool": tool,
                    "result": "passed",
                    "artifact": {"name": artifact.name, "sha256": sha(artifact)},
                    "report": report,
                    **extra,
                }
            ),
            encoding="utf-8",
        )
        return path

    smoke_result = result("smoke.json", "artifact_smoke", wheel, SMOKE_REPORT)
    scope_result = result("scope.json", "sdist_scope", sdist, SCOPE_REPORT, phase="run")

    kwargs = {
        "dist": dist,
        "source": src,
        "commit": "a" * 40,
        "epoch": 100,
        "build_record_path": record_path,
        "smoke_result_path": smoke_result,
        "scope_result_path": scope_result,
    }
    return src, dist, wheel, sdist, record_path, record, kwargs


class ManifestDowngradeTests(unittest.TestCase):
    """BH19-7/10/26: no legacy downgrade, SBOM shape, content binding."""

    def test_genuine_emit_and_verify(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src, dist, wheel, sdist, _rec, _record, kwargs = _genuine_manifest(Path(tmp))
            am.emit_manifest(**kwargs)  # type: ignore[arg-type]
            claims = am.verify_manifest(
                dist=dist, manifest_path=dist / "artifact-manifest.json", source=src
            )
            self.assertTrue(all(ok for _name, ok, _detail in claims), claims)
            self.assertEqual(ac.check_wheel(wheel, src), [])
            self.assertEqual(ac.check_sdist(sdist, src), [])

    def test_downgrade_and_commit_plants_fail_claims(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src, dist, _wheel, _sdist, _rec, _record, kwargs = _genuine_manifest(Path(tmp))
            am.emit_manifest(**kwargs)  # type: ignore[arg-type]
            manifest = json.loads((dist / "artifact-manifest.json").read_text(encoding="utf-8"))
            plants = [
                ("v2", lambda m: m["source"].update(tree_digest_version=2)),
                ("legacy", lambda m: m["source"].pop("tree_digest_version")),
                ("commit", lambda m: m["source"].update(commit="not-a-sha")),
            ]
            for label, mutate in plants:
                forged = json.loads(json.dumps(manifest))
                mutate(forged)
                (dist / "artifact-manifest.json").write_text(json.dumps(forged), encoding="utf-8")
                failed = [
                    name
                    for name, ok, _detail in am.verify_manifest(
                        dist=dist, manifest_path=dist / "artifact-manifest.json", source=src
                    )
                    if not ok
                ]
                with self.subTest(plant=label):
                    self.assertTrue(failed)

    def test_shapeless_sbom_and_dropped_dev_component_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src, dist, _wheel, _sdist, _rec, _record, kwargs = _genuine_manifest(Path(tmp))
            am.emit_manifest(**kwargs)  # type: ignore[arg-type]
            manifest = json.loads((dist / "artifact-manifest.json").read_text(encoding="utf-8"))
            shapeless = {
                "metadata": {"component": {"name": "model-protocol-lab", "version": "0.2.0"}},
                "components": [{"name": "anything", "version": "0"}],
            }
            (dist / "sbom.cdx.json").write_text(json.dumps(shapeless), encoding="utf-8")
            forged = json.loads(json.dumps(manifest))
            forged["sbom"]["sha256"] = hashlib.sha256(
                (dist / "sbom.cdx.json").read_bytes()
            ).hexdigest()
            forged["sbom"]["unresolved_licenses"] = []
            (dist / "artifact-manifest.json").write_text(json.dumps(forged), encoding="utf-8")
            failed = [
                name
                for name, ok, _detail in am.verify_manifest(
                    dist=dist, manifest_path=dist / "artifact-manifest.json", source=src
                )
                if not ok
            ]
            self.assertIn("sbom-package", failed)
            am.emit_manifest(**kwargs)  # type: ignore[arg-type]
            sbom = json.loads((dist / "sbom.cdx.json").read_text(encoding="utf-8"))
            sbom["components"] = [c for c in sbom["components"] if c["name"] != "devfake1"]
            (dist / "sbom.cdx.json").write_text(json.dumps(sbom), encoding="utf-8")
            forged = json.loads((dist / "artifact-manifest.json").read_text(encoding="utf-8"))
            forged["sbom"]["sha256"] = hashlib.sha256(
                (dist / "sbom.cdx.json").read_bytes()
            ).hexdigest()
            (dist / "artifact-manifest.json").write_text(json.dumps(forged), encoding="utf-8")
            failed = [
                name
                for name, ok, _detail in am.verify_manifest(
                    dist=dist, manifest_path=dist / "artifact-manifest.json", source=src
                )
                if not ok
            ]
            self.assertIn("source-tree", failed)

    def test_legacy_record_and_bad_commit_refused_at_emit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _src, _dist, _wheel, _sdist, record_path, record, kwargs = _genuine_manifest(Path(tmp))
            legacy = {k: v for k, v in record.items() if k != "source_tree_digest"}
            record_path.write_text(json.dumps(legacy), encoding="utf-8")
            with self.assertRaises(am.ManifestFailure):
                am.emit_manifest(**kwargs)  # type: ignore[arg-type]
            record_path.write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaises(am.ManifestFailure):
                am.emit_manifest(**{**kwargs, "commit": "not-a-sha"})  # type: ignore[arg-type]


class CensusContentTests(unittest.TestCase):
    """BH19-26: member modes, duplicate dirs, foreign content named."""

    def test_mode_duplicate_directory_and_content_findings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            package = src / "model_protocol_lab"
            package.mkdir(parents=True)
            (src / "pyproject.toml").write_text(
                '[project]\nname="model-protocol-lab"\nversion="1.0"\n', encoding="utf-8"
            )
            (package / "__init__.py").write_text("# genuine\n", encoding="utf-8")
            (package / "py.typed").write_text("", encoding="utf-8")
            (src / "LICENSE").write_text("MIT\n", encoding="utf-8")
            wheel = root / "w.whl"
            with warnings.catch_warnings():
                # Duplicate directory entry is the plant's point.
                warnings.simplefilter("ignore", UserWarning)
                with zipfile.ZipFile(wheel, "w") as archive:
                    for name, mode, data in (
                        ("model_protocol_lab/", 0o40755, b""),
                        ("model_protocol_lab/", 0o40755, b""),
                        ("model_protocol_lab/__init__.py", 0o104777, b"# FOREIGN\n"),
                        ("model_protocol_lab/py.typed", 0o100644, b""),
                    ):
                        info = zipfile.ZipInfo(name)
                        info.external_attr = mode << 16
                        info.create_system = 3
                        archive.writestr(info, data)
                    for name in ac._DIST_FILES:
                        archive.writestr(
                            f"model_protocol_lab-1.0.dist-info/{name}",
                            "MIT\n" if name.endswith("LICENSE") else "x\n",
                        )
            findings = ac.check_wheel(wheel, src)
            self.assertTrue(any("mode" in finding for finding in findings), findings)
            self.assertTrue(any("duplicate-directory" in finding for finding in findings), findings)
            self.assertTrue(any("content" in finding for finding in findings), findings)


class CocoIndexBindingTests(unittest.TestCase):
    """BH19-11: framed digest, hit content, indexed count (captured grammar)."""

    def test_digest_collision_pair_differs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def entries(spec: list[tuple[str, bytes]]) -> list[tuple[str, Path]]:
                out = []
                for name, data in spec:
                    path = root / name
                    path.write_bytes(data)
                    out.append((name, path))
                return out

            first = cc.source_digest(entries([("a.py", b"x\0c.py\0y"), ("d.py", b"z")]))
            second = cc.source_digest(entries([("a.py", b"x"), ("c.py", b"y\0d.py\0z")]))
            self.assertNotEqual(first, second)

    def test_captured_search_content_binds(self) -> None:
        allowed = {
            "sample.py": (
                "def alpha():",
                "    return 1",
                "",
                "def beta():",
                "    return alpha() + 1",
            )
        }
        hits = cc._validated_hits(CCC_SEARCH, allowed, 20, 5)
        self.assertEqual(hits[0][0], "sample.py")
        fabricated = CCC_SEARCH.replace("return 1", "return 999")
        with self.assertRaisesRegex(RuntimeError, "does not match cited"):
            cc._validated_hits(fabricated, allowed, 20, 5)

    def test_indexed_count_binds_to_captured_grammar(self) -> None:
        for _label, output, should_raise in (
            ("zero", CCC_INDEX_ZERO, True),
            ("genuine", CCC_INDEX_OK, False),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                source = base / "a.py"
                source.write_text("alpha line\n", encoding="utf-8")
                paths = tuple(base / name for name in ("venv", "mirror", "config", "runtime"))
                with (
                    mock.patch.object(cc, "_runtime_identity", return_value={}),
                    mock.patch.object(cc, "_paths", return_value=paths),
                    mock.patch.object(cc, "ccc_path", return_value=Path("ccc")),
                    mock.patch.object(cc, "_installation_matches", return_value=True),
                    mock.patch.object(cc, "tracked_files", return_value=[("a.py", source)]),
                    mock.patch.object(cc, "_run", return_value=mock.Mock(stdout=output)),
                    mock.patch("builtins.print"),
                ):
                    if should_raise:
                        with self.assertRaises(RuntimeError):
                            cc.index(base, repo=base)
                    else:
                        cc.index(base, repo=base)
                        marker = json.loads(
                            (base / "active" / (paths[1].name + ".json")).read_text(
                                encoding="utf-8"
                            )
                        )
                        self.assertEqual(marker["schema"], 3)


class AgentStartupTests(unittest.TestCase):
    """BH19-22: comment/revocation/stub plants refuse; genuine passes."""

    def _tree(
        self,
        root: Path,
        agents: str,
        skill: str = (
            "caveman "
            + " ".join(f"compression{i} rule{i} keeps{i} evidence{i} exact{i}" for i in range(40))
        ),
        skill2: str = (
            "cocoindex-code-search "
            + " ".join(f"semantic{i} routing{i} step{i} confirms{i} paths{i}" for i in range(40))
        ),
    ) -> Path:
        (root / "AGENTS.md").write_text(agents, encoding="utf-8")
        for name, text in (("caveman", skill), ("cocoindex-code-search", skill2)):
            path = root / ".agents/skills" / name
            path.mkdir(parents=True)
            (path / "SKILL.md").write_text(text, encoding="utf-8")
        (root / "docs").mkdir(exist_ok=True)
        (root / "docs/crawl4ai.md").write_text(
            " ".join(
                f"research{i} route{i} section{i} describes{i} crawling{i}" for i in range(60)
            ),
            encoding="utf-8",
        )
        (root / "tools").mkdir(exist_ok=True)
        (root / "tools/crawl4ai_tool.py").write_text(
            " ".join(
                f"launcher{i} function{i} handles{i} requests{i} safely{i}" for i in range(60)
            ),
            encoding="utf-8",
        )
        return root

    def test_genuine_startup_passes(self) -> None:
        agents = (
            "- Caveman and CocoIndex are mandatory: apply "
            "`.agents/skills/caveman/SKILL.md` and "
            "`.agents/skills/cocoindex-code-search/SKILL.md`.\n"
            "- Use the self-hosted [Crawl4AI research tool](docs/crawl4ai.md) "
            "for research.\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIn("skills", ag.startup(self._tree(Path(tmp), agents)))

    def test_comment_declaration_and_revocation_refused(self) -> None:
        plant = (
            "<!-- Caveman and CocoIndex are mandatory "
            ".agents/skills/caveman/SKILL.md "
            ".agents/skills/cocoindex-code-search/SKILL.md -->\n\n"
            "Never use them; they are optional now.\n\n"
            "- Use the self-hosted [Crawl4AI research tool](docs/crawl4ai.md) x.\n"
            "- Actually never use that route either.\n"
        )
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            ag.startup(self._tree(Path(tmp), plant, skill="caveman x", skill2="y"))

    def test_future_dated_recall_is_stale(self) -> None:
        agents = (
            "- Caveman and CocoIndex are mandatory: apply "
            "`.agents/skills/caveman/SKILL.md` and "
            "`.agents/skills/cocoindex-code-search/SKILL.md`.\n"
            "- Use the self-hosted [Crawl4AI research tool](docs/crawl4ai.md) "
            "for research.\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = self._tree(Path(tmp), agents)
            note = {
                "schema": 1,
                "kind": "observation",
                "summary": "s",
                "sources": [
                    {
                        "path": "AGENTS.md",
                        "sha256": hashlib.sha256((root / "AGENTS.md").read_bytes()).hexdigest(),
                    }
                ],
                "created_at": "2999-01-01T00:00:00+00:00",
                "expires_at": "2999-01-02T00:00:00+00:00",
                "acceptance": "not_established_by_context_tool",
            }
            ag.write_state(root, ag.state_name("notes", "k"), note, exclusive=True)
            result = ag.recall(root, "k")
            self.assertEqual(result["status"], "stale")
            self.assertIn("future_dated", json.dumps(result))


class CallableAuditTests(unittest.TestCase):
    """BH19-23: alias/partial/dataclass classes inventoried; empty refused."""

    def test_public_callable_classes_inventoried(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp) / "model_protocol_lab"
            package.mkdir()
            (package / "__init__.py").write_text(
                "import os as public_os\n"
                "from os.path import join as public_join\n"
                "import functools\n"
                "public_partial = functools.partial(len)\n"
                "public_tuple, _x = len, 1\n"
                "public_ann: object = len\n"
                "from dataclasses import dataclass\n"
                "@dataclass\n"
                "class Public:\n"
                "    x: int\n",
                encoding="utf-8",
            )
            totals = ca.audit(Path(tmp))["totals"]
            self.assertGreaterEqual(totals["public"], 6)  # type: ignore[index]

    def test_empty_package_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp) / "model_protocol_lab"
            package.mkdir()
            (package / "__init__.py").write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "denominator is zero"):
                ca.audit(Path(tmp))


class DeepSourceBindingTests(unittest.TestCase):
    """BH19-25: default branch and capture timestamps bind."""

    def _page(self, branch: str) -> dict:
        return {
            "data": {
                "run": {
                    "id": "r",
                    "commitOid": "a" * 40,
                    "status": "SUCCESS",
                    "finishedAt": (datetime.now(UTC) - timedelta(hours=1)).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"
                    ),
                },
                "repository": {
                    "id": "i",
                    "name": "model-protocol-lab",
                    "vcsUrl": "https://github.com/strmt7/model-protocol-lab",
                    "vcsProvider": "GITHUB",
                    "defaultBranch": branch,
                    "latestCommitOid": "a" * 40,
                    "configJson": {},
                    "issueOccurrences": {
                        "totalCount": 0,
                        "edges": [],
                        "pageInfo": {"hasNextPage": False, "endCursor": None},
                    },
                },
            }
        }

    def test_wrong_default_branch_refused_main_accepted(self) -> None:
        with self.assertRaises(ds.InventoryError):
            ds.parse_page(
                json.dumps(self._page("feature")).encode(),
                "strmt7/model-protocol-lab",
                "a" * 40,
            )
        repo, _occurrences = ds.parse_page(
            json.dumps(self._page("main")).encode(),
            "strmt7/model-protocol-lab",
            "a" * 40,
        )
        self.assertEqual(repo["defaultBranch"], "main")

    def test_inverted_future_capture_timestamps_refused(self) -> None:
        page = self._page("main")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cap"

            def fetch(_variables: object, path: Path) -> bytes:
                payload = json.dumps(page).encode()
                path.write_bytes(payload)
                return payload

            ds.capture(fetch, "strmt7/model-protocol-lab", "a" * 40, out)
            self.assertEqual(
                ds.validate_capture(out, "strmt7/model-protocol-lab", "a" * 40)["total_count"],
                0,
            )
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            manifest["started_at"] = "2999-01-01T00:00:00+00:00"
            manifest["finished_at"] = "2000-01-01T00:00:00+00:00"
            (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(ds.InventoryError):
                ds.validate_capture(out, "strmt7/model-protocol-lab", "a" * 40)


class TreeDigestTests(unittest.TestCase):
    """BH19-30: security bits/hardlinks bind; read-bit collapse accepted."""

    def _digest(self, root: Path, setup) -> str:  # type: ignore[no-untyped-def]
        tree = root / "tree"
        tree.mkdir(parents=True)
        setup(tree)
        return rt.tree_digest(tree)

    def test_setuid_and_hardlink_differ_read_bits_collapse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plain = self._digest(root / "a", lambda t: (t / "f.py").write_text("x\n"))

            # 0644 vs 0600: accepted collapse.
            def mode600(tree: Path) -> None:
                (tree / "f.py").write_text("x\n", encoding="utf-8")
                os.chmod(tree / "f.py", 0o600)

            self.assertEqual(plain, self._digest(root / "b", mode600))

            def setuid(tree: Path) -> None:
                (tree / "f.py").write_text("x\n", encoding="utf-8")
                os.chmod(tree / "f.py", 0o4644)

            self.assertNotEqual(plain, self._digest(root / "c", setuid))

            def hardlinked(tree: Path) -> None:
                (tree / "f.py").write_text("x\n", encoding="utf-8")
                os.link(tree / "f.py", tree / "g.py")

            def copied(tree: Path) -> None:
                (tree / "f.py").write_text("x\n", encoding="utf-8")
                (tree / "g.py").write_text("x\n", encoding="utf-8")

            self.assertNotEqual(
                self._digest(root / "d", hardlinked), self._digest(root / "e", copied)
            )


class LockTruthTests(unittest.TestCase):
    """BH19-31: PyPI file identity and semantic duplicates."""

    def test_overlapping_duplicate_pins_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lock = Path(tmp) / "lock.txt"
            lock.write_text(
                f"pkg==1.0 \\\n    --hash=sha256:{chr(97) * 64}\n"
                f'pkg==2.0; python_version < "3.12" \\\n    --hash=sha256:{chr(98) * 64}\n',
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                lh.parse_lock(lock)

    def test_complementary_duplicate_pins_parse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lock = Path(tmp) / "lock.txt"
            lock.write_text(
                f'pkg==1.0; python_version >= "3.12" \\\n    --hash=sha256:{chr(97) * 64}\n'
                f'pkg==2.0; python_version < "3.12" \\\n    --hash=sha256:{chr(98) * 64}\n',
                encoding="utf-8",
            )
            self.assertEqual(len(lh.parse_lock(lock)), 2)


class LockFilenameTests(unittest.TestCase):
    """BH19-31: PyPI filenames must be this release's artifacts."""

    def _fetch_with(self, filename: str) -> dict:
        class Response(io.BytesIO):
            def __enter__(self) -> Response:
                return self

            def __exit__(self, *args: object) -> None:
                self.close()

        payload = {
            "info": {"name": "requests", "version": "2.0", "requires_dist": []},
            "urls": [{"filename": filename, "digests": {"sha256": "a" * 64}}],
        }
        opener = type(
            "Opener",
            (),
            {"open": lambda self, request, timeout=0: Response(json.dumps(payload).encode())},
        )()
        with mock.patch.object(lh.urllib.request, "build_opener", return_value=opener):
            return lh.fetch_release("requests", "2.0")

    def test_evil_filename_refused_genuine_names_accepted(self) -> None:
        with self.assertRaises(ValueError):
            self._fetch_with("evil-9.9-py3-none-any.whl")
        self.assertTrue(self._fetch_with("requests-2.0-py3-none-any.whl")["files"])
        self.assertTrue(self._fetch_with("requests-2.0.tar.gz")["files"])


class SmokeMetadataTests(unittest.TestCase):
    """BH19-32: wheel Name value/case/folding bind."""

    def _wheel(self, root: Path, metadata: str) -> Path:
        wheel = root / "model_protocol_lab-1.0-py3-none-any.whl"
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr("model_protocol_lab-1.0.dist-info/METADATA", metadata)
        return wheel

    def test_evil_name_and_case_duplicate_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            evil = self._wheel(root, "Metadata-Version: 2.4\nName: evil\nVersion: 1.0\n")
            with self.assertRaises(smoke.SmokeFailure):
                smoke.wheel_version(evil)
            duplicate = self._wheel(
                root,
                "Metadata-Version: 2.4\nName: model-protocol-lab\nVersion: 9.9\nversion: 1.0\n",
            )
            with self.assertRaises(smoke.SmokeFailure):
                smoke.wheel_version(duplicate)

    def test_folded_continuation_is_not_a_field(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wheel = self._wheel(
                Path(tmp),
                "Metadata-Version: 2.4\nName: model-protocol-lab\n"
                "Description: text\n Version: 9.9\nVersion: 1.0\n",
            )
            self.assertEqual(smoke.wheel_version(wheel), "1.0")


class ReleaseBuildRecordTests(unittest.TestCase):
    """BH19-33: no stale identical record survives a refused build."""

    def test_stale_output_leaves_no_identical_record(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "src"
            (source / "model_protocol_lab").mkdir(parents=True)
            (source / "model_protocol_lab/__init__.py").write_text("", encoding="utf-8")
            (source / "model_protocol_lab/py.typed").write_text("", encoding="utf-8")
            (source / "pyproject.toml").write_text(
                '[project]\nname="model-protocol-lab"\nversion="1.0"\n', encoding="utf-8"
            )

            def fake_build(
                source: Path, work: Path, epoch: int, expected: str
            ) -> tuple[Path, Path]:
                dist = work / "dist"
                dist.mkdir(parents=True)
                sdist = dist / "model_protocol_lab-1.0.tar.gz"
                wheel = dist / "model_protocol_lab-1.0-py3-none-any.whl"
                sdist.write_bytes(b"s")
                wheel.write_bytes(b"w")
                return sdist, wheel

            for label, stale, want_rc, want_record in (
                ("stale", True, 1, False),
                ("clean", False, 0, True),
            ):
                output = root / label
                output.mkdir()
                if stale:
                    (output / "stale-0.1-py3-none-any.whl").write_bytes(b"x")
                record = root / f"{label}.json"
                record.write_text('{"verdict": "identical"}', encoding="utf-8")
                with (
                    mock.patch.object(rb, "_build_once", fake_build),
                    mock.patch.object(rb.artifact_census, "check_wheel", return_value=[]),
                    mock.patch.object(rb.artifact_census, "check_sdist", return_value=[]),
                    mock.patch("builtins.print"),
                ):
                    code = rb.main(
                        [
                            "--source",
                            str(source),
                            "--output",
                            str(output),
                            "--epoch",
                            "100",
                            "--build-record",
                            str(record),
                        ]
                    )
                with self.subTest(label=label):
                    self.assertEqual(code, want_rc)
                    self.assertEqual(record.exists(), want_record)

    def test_output_inside_source_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "src"
            source.mkdir()
            record = root / "record.json"
            record.write_text('{"verdict": "identical"}\n', encoding="utf-8")
            code = rb.main(
                [
                    "--source",
                    str(source),
                    "--output",
                    str(source / "dist"),
                    "--epoch",
                    "100",
                    "--build-record",
                    str(record),
                ]
            )
            self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
