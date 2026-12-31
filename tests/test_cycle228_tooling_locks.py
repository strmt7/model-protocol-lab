"""Cycle 228 — tooling locks: complete hash-pinned closures, closed files.

Pins for security-audit-2 findings B-01/B-03/B-04/B-06/B-07:

* Every file in tools/requirements/ is a complete hash-pinned
  closure: each requirement entry carries at least one --hash, so
  --require-hashes installs verify every artifact (B-01, B-03).
* The crawl4ai and cocoindex locks cover their full transitive
  closures, including the marker-gated lines a Linux resolution
  never sees (Windows colorama/pywin32, the Requires-Python split
  pairs), and both tool wrappers install with --require-hashes.
* The four pre-existing locks are closed on every target the audit
  swept: build.txt's Python < 3.12 lines, the Windows colorama
  lines in dev.txt/dev-hf.txt/audit.txt, and audit.txt's own pip
  pin, which makes it standalone-closed (B-04).
* pylock.toml declares the single environment its wheels target,
  and the stale "CI installs the latest tools" mechanism text is
  gone from the lock header and the repo's agent instructions
  (B-06, B-07).
* The Chromium revision Playwright installs is read from the
  hash-verified wheel's browsers.json (the browser archive itself
  carries no upstream hash; see docs/crawl4ai.md).
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from tests._test_conventions import nonempty_glob
from tools import crawl4ai_tool as crawl_tool

REPO_ROOT = Path(__file__).resolve().parent.parent
REQ_DIR = REPO_ROOT / "tools" / "requirements"


_HASH_LINE_RE = re.compile(r"--hash=sha256:[0-9a-f]{64}( \\)?")


def _entries(path: Path) -> list[tuple[str, list[str]]]:
    """Parse a requirements file into (requirement line, hash lines).

    One hash grammar across every lock parser (BH17-37): a line
    carrying ``--hash=`` must be exactly a hash line, or a pin
    line whose every ``--hash=`` token fullmatches
    ``sha256:<64 hex>`` -- trailing junk (the smuggled
    ``--extra-index-url`` shape) is an assertion error here just
    as it is a ValueError in ``parse_lock``.
    """
    entries: list[tuple[str, list[str]]] = []
    current: tuple[str, list[str]] | None = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if _HASH_LINE_RE.fullmatch(line):
            assert current is not None, f"hash line before any entry in {path}"
            current[1].append(line)
        elif "--hash=" in line:
            requirement, *tokens = line.split("--hash=")
            assert requirement.strip() and all(
                re.fullmatch(r"sha256:[0-9a-f]{64}( \\)?", token.strip()) for token in tokens
            ), f"malformed hash token in {path}: {line!r}"
            current = (requirement.strip().rstrip(" \\"), [f"--hash={t.strip()}" for t in tokens])
            entries.append(current)
        else:
            current = (line.rstrip(" \\"), [])
            entries.append(current)
    return entries


def _entry(entries: list[tuple[str, list[str]]], name: str) -> list[tuple[str, list[str]]]:
    """Return the entries whose requirement names the given package."""
    canonical = r"[-_.]+".join(re.escape(part) for part in re.split(r"[-_.]+", name))
    pattern = re.compile(rf"^{canonical}==", re.IGNORECASE)
    return [entry for entry in entries if pattern.match(entry[0])]


class TestEveryLockIsFullyHashed(unittest.TestCase):
    """B-01/B-03: no requirement entry anywhere ships without hashes."""

    def test_all_requirement_files_fully_hashed(self) -> None:
        """Purpose: Keep --require-hashes meaningful in every lock
        Inputs: tools/requirements/*.txt
        Outputs: Every entry carries at least one --hash line.
        """
        files = sorted(nonempty_glob(REQ_DIR, "*.txt"))
        self.assertGreaterEqual(len(files), 8)
        for path in files:
            entries = _entries(path)
            self.assertTrue(entries, f"{path.name} parsed to no entries")
            for requirement, hashes in entries:
                self.assertTrue(hashes, f"{path.name}: entry without hashes: {requirement}")


class TestCrawl4aiLock(unittest.TestCase):
    """B-01: the crawl4ai lock is the full closure, honestly framed."""

    def setUp(self) -> None:
        """Load the crawl4ai lock entries."""
        self.entries = _entries(REQ_DIR / "crawl4ai.txt")

    def test_top_level_pins_present(self) -> None:
        """Purpose: Pin the reviewed top-level packages
        Inputs: Lock entries
        Outputs: Crawl4AI 0.9.5 and Playwright 1.66.1 entries.
        """
        self.assertEqual(len(_entry(self.entries, "Crawl4AI")), 1)
        self.assertEqual(_entry(self.entries, "Crawl4AI")[0][0].lower(), "crawl4ai==0.9.5")
        self.assertEqual(len(_entry(self.entries, "playwright")), 1)
        self.assertEqual(_entry(self.entries, "playwright")[0][0], "playwright==1.66.1")
        self.assertEqual(len(_entry(self.entries, "playwright")[0][1]), 9)
        # The closure is far larger than the two top-level packages.
        self.assertGreater(len(self.entries), 90)

    def test_requires_python_split_pairs(self) -> None:
        """Purpose: Pin the 3.11 vs 3.12+ split shape
        Inputs: Lock entries
        Outputs: numpy carries both marker-split lines.
        """
        numpy = _entry(self.entries, "numpy")
        self.assertEqual(len(numpy), 2)
        markers = {entry[0].split(";", 1)[1].strip() for entry in numpy}
        self.assertEqual(markers, {'python_version >= "3.12"', 'python_version < "3.12"'})

    def test_windows_colorama_line(self) -> None:
        """Purpose: Pin the foreign-marker line a Linux run never sees
        Inputs: Lock entries
        Outputs: colorama with tqdm's platform_system marker.
        """
        colorama = _entry(self.entries, "colorama")
        self.assertEqual(len(colorama), 1)
        self.assertIn('platform_system == "Windows"', colorama[0][0])


class TestCocoindexLock(unittest.TestCase):
    """B-03: the cocoindex lock exists and is the full closure."""

    def setUp(self) -> None:
        """Load the cocoindex lock entries."""
        self.entries = _entries(REQ_DIR / "cocoindex.txt")

    def test_top_level_pin_and_closure(self) -> None:
        """Purpose: Pin the reviewed CLI and its closure size
        Inputs: Lock entries
        Outputs: cocoindex-code 0.2.44 plus a full transitive closure.
        """
        code = _entry(self.entries, "cocoindex-code")
        self.assertEqual(len(code), 1)
        self.assertEqual(code[0][0], "cocoindex-code==0.2.44")
        self.assertEqual(
            _entry(self.entries, "sentence-transformers")[0][0], "sentence-transformers==6.3.0"
        )
        self.assertGreater(len(self.entries), 120)

    def test_windows_lines(self) -> None:
        """Purpose: Pin the win32-only lines with their parents' markers
        Inputs: Lock entries
        Outputs: pywin32 (mcp) and colorama (typer) marker lines.
        """
        pywin32 = _entry(self.entries, "pywin32")
        self.assertEqual(len(pywin32), 1)
        self.assertIn('sys_platform == "win32"', pywin32[0][0])
        colorama = _entry(self.entries, "colorama")
        self.assertEqual(len(colorama), 1)
        self.assertIn('platform_system == "Windows"', colorama[0][0])


def _stub_venv_create(directory: Path) -> None:
    """Create only the interpreter path for tests with a stubbed child runner."""
    python = directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python.parent.mkdir(parents=True, exist_ok=True)
    python.touch()


class TestWrapperHashEnforcement(unittest.TestCase):
    """B-01/B-03: both wrappers install from their locks with hashes."""

    def test_crawl4ai_check_lock_enforces_hashes(self) -> None:
        """Purpose: Bind check-lock to --require-hashes
        Inputs: Stubbed child runner
        Outputs: The dry-run argv carries the flag before -r.
        """
        calls: list[list[str]] = []
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(crawl_tool.venv, "EnvBuilder") as builder,
            patch.object(crawl_tool, "_run", lambda args, env, timeout=0: calls.append(args)),
        ):
            builder.return_value.create.side_effect = _stub_venv_create
            crawl_tool.check_lock(Path(temp))
            builder.assert_called_once_with(with_pip=True)
            builder.return_value.create.assert_called_once()
            created = Path(builder.return_value.create.call_args.args[0])
            self.assertEqual(created.parent, Path(temp))
        self.assertEqual(len(calls), 1)
        argv = calls[0]
        self.assertIn("--require-hashes", argv)
        self.assertIn("--dry-run", argv)
        self.assertIn("--ignore-installed", argv)
        self.assertEqual(argv[-2:], ["-r", str(crawl_tool.LOCK)])

    def test_crawl4ai_install_enforces_hashes_and_records_revisions(self) -> None:
        """Use the lock hashes and record both installed browser revisions."""
        calls: list[list[str]] = []
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            for name in ("chromium-1234", "chromium_headless_shell-1235", "ffmpeg-1011"):
                (home / "browsers" / name).mkdir(parents=True)
                # BH25-31: empty revision dirs are not presence.
                (home / "browsers" / name / "payload").write_bytes(b"x" * (512 * 1024))  # BH26-28
            directory, expected_python, _identity = crawl_tool.environment_paths(home)
            with (
                patch.object(crawl_tool.venv, "EnvBuilder") as builder,
                patch.object(crawl_tool, "_run", lambda args, env, timeout=0: calls.append(args)),
                patch.object(crawl_tool, "verify_versions", lambda python, env: None),
                patch.object(
                    crawl_tool, "_pinned_chromium_revisions", return_value=("1234", "1235", "1011")
                ),
            ):
                builder.return_value.create.side_effect = _stub_venv_create
                python = crawl_tool.install(home)
                builder.assert_called_once_with(with_pip=True)
                builder.return_value.create.assert_called_once_with(directory)
                self.assertEqual(python, expected_python)
            receipt = json.loads(
                (python.parent.parent / "install-receipt.json").read_text(encoding="utf-8")
            )
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[1][-2:], ["pip", "check"])
        self.assertEqual(calls[2][-3:], ["playwright", "install", "chromium"])
        self.assertIn("--require-hashes", calls[0])
        self.assertEqual(calls[0][-2:], ["-r", str(crawl_tool.LOCK)])
        self.assertEqual(receipt["chromium_revision"], "1234")
        self.assertEqual(receipt["chromium_headless_shell_revision"], "1235")

    def test_cocoindex_wrapper_installs_from_lock_with_hashes(self) -> None:
        """Purpose: Bind both cocoindex install paths to the lock
        Inputs: Wrapper source
        Outputs: uv and pip argv both carry --require-hashes -r LOCK.
        """
        source = (REPO_ROOT / "tools" / "cocoindex_agent_search.py").read_text(encoding="utf-8")
        self.assertIn('LOCK = ROOT / "tools" / "requirements" / "cocoindex.txt"', source)
        self.assertEqual(source.count('"--require-hashes"'), 2)
        self.assertNotIn("cocoindex-code[full]==", source)


class TestChromiumRevisionParsing(unittest.TestCase):
    """B-01: the revision comes from browsers.json, never a guess."""

    def test_reads_requested_chromium_revision(self) -> None:
        """Distinguish the Chromium and Chromium headless shell manifest entries."""
        payload = json.dumps(
            {
                "browsers": [
                    {"name": "chromium-headless-shell", "revision": "9999"},
                    {"name": "chromium", "revision": "1200"},
                    {"name": "firefox", "revision": "1500"},
                ]
            }
        )
        self.assertEqual(crawl_tool._chromium_revision(payload), "1200")
        self.assertEqual(crawl_tool._chromium_revision(payload, "chromium-headless-shell"), "9999")

    def test_missing_or_nonnumeric_revision_fails(self) -> None:
        """Purpose: Fail closed when no revision is pinned
        Inputs: browsers.json without a usable chromium revision
        Outputs: RuntimeError.
        """
        with self.assertRaises(RuntimeError):
            crawl_tool._chromium_revision(json.dumps({"browsers": []}))
        with self.assertRaises(RuntimeError):
            crawl_tool._chromium_revision(
                json.dumps({"browsers": [{"name": "chromium", "revision": "tip"}]})
            )


class TestClosedPreexistingLocks(unittest.TestCase):
    """B-04: the four older locks are closed on the swept targets."""

    def test_build_lock_python_below_312_lines(self) -> None:
        """Purpose: Pin build.txt's hand-added < 3.12 closure
        Inputs: build.txt entries
        Outputs: backports.tarfile, importlib_metadata, zipp lines.
        """
        entries = _entries(REQ_DIR / "build.txt")
        for name in ("backports.tarfile", "importlib_metadata", "zipp"):
            found = _entry(entries, name)
            self.assertEqual(len(found), 1, name)
            self.assertIn('python_version < "3.12"', found[0][0], name)

    def test_windows_colorama_lines(self) -> None:
        """Purpose: Pin each file's colorama line with its parent's marker
        Inputs: dev.txt, dev-hf.txt, audit.txt entries
        Outputs: One colorama line each, markers as swept.
        """
        expectations = {
            "dev.txt": 'sys_platform == "win32"',
            "dev-hf.txt": 'platform_system == "Windows"',
            "audit.txt": 'platform_system == "Windows"',
        }
        for filename, marker in expectations.items():
            found = _entry(_entries(REQ_DIR / filename), "colorama")
            self.assertEqual(len(found), 1, filename)
            self.assertIn(marker, found[0][0], filename)

    def test_audit_lock_pins_pip_like_pip_txt(self) -> None:
        """Purpose: Make audit.txt standalone-closed via its own pip pin
        Inputs: audit.txt and pip.txt entries
        Outputs: Same pip version and the same hash set in both.
        """
        audit_pip = _entry(_entries(REQ_DIR / "audit.txt"), "pip")
        self.assertEqual(len(audit_pip), 1)
        own_pip = _entry(_entries(REQ_DIR / "pip.txt"), "pip")
        self.assertEqual(len(own_pip), 1)
        self.assertEqual(audit_pip[0][0], own_pip[0][0])
        self.assertEqual(set(audit_pip[0][1]), set(own_pip[0][1]))


class TestPlatformMarkerLines(unittest.TestCase):
    """RR-07: hand-maintained platform gates a Linux resolution flattens."""

    _CUDA_CLUSTER = {
        "cuda-bindings": "13.5.1",
        "cuda-toolkit": "13.2.2",
        "nvidia-cublas": "13.4.3.11",
        "nvidia-cuda-cccl": "13.3.5.0.6",
        "nvidia-cuda-cupti": "13.2.86",
        "nvidia-cuda-nvrtc": "13.2.86",
        "nvidia-cuda-runtime": "13.2.86",
        "nvidia-cudnn-cu13": "9.28.1.4",
        "nvidia-cufft": "12.2.0.57",
        "nvidia-cufile": "1.17.1.22",
        "nvidia-cusolver": "12.2.0.11",
        "nvidia-cusparse": "12.7.10.12",
        "nvidia-cusparselt-cu13": "0.8.1.post1",
        "nvidia-nccl-cu13": "2.32.3",
        "nvidia-nvjitlink": "13.5.79",
        "nvidia-nvshmem-cu13": "3.8.0",
        "nvidia-nvtx": "13.2.86",
        "triton": "3.9.0",
    }

    @staticmethod
    def _names_with_marker(entries: list[tuple[str, list[str]]], marker: str) -> set[str]:
        """Return package names whose requirement line carries marker."""
        return {
            requirement.split("==", 1)[0].strip().lower()
            for requirement, _hashes in entries
            if marker in requirement
        }

    def test_torch_cuda_cluster_linux_marker_lines(self) -> None:
        """Purpose: Pin every torch CUDA cluster line to upstream's Linux gate
        Inputs: dev-hf.txt and cocoindex.txt entries
        Outputs: Each named pin appears once at its pinned version with
            ``platform_system == "Linux"``.
        """
        marker = 'platform_system == "Linux"'
        for filename in ("dev-hf.txt", "cocoindex.txt"):
            entries = _entries(REQ_DIR / filename)
            for name, version in self._CUDA_CLUSTER.items():
                found = _entry(entries, name)
                self.assertEqual(len(found), 1, f"{filename}: {name}")
                self.assertIn(f"=={version}; {marker}", found[0][0], f"{filename}: {name}")

    def test_linux_marker_sets_are_exact(self) -> None:
        """Purpose: Prevent regeneration from dropping or over-applying gates
        Inputs: dev-hf.txt, cocoindex.txt and fuzz.txt entries
        Outputs: The Linux-gated name sets are exactly the torch CUDA
            cluster in the two torch locks and exactly atheris in fuzz.txt;
            pure cuda-pathfinder remains unmarked.
        """
        cluster_marker = 'platform_system == "Linux"'
        for filename in ("dev-hf.txt", "cocoindex.txt"):
            entries = _entries(REQ_DIR / filename)
            self.assertEqual(
                self._names_with_marker(entries, cluster_marker),
                set(self._CUDA_CLUSTER),
                filename,
            )
            pathfinder = _entry(entries, "cuda-pathfinder")
            self.assertEqual(len(pathfinder), 1, filename)
            self.assertNotIn(";", pathfinder[0][0], filename)
        fuzz_entries = _entries(REQ_DIR / "fuzz.txt")
        self.assertEqual(
            self._names_with_marker(fuzz_entries, 'sys_platform == "linux"'),
            {"atheris"},
        )
        atheris = _entry(fuzz_entries, "atheris")
        self.assertEqual(len(atheris), 1)
        self.assertIn('==3.1.0; sys_platform == "linux"', atheris[0][0])

    def test_platform_marker_headers_document_hand_maintenance(self) -> None:
        """Purpose: Keep the regeneration instruction attached to the gates
        Inputs: Header comment blocks in dev-hf.txt, cocoindex.txt, fuzz.txt
        Outputs: Each header names its platform marker and states that the
            lines are maintained by hand.
        """
        expectations = {
            "dev-hf.txt": 'platform_system == "Linux"',
            "cocoindex.txt": 'platform_system == "Linux"',
            "fuzz.txt": 'sys_platform == "linux"',
        }
        for filename, marker in expectations.items():
            lines = (REQ_DIR / filename).read_text(encoding="utf-8").splitlines()
            header_lines = []
            for line in lines:
                if line.startswith("#") or not line.strip():
                    header_lines.append(line)
                else:
                    break
            header = "\n".join(header_lines)
            self.assertIn(marker, header, filename)
            self.assertIn("maintained by hand", header, filename)


class TestPylockEnvironmentAndMechanismText(unittest.TestCase):
    """B-06/B-07: the PEP 751 lock declares its target; text is true."""

    def test_pylock_declares_single_environment(self) -> None:
        """Purpose: Pin the lock's PEP 751 environment fields
        Inputs: pylock.toml
        Outputs: requires-python and environments name CPython 3.12/Linux.
        """
        data = tomllib.loads((REPO_ROOT / "pylock.toml").read_text(encoding="utf-8"))
        self.assertEqual(data["requires-python"], "==3.12.*")
        environments = data["environments"]
        self.assertEqual(len(environments), 1)
        self.assertIn('python_version == "3.12"', environments[0])
        self.assertIn('sys_platform == "linux"', environments[0])

    def test_developer_locks_share_contributor_versions_and_hashes(self) -> None:
        """Keep the entire PEP 751 roster aligned with both CI developer closures."""
        lock = tomllib.loads((REPO_ROOT / "pylock.toml").read_text(encoding="utf-8"))
        ci_locks = {
            filename: _entries(REQ_DIR / filename) for filename in ("dev.txt", "dev-hf.txt")
        }
        for package in lock["packages"]:
            name, version = package["name"], package["version"]
            (wheel,) = package["wheels"]
            wheel_version = wheel["name"].split("-")[1]
            self.assertEqual(wheel_version, version, name)
            digest = wheel["hashes"]["sha256"]
            lock_hashes = []
            for filename, entries in ci_locks.items():
                ((requirement, hashes),) = _entry(entries, name)
                self.assertEqual(requirement.rsplit("==", 1)[1], version, (filename, name))
                digests = {
                    line.removesuffix(" \\").removeprefix("--hash=sha256:") for line in hashes
                }
                self.assertIn(digest, digests, (filename, name))
                lock_hashes.append(digests)
            self.assertEqual(lock_hashes[0], lock_hashes[1], name)
        (ruff,) = (package for package in lock["packages"] if package["name"] == "ruff")
        version = ruff["version"]
        project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertIn(f"ruff>={version}", project["project"]["optional-dependencies"]["dev"])
        hooks = (REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
        self.assertIn(f"rev: v{version}", hooks)
        licenses = (REPO_ROOT / "docs/licenses/DEPENDENCIES.md").read_text(encoding="utf-8")
        self.assertIn(f"| ruff | {version} | MIT |", licenses)
        dev_inventory = licenses.split("## Development set", 1)[1].split("\n## ", 1)[0]
        rows = dict(re.findall(r"^\| ([\w.-]+) \| ([\d][\w.-]*) \|", dev_inventory, re.MULTILINE))
        self.assertEqual(
            rows, {package["name"]: package["version"] for package in lock["packages"]}
        )
        # The roster alignment is bidirectional (BH16-38): a
        # dev-lock package absent from pylock breaks the claimed
        # alignment just as surely as a pylock package missing
        # from the locks.
        from packaging.utils import canonicalize_name

        pylock_names = {canonicalize_name(package["name"]) for package in lock["packages"]}
        # pylock declares the single CPython 3.12/Linux
        # environment, so marker-gated foreign-platform lines
        # (the hand-maintained Windows colorama) sit outside its
        # roster by design; every unmarked dev pin must be in it.
        dev_names = {
            canonicalize_name(requirement.split("==", 1)[0].strip())
            for requirement, _hashes in ci_locks["dev.txt"]
            if ";" not in requirement
        }
        self.assertEqual(dev_names, pylock_names, "dev.txt roster != pylock roster")

    def test_no_latest_tools_claim_remains(self) -> None:
        """Purpose: Keep the corrected mechanism text from regressing
        Inputs: pylock.toml header and repo AGENTS.md
        Outputs: Neither claims CI installs the latest ruff/bandit.
        """
        pylock = (REPO_ROOT / "pylock.toml").read_text(encoding="utf-8")
        self.assertNotIn("deliberately installs the\n# latest", pylock)
        agents = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
        self.assertNotIn("latest bandit", agents)
        self.assertIn("tools/requirements/audit.txt", agents)


def _truth_releases() -> dict:
    """Load the recorded PyPI truth manifest's release records."""
    from tools.lock_hash_truth import load_manifest

    return load_manifest(REQ_DIR / "hash_truth.json")["releases"]


_VERSION_LITERAL_RE = re.compile(
    r"""python_(?:full_)?version\s*(?:==|!=|>=|<=|>|<|~=)\s*["'](\d+)\.(\d+)(?:\.(\d+))?"""
)


def _target_environments(extra_markers: list[str] | None = None) -> list[dict]:
    """Marker environments for the swept target matrix.

    Patch points are derived from the markers under sweep
    (BH17-39): a grid fixed at ``.0`` cannot see a patch-level
    overlap such as ``>=3.12.1`` against ``<3.13``, which
    collides at 3.12.1 while both branches look disjoint at
    3.12.0. Every ``python_version``/``python_full_version``
    literal in the lock pin markers, the recorded
    Requires-Dist markers, and ``extra_markers`` contributes
    its patch point and neighbours; each matrix minor also
    samples patches 0 and 39.
    """
    from packaging.markers import default_environment

    from tools.lock_hash_truth import LOCK_FILES, parse_lock

    markers = list(extra_markers or [])
    for path in LOCK_FILES:
        markers.extend(pin["marker"] for pin in parse_lock(path) if pin["marker"])
    for record in _truth_releases().values():
        markers.extend(dep["marker"] for dep in record["requires_dist"] if dep["marker"])
    patches: dict[str, set[int]] = {minor: {0, 39} for minor in ("3.11", "3.12", "3.13")}
    for marker in markers:
        for major, minor, patch_text in _VERSION_LITERAL_RE.findall(marker):
            line = f"{major}.{minor}"
            if line not in patches:
                continue
            point = int(patch_text) if patch_text else 0
            patches[line].update({max(point - 1, 0), point, point + 1})
    envs = []
    for python_version in ("3.11", "3.12", "3.13"):
        for patch_point in sorted(patches[python_version]):
            for sys_platform, platform_system, os_name in (
                ("linux", "Linux", "posix"),
                ("win32", "Windows", "nt"),
                ("darwin", "Darwin", "posix"),
            ):
                env = default_environment()
                env.update(
                    {
                        "python_version": python_version,
                        "python_full_version": f"{python_version}.{patch_point}",
                        "sys_platform": sys_platform,
                        "platform_system": platform_system,
                        "os_name": os_name,
                        "extra": "",
                    }
                )
                envs.append(env)
    return envs


class TestRecordedHashTruth(unittest.TestCase):
    """BH16-3: lock hashes equal the recorded PyPI truth, exactly.

    The December 2025 playwright shape (new version line,
    previous release's hashes) satisfies every count and
    cross-file check; only a truth source catches it. The
    manifest is that source, recorded by tools/lock_hash_truth.py
    from PyPI at landing time.
    """

    def test_every_pin_matches_recorded_truth(self) -> None:
        """Purpose: Bind every lock hash set to its PyPI release
        Inputs: All locks plus hash_truth.json
        Outputs: Exact set equality per pin.
        """
        from tools.lock_hash_truth import LOCK_FILES, parse_lock

        truth = _truth_releases()
        for path in LOCK_FILES:
            for pin in parse_lock(path):
                key = f"{pin['name']}=={pin['version']}"
                self.assertIn(key, truth, f"{path.name}: {key} not in recorded truth")
                self.assertEqual(
                    sorted(pin["hashes"]),
                    sorted(set(truth[key]["files"].values())),
                    f"{path.name}: {key} hashes != recorded PyPI digest set",
                )


class TestClosureAndMarkerSweeps(unittest.TestCase):
    """BH16-8/9: closure completeness and marker truth, swept.

    Count floors let 8-9 entries vanish silently; these sweeps
    recompute the closure from the recorded Requires-Dist
    metadata: every dependency a parent declares for a swept
    target environment must be pinned in the same lock at a
    version the parent's specifier admits, every pin's
    Requires-Python must admit the matrix interpreters its
    marker selects, and split branches must not overlap.
    """

    def _requested_extras(
        self, pins: list[dict], truth: dict, envs: list[dict]
    ) -> dict[str, set[str]]:
        """Extras each package is requested with, to a fixpoint.

        Extras propagate only through dependencies whose marker
        actually applies under the extras requested so far: a
        self-referential ``pkg[dev]`` chain must not activate
        ``pkg[cov]`` when nobody requested ``dev``.
        """
        from packaging.markers import Marker

        requested: dict[str, set[str]] = {}
        for pin in pins:
            requested.setdefault(pin["name"], set()).update(pin["extras"])
        changed = True
        while changed:
            changed = False
            for pin in pins:
                record = truth[f"{pin['name']}=={pin['version']}"]
                active = {""} | requested.get(pin["name"], set())
                for dep in record["requires_dist"]:
                    marker = Marker(dep["marker"]) if dep["marker"] else None
                    if marker is not None and not any(
                        marker.evaluate({**env, "extra": extra}) for env in envs for extra in active
                    ):
                        continue
                    extras = requested.setdefault(dep["name"], set())
                    before = len(extras)
                    extras.update(dep["extras"])
                    changed = changed or len(extras) != before
        return requested

    def test_closure_is_complete(self) -> None:
        """Purpose: Every declared dependency is pinned, admissibly
        Inputs: All locks plus recorded Requires-Dist metadata
        Outputs: No missing or specifier-violating dependency.
        """
        from packaging.markers import Marker
        from packaging.specifiers import SpecifierSet
        from packaging.version import Version

        from tools.lock_hash_truth import LOCK_FILES, parse_lock

        truth = _truth_releases()
        envs = _target_environments()
        for path in LOCK_FILES:
            pins = parse_lock(path)
            by_name: dict[str, list[dict]] = {}
            for pin in pins:
                by_name.setdefault(pin["name"], []).append(pin)
            requested = self._requested_extras(pins, truth, envs)
            for pin in pins:
                record = truth[f"{pin['name']}=={pin['version']}"]
                for dep in record["requires_dist"]:
                    marker = Marker(dep["marker"]) if dep["marker"] else None
                    extras = {""} | requested.get(pin["name"], set())
                    applies = False
                    for env in envs:
                        for extra in extras:
                            if marker is None or marker.evaluate({**env, "extra": extra}):
                                applies = True
                    if not applies:
                        continue
                    self.assertIn(
                        dep["name"],
                        by_name,
                        f"{path.name}: {pin['name']} requires {dep['name']}, "
                        "which the lock does not pin",
                    )
                    if dep["specifier"]:
                        specifier = SpecifierSet(dep["specifier"])
                        self.assertTrue(
                            any(
                                Version(branch["version"]) in specifier
                                for branch in by_name[dep["name"]]
                            ),
                            f"{path.name}: no pinned {dep['name']} satisfies "
                            f"{pin['name']}'s specifier {dep['specifier']}",
                        )
                    # BH18-12: admissibility is per environment. In
                    # every swept environment where the dependency
                    # applies, some pinned branch must both satisfy
                    # the specifier and be selected by its own
                    # marker there -- a Windows-only branch does not
                    # cover a Linux requirement.
                    for env in envs:
                        if pin["marker"] and not Marker(pin["marker"]).evaluate(env):
                            continue
                        if marker is not None and not any(
                            marker.evaluate({**env, "extra": extra}) for extra in extras
                        ):
                            continue
                        self.assertTrue(
                            any(
                                (not branch["marker"] or Marker(branch["marker"]).evaluate(env))
                                and (
                                    not dep["specifier"]
                                    or Version(branch["version"]) in SpecifierSet(dep["specifier"])
                                )
                                for branch in by_name[dep["name"]]
                            ),
                            f"{path.name}: {pin['name']} requires {dep['name']} "
                            f"on python {env['python_version']}/{env['sys_platform']} "
                            "but no pinned branch is selected there",
                        )

    # BH18-8: the declared roots of each lock -- the packages the
    # lock exists to install (pyproject extras for the dev locks,
    # the header-stated tool closures for the rest). Every pin
    # must be reachable from these roots through recorded
    # Requires-Dist edges that apply in some swept environment;
    # an unreachable pin is an orphan nobody reviewed.
    _LOCK_ROOTS = {
        "requirements-docs.txt": {"mkdocs-material": set()},
        "audit.txt": {"bandit": set(), "pip-audit": set()},
        "build.txt": {"build": set(), "twine": set(), "id": set()},
        "cocoindex.txt": {"cocoindex-code": {"full"}},
        "crawl4ai.txt": {"crawl4ai": set(), "playwright": set()},
        "dev-hf.txt": {
            "ruff": set(),
            "mypy": set(),
            "coverage": set(),
            "hypothesis": set(),
            "pytest": set(),
            "torch": set(),
            "transformers": set(),
            "safetensors": set(),
            "jinja2": set(),
        },
        "dev.txt": {
            "ruff": set(),
            "mypy": set(),
            "coverage": set(),
            "hypothesis": set(),
            "pytest": set(),
        },
        "fuzz.txt": {"atheris": set()},
        "pip-setuptools.txt": {"pip": set(), "setuptools": set()},
        "pip.txt": {"pip": set()},
        "zizmor.txt": {"zizmor": set()},
    }

    def test_every_pin_reachable_from_declared_roots(self) -> None:
        """Purpose: No orphan pins ride along unreviewed (BH18-8)
        Inputs: All locks plus recorded Requires-Dist metadata
        Outputs: Every pin reachable from the lock's declared roots.
        """
        from packaging.markers import Marker

        from tools.lock_hash_truth import LOCK_FILES, parse_lock

        truth = _truth_releases()
        envs = _target_environments()
        self.assertEqual(
            {path.name for path in LOCK_FILES},
            set(self._LOCK_ROOTS),
            "every lock needs declared roots",
        )
        for path in LOCK_FILES:
            pins = parse_lock(path)
            names = {pin["name"] for pin in pins}
            roots = self._LOCK_ROOTS[path.name]
            self.assertLessEqual(set(roots), names, f"{path.name}: root not pinned")
            requested: dict[str, set[str]] = {}
            for pin in pins:
                requested.setdefault(pin["name"], set()).update(pin["extras"])
            for root, extras in roots.items():
                requested.setdefault(root, set()).update(extras)
            reachable = set(roots)
            changed = True
            while changed:
                changed = False
                for pin in pins:
                    if pin["name"] not in reachable:
                        continue
                    record = truth[f"{pin['name']}=={pin['version']}"]
                    active = {""} | requested.get(pin["name"], set())
                    for dep in record["requires_dist"]:
                        marker = Marker(dep["marker"]) if dep["marker"] else None
                        if marker is not None and not any(
                            marker.evaluate({**env, "extra": extra})
                            for env in envs
                            for extra in active
                        ):
                            continue
                        if dep["name"] in names and dep["name"] not in reachable:
                            reachable.add(dep["name"])
                            changed = True
                        before = len(requested.setdefault(dep["name"], set()))
                        requested[dep["name"]].update(dep["extras"])
                        changed = changed or len(requested[dep["name"]]) != before
            self.assertEqual(
                names - reachable,
                set(),
                f"{path.name}: orphan pins unreachable from declared roots",
            )

    def test_requires_python_admits_selected_interpreters(self) -> None:
        """Purpose: No pin is uninstallable on a matrix interpreter
        Inputs: All locks plus recorded Requires-Python metadata
        Outputs: Marker-selected Pythons satisfy Requires-Python.
        """
        from packaging.markers import Marker
        from packaging.specifiers import SpecifierSet
        from packaging.version import Version

        from tools.lock_hash_truth import LOCK_FILES, parse_lock

        truth = _truth_releases()
        envs = _target_environments()
        for path in LOCK_FILES:
            for pin in parse_lock(path):
                record = truth[f"{pin['name']}=={pin['version']}"]
                requires_python = record["requires_python"]
                if not requires_python:
                    continue
                specifier = SpecifierSet(requires_python)
                marker = Marker(pin["marker"]) if pin["marker"] else None
                selected = {
                    env["python_version"] for env in envs if marker is None or marker.evaluate(env)
                }
                self.assertTrue(
                    selected,
                    f"{path.name}: {pin['name']}=={pin['version']} marker selects "
                    "no swept target (dead pin)",
                )
                for python_version in selected:
                    # The matrix installs the latest patch of each
                    # minor line, so admission is judged over the
                    # line: some patch release must satisfy the
                    # specifier (soupsieve's >=3.11.5 admits 3.11).
                    admitted = any(
                        Version(f"{python_version}.{patch}") in specifier for patch in range(0, 40)
                    )
                    self.assertTrue(
                        admitted,
                        f"{path.name}: {pin['name']}=={pin['version']} requires "
                        f"Python {requires_python} but its marker selects {python_version}",
                    )

    def test_split_branches_never_overlap(self) -> None:
        """Purpose: Marker-split branches partition, never collide
        Inputs: All locks
        Outputs: At most one branch matches per target environment.
        """
        from packaging.markers import Marker

        from tools.lock_hash_truth import LOCK_FILES, parse_lock

        envs = _target_environments()
        for path in LOCK_FILES:
            by_name: dict[str, list[dict]] = {}
            for pin in parse_lock(path):
                by_name.setdefault(pin["name"], []).append(pin)
            for name, branches in by_name.items():
                if len(branches) < 2:
                    continue
                for env in envs:
                    matching = [
                        branch
                        for branch in branches
                        if not branch["marker"] or Marker(branch["marker"]).evaluate(env)
                    ]
                    self.assertLessEqual(
                        len(matching),
                        1,
                        f"{path.name}: {name} has {len(matching)} branches matching "
                        f"python {env['python_version']} on {env['sys_platform']}",
                    )


class TestLockHeaderTruth(unittest.TestCase):
    """BH16-36: header version claims match the pins they describe."""

    def test_header_version_claims_match_pins(self) -> None:
        """Purpose: Regeneration instructions state what the lock holds
        Inputs: Leading comment blocks of every lock
        Outputs: Every name==version claim names a real pin.
        """
        from packaging.utils import canonicalize_name

        from tools.lock_hash_truth import LOCK_FILES, parse_lock

        claim_re = re.compile(r"([A-Za-z0-9_.\-]+)(?:\[[^\]]+\])?==([^\s,;]+)")
        for path in LOCK_FILES:
            pins = {(pin["name"], pin["version"]) for pin in parse_lock(path)}
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.startswith("#"):
                    break
                for name, version in claim_re.findall(line):
                    self.assertIn(
                        (canonicalize_name(name), version),
                        pins,
                        f"{path.name}: header claims {name}=={version}, "
                        "which the lock does not pin",
                    )


if __name__ == "__main__":
    unittest.main()
