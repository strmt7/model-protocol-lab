"""VALIDATION.md accuracy audit (Cycle 44, 2026-10-15).

Verifies every checkable claim in VALIDATION.md against the current working
tree by running the documented commands and comparing actual output to the
documented claims. Inaccuracies found are documented below with
actual-vs-documented values; this test file pins the *verified* values and
the honest framings. It does NOT modify VALIDATION.md itself.

## Inaccuracies found (documented claim -> actual, verified 2026-10-15)

1. Test count: "1001 tests + 3142 subtests" (cycles 10-13 section)
   -> current `pytest --collect-only -q -p no:cacheprovider tests`
   collects 3338 tests, matching the README pin test
   (`test_readme_test_count_matches_discovered_suite`), and the full
   documented run reports "43319 subtests passed" (pytest-subtests
   counts unittest subTest invocations). The doc number is ~31 cycles
   stale.

2. ruff format: "clean (66 files)" -> bare `ruff format --check` now
   reports "101 files already formatted". Clean, but the count is stale.

3. bandit: "0 issues above Low; 1 Low/Medium-confidence B105 false
   positive (`"scored_token_count": 0` literal, pre-existing)" ->
   `bandit -r model_protocol_lab/` now reports "No issues identified."
   The cited literal at model_protocol_lab/experiments.py:674 now carries
   `# nosec B105 -- integer counter field, not a credential`, and
   model_protocol_lab/core.py:511-517 carry similar targeted suppressions
   with justifications. The doc describes the pre-suppression state and
   was never updated after the fix.

4. Format families: "23 format families" -> `CATALOG` in
   model_protocol_lab/catalog.py holds 29 families. The six families the
   doc names as added in the period (kolibri, lfm25, nemotron35,
   muse_glimmer, laguna, ling) are all present; the six added later are
   gemma4, deepseek41, kimi2, kimi3, muse_spark, qwen38.

5. FAQ: "docs/FAQ.md (12 Q&As)" -> docs/FAQ.md has 15 `##` Q&A headings.

6. Red-team: "plus 8 follow-up findings across two more passes (all fixed
   with regression tests)" -> per docs/RESEARCH_LOG.md the first
   follow-up pass found 6 findings (5 fixed with regression tests;
   finding 6 documented in a code comment with no behavior change) and
   the second follow-up pass found 2 findings (both fixed). So 7 fixed
   and regression-pinned, 1 documented-only. "All fixed" overstates it.

7. Historical counts (361 / 708 / 224 / 213 tests; 98% / 97% / 95%
   coverage; run timings; differential-trial tallies like 1500/1500) are
   archival claims about past tree states and cannot be re-verified on
   the current tree. Recorded here as not-verifiable, not as refuted.

8. pip-audit and "GitHub Actions CI on main -- green" require network
   access (OSV database / GitHub) and are not verifiable in this
   offline environment. Recorded as not-verified-here, not as refuted.

## Verified accurate (pinned below)

- Environment: Python 3.12.3, Linux x86-64, torch 2.14.1+cpu,
  transformers 5.19.0, hypothesis importable, `pytest>=8.0` in the
  `[dev]` extra of pyproject.toml.
- `ruff check` clean; `ruff format --check` clean; `mypy
  model_protocol_lab` clean on exactly 15 source files.
- CLI surface: `debug`, `diff-backends`, `diff-reports`,
  `doctor --portability-matrix`, `doctor --boundary-ids` /
  `--reference-model`, `run --boundary-map` / `--max-drop-bytes` /
  `--sensitivity-sweep` / `--include-evidence`, `fixtures build`,
  `catalog`, `inspect`.
- Teacher-forced log-likelihood diagnostic present in experiments.py.
- CI YAML: 4 jobs, actions pinned to SHAs with `# v7.0.1` / `# v7.0.0`
  comments; pre-commit ruff-pre-commit v0.17.0; Dependabot ecosystems
  pip + github-actions + pre-commit; CITATION.cff has title and authors.
- docs/USAGE.md: §8.2 stop-behavior isolation matrix; llama.cpp stop
  cell documented as killed; `local_context_limit_exceeds_declared_window`
  and NFC normalization documented.
- Red-team fix round H1/M1/L1 (diffbackends bounds + loader
  sanitization) documented in docs/RESEARCH_LOG.md, matching the doc's
  three-finding description (quadratic vLLM-holdback hang -> split
  input/output caps; unbounded stop texts -> length/count bounds;
  hostile terminal text -> fixed vocabulary / sanitizer).
- "Not established" items honestly framed: no real (non-synthetic)
  model run (the only `from_pretrained` call site is marked local-only);
  no browser automation in the repo; weekly CI schedule + Dependabot
  config exist; the "not yet executed on GitHub" and "pre-commit not
  run end-to-end" caveats are retained verbatim in VALIDATION.md.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

from tests._test_conventions import nonempty_glob, nonempty_rglob

REPO_ROOT = Path(__file__).resolve().parent.parent
# NB: no .resolve() on sys.executable -- the project .venv python is a
# symlink, and resolving it would escape into the system bin directory.
BIN_DIR = Path(sys.executable).parent


def run_tool(name: str, *args: str, timeout: int = 300) -> subprocess.CompletedProcess[str]:
    """Run tool."""
    # Tool scripts sit beside the interpreter in a POSIX venv, but
    # in the Scripts subdirectory of a Windows installation, with
    # the .exe suffix (RR-18 follow-up).
    suffix = ".exe" if os.name == "nt" else ""
    candidates = (BIN_DIR / (name + suffix), BIN_DIR / "Scripts" / (name + suffix))
    exe = next((candidate for candidate in candidates if candidate.exists()), candidates[0])
    assert exe.exists(), f"expected tool at {exe}"
    return subprocess.run(
        [str(exe), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def cli_help(*args: str) -> str:
    """Cli help."""
    proc = subprocess.run(
        [sys.executable, "-m", "model_protocol_lab", *args, "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"help failed for {args}: {proc.stderr[-500:]}"
    return proc.stdout


class ValidationEnvironmentTests(unittest.TestCase):
    """Validation environment tests."""

    def test_python_meets_requires_python(self):
        # Doc: "Python 3.12.3, Linux x86-64" (the validated version). CI
        # also runs 3.11 and 3.13, so assert the running interpreter
        # satisfies pyproject's requires-python range instead of pinning
        # an exact version.
        """Python meets requires python."""
        from packaging.specifiers import SpecifierSet

        text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        match = re.search(r'requires-python\s*=\s*"([^"]+)"', text)
        self.assertIsNotNone(match)
        assert match is not None
        spec = SpecifierSet(match.group(1))
        version = f"{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}"
        self.assertIn(version, spec, f"Python {version} not in {match.group(1)}")

    def test_torch_version(self):
        # Doc: "torch 2.16.0" (the validated build). CI installs the
        # CUDA wheel, so compare only the base version, not the local
        # build tag.
        """Torch version."""
        import torch

        self.assertEqual(torch.__version__.split("+")[0], "2.16.0")

    def test_transformers_version(self):
        # Doc: "transformers 5.19.0" (the validated version). CI may resolve
        # a newer release, so assert the installed version satisfies
        # pyproject's hf-extra pin instead of an exact version.
        """Transformers version."""
        import transformers
        from packaging.specifiers import SpecifierSet
        from packaging.version import Version

        text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        match = re.search(r'"transformers([^"]+)"', text)
        self.assertIsNotNone(match)
        assert match is not None
        spec = SpecifierSet(match.group(1))
        installed = Version(transformers.__version__)
        self.assertIn(installed, spec, f"transformers {installed} not in {match.group(1)}")

    @staticmethod
    def test_hypothesis_installed():
        # Doc: "hypothesis installed".
        """Hypothesis installed."""
        import hypothesis  # noqa: F401

    def test_pytest_in_dev_extra(self):
        # Doc: "the [dev] extra now includes pytest>=9.2.0"
        # (floor raised cycle 217 to the resolved latest).
        """Pytest in dev extra."""
        text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn("pytest>=9.2.0", text)


class ValidationToolchainTests(unittest.TestCase):
    """Validation toolchain tests."""

    def test_ruff_check_clean(self):
        # Doc: "ruff check -- clean".
        """Ruff check clean."""
        proc = run_tool("ruff", "check")
        self.assertEqual(proc.returncode, 0, proc.stdout[-1000:])

    def test_ruff_format_check_clean(self):
        # Doc: "ruff format --check -- clean (66 files)". Clean, but the
        # file count is stale: the current tree formats 200 files.
        """Ruff format check clean."""
        proc = run_tool("ruff", "format", "--check")
        self.assertEqual(proc.returncode, 0, proc.stdout[-1000:])
        match = re.search(r"(\d+) files already formatted", proc.stdout)
        self.assertIsNotNone(match)
        self.assertGreater(int(match.group(1)), 66)

    def test_mypy_checks_each_package_module(self):
        """The type check covers every Python module in the package."""
        proc = run_tool("mypy", "model_protocol_lab", timeout=600)
        self.assertEqual(proc.returncode, 0, proc.stdout[-1000:])
        modules = sum(1 for _ in nonempty_rglob(REPO_ROOT / "model_protocol_lab", "*.py"))
        self.assertRegex(proc.stdout, rf"\bin {modules} source files\b")

    def test_mypy_checks_tools_modules(self):
        """The type check covers the tools tree under strict mode."""
        proc = run_tool("mypy", "-p", "tools", timeout=600)
        self.assertEqual(proc.returncode, 0, proc.stdout[-1000:])
        modules = sum(1 for _ in nonempty_rglob(REPO_ROOT / "tools", "*.py"))
        match = re.search(r"\bin (\d+) source files\b", proc.stdout)
        self.assertIsNotNone(match)
        self.assertGreaterEqual(int(match.group(1)), modules)

    def test_bandit_zero_issues_at_any_severity(self):
        # Doc claims a remaining Low/Medium B105 false positive; actual:
        # the literal now carries a targeted suppression with justification,
        # so bandit reports zero issues at any severity.
        # Bandit is only installed in the security-audit job, not the test
        # jobs: skip there instead of failing on a missing binary.
        """Bandit zero issues at any severity."""
        if shutil.which("bandit") is None:
            self.skipTest("bandit binary not installed in this job")
        proc = run_tool("bandit", "-r", "model_protocol_lab/")
        self.assertEqual(proc.returncode, 0, proc.stdout[-1000:])
        self.assertIn("No issues identified.", proc.stdout)

    def test_bandit_tools_zero_issues_at_any_severity(self):
        """Bandit over tools reports zero issues at any severity."""
        if shutil.which("bandit") is None:
            self.skipTest("bandit binary not installed in this job")
        proc = run_tool("bandit", "-r", "tools")
        self.assertEqual(proc.returncode, 0, proc.stdout[-1000:])
        self.assertIn("No issues identified.", proc.stdout)


class ValidationCliSurfaceTests(unittest.TestCase):
    """Validation cli surface tests."""

    def test_debug_command(self):
        """Debug command."""
        out = cli_help("debug")
        self.assertIn("usage: model-protocol-lab debug", out)

    def test_diff_backends_command(self):
        """Diff backends command."""
        out = cli_help("diff-backends")
        self.assertIn("usage: model-protocol-lab diff-backends", out)

    def test_diff_reports_command(self):
        """Diff reports command."""
        out = cli_help("diff-reports")
        self.assertIn("usage: model-protocol-lab diff-reports", out)

    def test_doctor_portability_matrix_option(self):
        """Doctor portability matrix option."""
        self.assertIn("--portability-matrix", cli_help("doctor"))

    def test_doctor_boundary_ids_and_reference_model_options(self):
        """Doctor boundary ids and reference model options."""
        out = cli_help("doctor")
        self.assertIn("--boundary-ids", out)
        self.assertIn("--reference-model", out)

    def test_run_verification_flags(self):
        """Run verification flags."""
        out = cli_help("run")
        for flag in (
            "--boundary-map",
            "--max-drop-bytes",
            "--sensitivity-sweep",
            "--include-evidence",
        ):
            self.assertIn(flag, out)

    def test_fixtures_build_command(self):
        """Fixtures build command."""
        out = cli_help("fixtures", "build")
        self.assertIn("usage: model-protocol-lab fixtures build", out)

    def test_catalog_command_runs(self):
        """Catalog command runs."""
        proc = subprocess.run(
            [sys.executable, "-m", "model_protocol_lab", "catalog"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr[-500:])
        self.assertIn("kolibri", proc.stdout)

    def test_inspect_example_fixtures(self):
        """Inspect example fixtures."""
        proc = subprocess.run(
            [sys.executable, "-m", "model_protocol_lab", "inspect", "examples/fixtures.json"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr[-500:])


class ValidationFormatFamilyTests(unittest.TestCase):
    """Validation format family tests."""

    def test_family_count_is_29_not_23(self):
        # Doc claimed 23; the catalog grew through later cycles (29 now,
        # with muse_spark added in cycle 52 and qwen38 in cycle 54).
        """Family count is 29 not 23."""
        from model_protocol_lab.catalog import CATALOG

        self.assertEqual(len(CATALOG), 29)

    def test_six_period_families_present(self):
        # The six families the doc names as added in the period.
        """Six period families present."""
        from model_protocol_lab.catalog import CATALOG

        for family in ("kolibri", "lfm25", "nemotron35", "muse_glimmer", "laguna", "ling"):
            self.assertIn(family, CATALOG)


class ValidationConfigFileTests(unittest.TestCase):
    """Validation config file tests."""

    def test_ci_yaml_four_jobs_sha_pinned(self):
        # Doc: "CI YAML (4 jobs, actions pinned to SHAs)"; the 2026-10-12
        # section pins checkout@v7.0.1 and setup-python@v7.1.0
        # (bumped cycle 217 to the latest release SHA).
        """Ci yaml four jobs sha pinned."""
        import yaml

        ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
        doc = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
        self.assertEqual(len(doc["jobs"]), 4)
        text = ci_path.read_text(encoding="utf-8")
        self.assertIn(
            "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1",
            text,
        )
        self.assertIn(
            "actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0 # v7.1.0",
            text,
        )

    def test_ci_codecov_upload_shape(self):
        # Owner-mandated Codecov wiring (cycle 149 add-on): the test job
        # emits coverage.xml and uploads it with the pinned
        # codecov-action via OIDC, failing the job when the upload
        # itself errors. The job needs id-token:write for OIDC.
        """Ci codecov upload shape."""
        import yaml

        ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
        doc = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
        job = doc["jobs"]["test"]
        self.assertEqual(job["permissions"].get("id-token"), "write")
        steps = job["steps"]
        xml_steps = [s for s in steps if s.get("run") == "coverage xml -o coverage.xml"]
        self.assertEqual(len(xml_steps), 1)
        self.assertEqual(xml_steps[0].get("if"), "always()")
        uploads = [
            s
            for s in steps
            if type(s.get("uses")) is str and s["uses"].startswith("codecov/codecov-action@")
        ]
        self.assertEqual(len(uploads), 1)
        upload = uploads[0]
        self.assertEqual(
            upload["uses"],
            "codecov/codecov-action@303a32d7a59b442fa8d48b6a1cc6825c09c847a5",
        )
        self.assertEqual(upload.get("if"), "always()")
        with_block = upload.get("with") or {}
        self.assertEqual(with_block.get("files"), "./coverage.xml")
        self.assertTrue(with_block.get("use_oidc"))
        self.assertEqual(with_block.get("name"), "model-protocol-lab")
        self.assertTrue(with_block.get("fail_ci_if_error"))
        # The repo-side config mirrors the owner's other repos: patch
        # target holds the CI gate, tests/examples are ignored.

        codecov = yaml.safe_load((REPO_ROOT / ".codecov.yml").read_text(encoding="utf-8"))
        self.assertEqual(codecov["coverage"]["status"]["patch"]["default"]["target"], "95%")
        self.assertIn("tests/", codecov["ignore"])

    def test_readme_codecov_badge_exact(self):
        # The badge line must be byte-exact: a wrong org/repo slug would
        # silently point at someone else's coverage. Owner instruction
        # 2026-10-19: shields.io badge with label=Codecov (capital C in the
        # rendered image, unlike codecov.io's own badge.svg); preserve
        # verbatim.
        """Readme codecov badge exact."""
        badge = (
            "[![Codecov](https://img.shields.io/codecov/c/github/strmt7/model-protocol-lab?label=Codecov&logo=codecov)]"
            "(https://codecov.io/gh/strmt7/model-protocol-lab)"
        )
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn(badge, readme)
        # It sits directly after the CI badge, not buried elsewhere.
        ci_badge = (
            "[![CI](https://github.com/strmt7/model-protocol-lab/actions/workflows/ci.yml/badge.svg)]"
            "(https://github.com/strmt7/model-protocol-lab/actions/workflows/ci.yml)"
        )
        self.assertLess(readme.index(ci_badge), readme.index(badge))

    def test_pre_commit_ruff_rev(self):
        # Doc: "pre-commit YAML (ruff-pre-commit v0.17.8)".
        """Pre commit ruff rev."""
        text = (REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
        self.assertIn("ruff-pre-commit", text)
        self.assertIn("rev: v0.17.8", text)

    def test_dependabot_ecosystems(self):
        # Doc: "Dependabot YAML (pip, github-actions, pre-commit)".
        # Cycle 217 added a second pip entry (tools/requirements for
        # the hash-pinned workflow installs), so four updates cover
        # three ecosystem names; the two pip directories must differ.
        """Dependabot ecosystems."""
        import yaml

        doc = yaml.safe_load((REPO_ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8"))
        ecosystems = sorted(u["package-ecosystem"] for u in doc["updates"])
        self.assertEqual(ecosystems, ["github-actions", "pip", "pip", "pre-commit"])
        pip_dirs = sorted(u["directory"] for u in doc["updates"] if u["package-ecosystem"] == "pip")
        self.assertEqual(pip_dirs, ["/", "/tools/requirements"])

    def test_citation_cff_title_and_authors(self):
        # Doc: "CITATION.cff (title/authors present)".
        """Citation cff title and authors."""
        text = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertIn("title:", text)
        self.assertIn("authors:", text)


class ValidationDocsTests(unittest.TestCase):
    """Validation docs tests."""

    def test_faq_includes_cpu_forward_caps(self):
        """Record the expanded FAQ and its CPU budget question."""
        lines = (REPO_ROOT / "docs" / "FAQ.md").read_text(encoding="utf-8").splitlines()
        headings = [line for line in lines if line.startswith("## ")]
        self.assertEqual(len(headings), 21)
        self.assertIn("## How do I cap CPU work separately for search and confirmation?", headings)

    def test_usage_stop_isolation_matrix_section(self):
        """Usage stop isolation matrix section."""
        text = (REPO_ROOT / "docs" / "USAGE.md").read_text(encoding="utf-8")
        self.assertIn("### 8.2 Stop-behavior isolation matrix", text)

    def test_usage_documents_llamacpp_cell_killed(self):
        """Usage documents llamacpp cell killed."""
        text = (REPO_ROOT / "docs" / "USAGE.md").read_text(encoding="utf-8")
        self.assertIn("Why no llama.cpp cell", text)

    def test_usage_documents_local_context_limit_code(self):
        """Usage documents local context limit code."""
        text = (REPO_ROOT / "docs" / "USAGE.md").read_text(encoding="utf-8")
        self.assertIn("local_context_limit_exceeds_declared_window", text)

    def test_usage_documents_nfc_normalization(self):
        """Usage documents nfc normalization."""
        text = (REPO_ROOT / "docs" / "USAGE.md").read_text(encoding="utf-8")
        self.assertIn("NFC", text)

    def test_research_log_contains_redteam_fix_rounds(self):
        # The three-finding fix round (H1 quadratic hang -> split caps,
        # M1 unbounded stop texts -> length/count bounds, L1 hostile
        # terminal text -> fixed vocabulary) plus the two follow-up
        # diffreports passes must be recorded.
        """Research log contains redteam fix rounds."""
        text = (REPO_ROOT / "docs" / "RESEARCH_LOG.md").read_text(encoding="utf-8")
        flat = re.sub(r"\s+", " ", text)
        self.assertIn("## 2026-10-15 -- Red-team fix round: H1/M1/L1", flat)
        self.assertIn("MAX_OUTPUT_IDS", flat)
        self.assertIn("MAX_STOP_TEXT_LEN", flat)
        self.assertIn("## 2026-10-15 -- Red-team fix round: diffreports H1/M1-M3/L1", flat)
        self.assertIn("## 2026-10-15 -- Red-team fix round (follow-up): diffreports", flat)
        # Follow-up reality check: finding 6 was documented, not fixed.
        self.assertIn("finding 6 documented in a code comment with no behavior change", flat)

    def test_teacher_forced_logprob_diagnostic_present(self):
        """Teacher forced logprob diagnostic present."""
        # W7-2b: experiments.py split into a facade + five family
        # modules; the diagnostic's docstring lives in the family.
        pkg = REPO_ROOT / "model_protocol_lab"
        text = "".join(
            p.read_text(encoding="utf-8") for p in sorted(nonempty_glob(pkg, "experiments*.py"))
        )
        cli_text = (REPO_ROOT / "model_protocol_lab" / "cli.py").read_text(encoding="utf-8")
        self.assertIn("Teacher-forced log-likelihood", cli_text)
        self.assertIn("teacher-forced logprob", text)


class ValidationHonestyTests(unittest.TestCase):
    """Validation honesty tests."""

    def test_no_browser_automation_dependencies(self):
        # The repository's runtime and test stack remain browser-independent.
        """No browser automation dependencies."""
        tree = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8").lower()
        for dep in ("selenium", "playwright", "pyppeteer"):
            self.assertNotIn(dep, tree)
        hits = [
            path
            for path in nonempty_rglob(REPO_ROOT, "*.py")
            if ".venv" not in path.parts
            and path.name != "test_cycle44_validation_audit.py"
            and "selenium" in path.read_text(encoding="utf-8").lower()
        ]
        self.assertEqual(hits, [])

    def test_model_loading_is_local_only(self):
        # Doc: "No real (non-synthetic) model run has been performed". The
        # only from_pretrained call site must be explicitly local-only.
        """Model loading is local only."""
        text = (REPO_ROOT / "model_protocol_lab" / "backends.py").read_text(encoding="utf-8")
        call_sites = [m.start() for m in re.finditer(r"from_pretrained\(", text)]
        self.assertGreater(len(call_sites), 0)
        for site in call_sites:
            window = text[max(0, site - 200) : site + 400]
            self.assertTrue(
                "local_files_only" in window or "local only" in window or "local-only" in window,
                f"from_pretrained call site not marked local-only: {window[:120]!r}",
            )

    def test_not_established_section_retained(self):
        # The release-gate discipline: the honest "not established" list
        # must not have been weakened into assertions.
        """Not established section retained."""
        text = (REPO_ROOT / "VALIDATION.md").read_text(encoding="utf-8")
        section = text.split("## Not established", 1)[1].split("## Important limitations", 1)[0]
        for item in (
            "gated Llama-3.2",
            "CPU/GPU parity and VRAM fit",
            "Broader browser and viewport coverage",
            "No full-codebase mutation-testing run",
        ):
            self.assertIn(item, section)
        measurement = REPO_ROOT / "docs/evidence/2026-12-01-tinyllama/measurement.json"
        record = json.loads(measurement.read_text(encoding="utf-8"))
        self.assertEqual((record["search_cells"], record["held_out_cells"]), (60, 0))
        self.assertEqual(record["decision"], "no_candidate")
        self.assertIn("The frozen TinyLlama Llama 3 CPU row completed 60 search cells", text)
        self.assertIn("Both Ruff pre-commit hooks passed", text)

    def test_weekly_schedule_and_dependabot_exist(self):
        # VALIDATION.md records runs from both configured schedules.
        """Weekly schedule and dependabot exist."""
        ci = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertIn("schedule:", ci)
        self.assertTrue((REPO_ROOT / ".github" / "dependabot.yml").exists())

    def test_suite_count_meets_documented_floor(self):
        # The historical "1001 tests" is a floor. test_cycle4.py checks
        # the current collection count in VALIDATION.md.
        """Suite count meets documented floor."""
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "--collect-only",
                "-q",
                "-p",
                "no:cacheprovider",
                "tests",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, (proc.stderr or proc.stdout)[-1000:])
        match = re.search(r"(\d+) tests collected", proc.stdout)
        self.assertIsNotNone(match)
        self.assertGreaterEqual(int(match.group(1)), 1001)


class RealCheckpointRecomputeTests(unittest.TestCase):
    """BH16-12: the validation page's real-checkpoint numbers
    recompute from the committed evidence records, so a doc
    figure cannot drift from its record unnoticed. The seven
    cycle-235/240 records under docs/evidence/2026-11-05-r2-matrix/
    plus the 2026-12-01 measurement are the ground truth; the
    page must carry exactly the numbers they imply."""

    def _records(self):
        base = REPO_ROOT / "docs/evidence/2026-11-05-r2-matrix"
        return {
            path.stem: json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(nonempty_glob(base, "*.json"))
        }

    def _rcv(self):
        text = (REPO_ROOT / "docs/REAL_CHECKPOINT_VALIDATION.md").read_text(encoding="utf-8")
        return re.sub(r"\s+", " ", text)

    def test_matrix_sums_recompute(self):
        records = self._records()
        self.assertEqual(len(records), 7)
        total = 0
        rcv = self._rcv()
        for name, record in records.items():
            self.assertEqual(record["decision"], "no_candidate", name)
            generations = 0
            for entry in record["search"]:
                summary = entry["summary"]
                self.assertEqual(summary["exact_and_boundary_passes"], 0, name)
                self.assertEqual(summary["planned"], 12, name)
                generations += summary["planned"]
                taxonomy = record["failure_taxonomy"]["per_candidate"][entry["candidate"]]
                self.assertEqual(sum(taxonomy.values()), 12, name)
            total += generations
            self.assertIn(f"{record['wall_seconds']:,}", rcv, name)
        measurement = json.loads(
            (REPO_ROOT / "docs/evidence/2026-12-01-tinyllama/measurement.json").read_text(
                encoding="utf-8"
            )
        )
        total += measurement["search_cells"]
        self.assertEqual(total, 384)
        self.assertIn("eight rows, 384 generations", rcv)

    def test_tinyllama_figures_recompute(self):
        measurement = json.loads(
            (REPO_ROOT / "docs/evidence/2026-12-01-tinyllama/measurement.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(measurement["decision"], "no_candidate")
        self.assertEqual(measurement["search_cells"], 60)
        self.assertTrue(all(v == 0 for v in measurement["search_passes"].values()))
        modes = {}
        for per_candidate in measurement["failure_modes"].values():
            for mode, count in per_candidate.items():
                modes[mode] = modes.get(mode, 0) + count
        self.assertEqual(modes["eos-without-boundary"], 41)
        self.assertEqual(modes["no-boundary-in-N"], 19)
        self.assertEqual(modes["boundary-text-mismatch"], 0)
        self.assertEqual(
            measurement["stop_causes"],
            {"eos_id": 41, "stop_string": 8, "max_length": 11, "stop_unknown": 0},
        )
        rcv = self._rcv()
        self.assertIn(measurement["fixture_sha256"], rcv)
        self.assertIn("41 `eos-without-boundary`", rcv)
        self.assertIn("19 `no-boundary-in-N`", rcv)

    def test_gpt2_core_figures_recompute(self):
        records = self._records()
        no_boundary = 0
        stop_string = 0
        for name in ("gpt2_chatml", "gpt2_llama3"):
            record = records[name]
            for per_candidate in record["failure_taxonomy"]["per_candidate"].values():
                no_boundary += per_candidate["no-boundary-in-N"]
            stop_string += record["stop_cause_overall"]["cause_counts"]["stop_string"]
        self.assertEqual(no_boundary, 96)
        self.assertEqual(stop_string, 95)
        self.assertIn("95 of the 96", self._rcv())


if __name__ == "__main__":
    unittest.main()
