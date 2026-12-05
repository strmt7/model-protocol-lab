"""Cycle 210: enterprise-hardening surface.

Every assertion reads the shipped file, so a test passes only when the
hardening artifact itself is present with the required content. No
test here executes a workflow; the workflows are verified by their own
first runs on main after the push (CodeQL, Scorecard, gitleaks, smoke),
and their results are reported in the cycle closure, not asserted here.
"""

import tomllib
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"


def _load_yaml(path):
    """Load a YAML file (the workflow under audit) with yaml.safe_load."""
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _checkout_steps(doc):
    """Collect every checkout step across all jobs in the workflow."""
    steps = []
    for job in doc["jobs"].values():
        for step in job.get("steps", []):
            uses = step.get("uses", "")
            if isinstance(uses, str) and uses.startswith("actions/checkout@"):
                steps.append(step)
    return steps


class TestWorkflowHygiene(unittest.TestCase):
    """Workflow hygiene: least-privilege permissions, timeouts, pinned scanners."""

    def test_ci_top_level_permissions(self):
        """CI's top-level permissions are contents:read; id-token write sits on the test job."""
        doc = _load_yaml(WORKFLOWS / "ci.yml")
        self.assertEqual(doc.get("permissions"), {"contents": "read"})
        # The test job's own block replaces the top-level one; its
        # Codecov OIDC grant must survive the tightening.
        self.assertEqual(doc["jobs"]["test"]["permissions"].get("id-token"), "write")

    def test_ci_still_four_jobs(self):
        """CI still has exactly four jobs."""
        doc = _load_yaml(WORKFLOWS / "ci.yml")
        self.assertEqual(len(doc["jobs"]), 4)

    def test_all_checkouts_persist_credentials_false(self):
        """Every checkout in ci.yml and release.yml sets persist-credentials: false."""
        for name in ("ci.yml", "release.yml"):
            doc = _load_yaml(WORKFLOWS / name)
            steps = _checkout_steps(doc)
            self.assertGreater(len(steps), 0, name)
            for step in steps:
                self.assertIs(
                    step.get("with", {}).get("persist-credentials"),
                    False,
                    f"{name}: {step.get('uses')}",
                )

    def test_every_job_has_timeout(self):
        """Every job in ci.yml and release.yml has a timeout."""
        for name in ("ci.yml", "release.yml"):
            doc = _load_yaml(WORKFLOWS / name)
            for job_name, job in doc["jobs"].items():
                timeout = job.get("timeout-minutes")
                self.assertIsInstance(timeout, int, f"{name}/{job_name}")
                self.assertGreater(timeout, 0, f"{name}/{job_name}")

    def test_new_workflows_parse(self):
        """The CodeQL, Scorecard, gitleaks and smoke workflows parse as YAML."""
        for name in ("codeql.yml", "scorecard.yml", "gitleaks.yml", "smoke.yml"):
            doc = _load_yaml(WORKFLOWS / name)
            self.assertIn("jobs", doc, name)
            for job in doc["jobs"].values():
                self.assertIn("timeout-minutes", job, name)

    def test_codeql_python_and_schedule(self):
        """CodeQL analyzes Python on its frozen schedule."""
        doc = _load_yaml(WORKFLOWS / "codeql.yml")
        text = (WORKFLOWS / "codeql.yml").read_text(encoding="utf-8")
        self.assertIn("languages: python", text)
        self.assertIn("schedule:", text)
        # Cycle 215: the grant moved into the analyze job (zizmor
        # excessive-permissions — a workflow-level write grant is
        # inherited by every future job added to the file). Through
        # cycle 214 this pin asserted the top-level block.
        self.assertEqual(doc["jobs"]["analyze"]["permissions"].get("security-events"), "write")
        self.assertNotEqual(doc["permissions"].get("security-events"), "write")

    def test_scorecard_publishes_results(self):
        """Scorecard publishes its results with the frozen step shape."""
        doc = _load_yaml(WORKFLOWS / "scorecard.yml")
        steps = doc["jobs"]["analysis"]["steps"]
        scorecard = [
            s for s in steps if str(s.get("uses", "")).startswith("ossf/scorecard-action@")
        ]
        self.assertEqual(len(scorecard), 1)
        self.assertIs(scorecard[0]["with"].get("publish_results"), True)

    def test_gitleaks_pinned_binary(self):
        """Gitleaks is pinned at 8.30.1 in the workflow."""
        text = (WORKFLOWS / "gitleaks.yml").read_text(encoding="utf-8")
        self.assertIn('GITLEAKS_VERSION: "8.30.1"', text)
        self.assertIn(
            "551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb",
            text,
        )
        self.assertIn("sha256sum -c -", text)

    def test_smoke_matrix_and_scope(self):
        """The smoke workflow's matrix and scope match the frozen shape."""
        doc = _load_yaml(WORKFLOWS / "smoke.yml")
        job = doc["jobs"]["smoke"]
        self.assertEqual(
            sorted(job["strategy"]["matrix"]["os"]),
            ["macos-latest", "ubuntu-latest", "windows-latest"],
        )
        runs = " ".join(str(s.get("run", "")) for s in job["steps"])
        self.assertIn("model-protocol-lab catalog", runs)
        self.assertIn("model-protocol-lab inspect", runs)
        self.assertNotIn("unittest", runs)
        self.assertNotIn("pytest", runs)
        self.assertNotIn("--self-test", runs)


class TestCommunityFiles(unittest.TestCase):
    """Community and repo-meta files carry their adjudicated contents."""

    def test_codeowners(self):
        """CODEOWNERS assigns the repo to its owner and covers the frozen paths."""
        text = (REPO_ROOT / ".github" / "CODEOWNERS").read_text(encoding="utf-8")
        self.assertIn("* @strmt7", text)
        for path in (
            "backends.py",
            "reporting.py",
            ".github/workflows/",
            "release_build.py",
            "docs/SECURITY.md",
            "pyproject.toml",
        ):
            self.assertIn(path, text)
        # Documentary, not enforcement: the header must say so.
        self.assertIn("documentary", text.lower())

    def test_issue_template_config(self):
        """The issue-template config disables blank issues and carries the contact links."""
        doc = _load_yaml(REPO_ROOT / ".github" / "ISSUE_TEMPLATE" / "config.yml")
        self.assertIs(doc.get("blank_issues_enabled"), False)
        links = doc.get("contact_links", [])
        self.assertGreater(len(links), 0)
        self.assertTrue(any("advisories" in str(link.get("url", "")) for link in links))

    def test_support_policy(self):
        """SUPPORT.md states the best-effort, no-SLA support policy."""
        text = (REPO_ROOT / "SUPPORT.md").read_text(encoding="utf-8")
        self.assertIn("best-effort", text)
        self.assertIn("no SLA", text)
        self.assertIn("docs/SECURITY.md", text)

    def test_root_security_is_a_pointer(self):
        """The root SECURITY.md is a pointer to docs/SECURITY.md."""
        text = (REPO_ROOT / "SECURITY.md").read_text(encoding="utf-8")
        self.assertIn("docs/SECURITY.md", text)
        self.assertIn("pointer", text.lower())
        self.assertTrue((REPO_ROOT / "docs" / "SECURITY.md").exists())

    def test_editorconfig_and_gitattributes(self):
        """EditorConfig and gitattributes carry the frozen formatting rules."""
        editor = (REPO_ROOT / ".editorconfig").read_text(encoding="utf-8")
        self.assertIn("indent_size = 4", editor)
        self.assertIn("end_of_line = lf", editor)
        attrs = (REPO_ROOT / ".gitattributes").read_text(encoding="utf-8")
        self.assertIn("linguist-generated", attrs)
        self.assertIn("examples/sample-report", attrs)
        # Byte-pinned fixtures must survive checkout byte-exact on
        # every platform: their digests are test contract (the
        # sample pair's stamp, the vendored Unicode census), and
        # CRLF translation on a Windows checkout changed the
        # bytes under the digests (RR-18 follow-up).
        self.assertIn("examples/sample-report/* binary", attrs)
        self.assertIn("tests/data/* binary", attrs)

    def test_typing_classifier(self):
        """pyproject carries the 'Typing :: Typed' classifier."""
        text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('"Typing :: Typed"', text)

    def test_dependabot_cooldown_and_groups(self):
        """Dependabot config has four updates with the frozen cooldown and groups."""
        doc = _load_yaml(REPO_ROOT / ".github" / "dependabot.yml")
        # Cycle 217 added the pip entry for tools/requirements
        # (hash-pinned workflow installs); the cooldown/groups
        # discipline below applies to all four updates.
        self.assertEqual(len(doc["updates"]), 4)
        for update in doc["updates"]:
            self.assertEqual(update.get("cooldown", {}).get("default-days"), 7)
            self.assertTrue(update.get("groups"))
            self.assertNotIn("ignore", update)
        root, locks = (
            next(
                update
                for update in doc["updates"]
                if update["package-ecosystem"] == "pip" and update["directory"] == directory
            )
            for directory in ("/", "/tools/requirements")
        )
        self.assertEqual(root["groups"]["minor-patch"]["patterns"], ["*"])
        self.assertEqual(root["groups"]["minor-patch"]["exclude-patterns"], ["vllm"])
        groups = locks["groups"]
        self.assertEqual(
            list(groups),
            [
                "torch-runtime",
                "transformers-runtime",
                "cocoindex-runtime",
                "browser-runtime",
                "python-cli",
                "minor-patch",
            ],
        )
        essential_patterns = {
            "torch-runtime": {"torch", "triton", "cuda-*", "nvidia-*", "sympy", "mpmath"},
            "transformers-runtime": {
                "transformers",
                "tokenizers",
                "huggingface-hub",
                "safetensors",
                "accelerate",
                "numpy",
            },
            "cocoindex-runtime": {"cocoindex", "cocoindex-code", "litellm"},
            "browser-runtime": {
                "crawl4ai",
                "playwright",
                "patchright",
                "beautifulsoup4",
                "soupsieve",
            },
            "python-cli": {"typer", "pydantic", "pydantic-core", "annotated-types"},
            "minor-patch": {"*"},
        }
        for group, patterns in essential_patterns.items():
            self.assertTrue(patterns.issubset(groups[group]["patterns"]), group)
            self.assertEqual(groups[group]["update-types"], ["minor", "patch"])
        self.assertEqual(root["groups"]["minor-patch"]["update-types"], ["minor", "patch"])

    def test_gitleaks_config(self):
        """The gitleaks config extends the default rules and allows NO exceptions.

        Owner order 2026-11-11: no allowlist — a finding is solved or
        left standing open, never excepted. The two verified-synthetic
        fixture strings in pre-W1 history were solved by removal: the
        owner authorized a full history rewrite on 2026-11-12 that
        replaced both strings in all historical blobs, and the
        full-history scan now reports zero findings.
        """
        with (REPO_ROOT / ".gitleaks.toml").open("rb") as handle:
            doc = tomllib.load(handle)
        patterns = doc.get("allowlist", {}).get("regexes", [])
        self.assertEqual(patterns, [])
        self.assertTrue(doc.get("extend", {}).get("useDefault"))


class TestReadmeSurface(unittest.TestCase):
    """README surface: badges, contents and links match the shipped state."""

    def test_dev_tool_badges_present_and_scorecard_kept(self):
        """Dev-tool badges match FlitzZip; 2026-10-30 order reverses the cycle-210 drop."""
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        for badge in (
            "[![cocoindex-code](https://img.shields.io/static/v1?label=&message=cocoindex-code&color=555&logo=github&logoColor=white)](https://github.com/cocoindex-io/cocoindex-code)",
            "[![caveman](https://img.shields.io/static/v1?label=&message=caveman&color=555&logo=github&logoColor=white)](https://github.com/JuliusBrussee/caveman)",
            "[![crawl4ai](https://img.shields.io/static/v1?label=&message=crawl4ai&color=555&logo=github&logoColor=white)](https://github.com/unclecode/crawl4ai)",
        ):
            self.assertIn(badge, readme)
        self.assertIn("api.securityscorecards.dev", readme)
        # The Codecov badge pin survives: still directly after CI.
        self.assertLess(readme.index("[![CI]"), readme.index("[![Codecov]"))

    def test_toc_and_expected_output(self):
        """The README contents list and expected-output block match the shipped state."""
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("## Contents", readme)
        self.assertIn("[Quick start](#quick-start)", readme)
        self.assertIn("Expected output", readme)
        self.assertIn(
            '{"search_cases": 2, "held_out_cases": 2, "valid": true, '
            '"contamination": {"worst_tier": "clean", "pairs": []}}',
            readme,
        )
        self.assertIn('"name": "chatml"', readme)

    def test_contributing_link(self):
        """The README links CONTRIBUTING.md."""
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("[CONTRIBUTING.md](CONTRIBUTING.md)", readme)

    def test_sbom_decision_documented(self):
        """The security guide names the manifest and the shipped SBOM format."""
        text = (REPO_ROOT / "docs" / "SECURITY.md").read_text(encoding="utf-8")
        self.assertIn("### Artifact manifest and SBOM", text)
        self.assertIn("artifact-manifest.json", text)
        self.assertIn("sbom.cdx.json", text)
        self.assertIn("CycloneDX", text)


if __name__ == "__main__":
    unittest.main()
