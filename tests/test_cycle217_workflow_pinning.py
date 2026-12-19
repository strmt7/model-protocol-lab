"""Cycle 217: pin the workflow supply-chain hygiene the Scorecard
Pinned-Dependencies check enforces, so a future unpinned install
fails the suite instead of reappearing as a dashboard alert.

Rules pinned here (all verified against Scorecard v5.6.0 locally
during cycle 217, which scored Pinned-Dependencies 10/10 on this
tree):
- every pip install in a workflow run step is hash-pinned
  (``--require-hashes -r <file>`` with the file present in the
  tree) or a bare local install (``--no-deps -e .``,
  ``dist/*.whl``);
- every Dockerfile FROM image carries a digest (``@sha256:``);
- every ``uses:`` action reference is a full 40-hex SHA
  (Scorecard counts GitHub/third-party actions pinned separately);
- the findings guard workflow keeps Stratos's triggers and the
  security-events: read grant, and the fuzz workflow keeps its
  scheduled atheris run.

Fix round (cycle 217): the first hashed files were resolved on one
host (Linux / CPython 3.12), which silently produced two
cross-target defects CI caught — a pin whose Requires-Python
excludes a matrix interpreter can never install there, and a
marker-gated dependency of another platform never enters the
closure at all. The multi-target rules pinned below keep both
defect classes from returning:

- every pin block in a workflow-consumed hashed file carries at
  least two distinct hashes (a complete release set), except named
  single-file releases;
- build.txt carries the Windows marker deps its parents gate
  (colorama for build, pywin32-ctypes for keyring);
- dev-hf.txt marker-splits the pins whose latest releases exclude
  Python 3.11 (numpy, networkx) into >=3.12 / <3.12 branches.

Wave-16 hardening (BH16-4/10/14/15/34/37/39): the guards were
form-only in ways a plant-and-check sweep proved evadable — the
multi-hash rule never saw the two wrapper-only locks, the pip
guard was a per-line regex (chained, flagged, subprocess and
``.yaml`` installs all slipped past), action SHAs were checked
for shape but not identity, ``-r`` targets for existence but not
identity, and the lock parser silently misread extras, ``>=``
pins, short/uppercase hashes and duplicates. The guards below
tokenize run scripts, pin the reviewed action SHA+comment pairs
and per-workflow ``-r`` sets, parse locks with the strict shared
parser, and extend the multi-hash rule to every lock, with the
single-file exception derived from the recorded PyPI truth
(``tools/requirements/hash_truth.json``) instead of a hand-kept
allowlist.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from packaging.markers import Marker, default_environment

from tools.lock_hash_truth import LOCK_FILES, parse_lock

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = sorted(
    list((REPO_ROOT / ".github" / "workflows").glob("*.yml"))
    + list((REPO_ROOT / ".github" / "workflows").glob("*.yaml"))
)

# Reviewed action pins: action -> (commit SHA, version comment).
# A bump updates this map deliberately; a swapped SHA or a
# drifted comment fails instead of passing as "pinned to a SHA".
_EXPECTED_ACTIONS = {
    "actions/attest": ("1e69f48acb82d1966a394da916b4c1698aa569d6", "v4.2.2"),
    "actions/checkout": ("3d3c42e5aac5ba805825da76410c181273ba90b1", "v7.0.1"),
    "actions/dependency-review-action": ("bbc44d14a204704ccc493733616cd1e93a0321ec", "v5.0.1"),
    "actions/deploy-pages": ("368f82528645a54fb793d4d04e342629a3f51346", "v5.0.1"),
    "actions/download-artifact": ("9000827ccba6bdab643e8b6fd33ac0654aef8333", "v8.0.2"),
    "actions/setup-python": ("6d4fd22b20465ccc0f7354476588e8df7c9ca0e0", "v7.1.0"),
    "actions/upload-artifact": ("cf430e030ddbb5b0abf93d22962f4752f3646cd9", "v7.0.2"),
    "actions/upload-pages-artifact": ("fc324d3547104276b827a68afc52ff2a11cc49c9", "v5.0.0"),
    "codecov/codecov-action": ("303a32d7a59b442fa8d48b6a1cc6825c09c847a5", "v7.1.1"),
    "github/codeql-action/analyze": ("915412ff23e8b7659517e607487dbeae018f2934", "v4.39.5"),
    "github/codeql-action/init": ("915412ff23e8b7659517e607487dbeae018f2934", "v4.39.5"),
    "github/codeql-action/upload-sarif": ("915412ff23e8b7659517e607487dbeae018f2934", "v4.39.5"),
    "ossf/scorecard-action": ("23f22cd43608bae7a1f1fa2603d7314dee9538a5", "v2.6.0"),
    "pypa/gh-action-pypi-publish": ("7245906fb61fa33a13554f9d5fb856fe61758086", "release/v1"),
}

# The exact hashed-install files each workflow may consume: a
# swapped -r target (dev.txt -> pip.txt) is a different install,
# not an equivalent one.
_EXPECTED_R_FILES = {
    "ci.yml": [
        "tools/requirements/audit.txt",
        "tools/requirements/build.txt",
        "tools/requirements/dev-hf.txt",
        "tools/requirements/dev.txt",
        "tools/requirements/pip-setuptools.txt",
        "tools/requirements/pip.txt",
    ],
    "codeql.yml": [],
    "dependency-review.yml": [],
    "docs.yml": ["requirements-docs.txt", "tools/requirements/pip.txt"],
    "findings-guard.yml": [],
    "fuzz.yml": ["tools/requirements/fuzz.txt"],
    "gitleaks.yml": [],
    "release-readiness.yml": [
        "tools/requirements/audit.txt",
        "tools/requirements/dev-hf.txt",
        "tools/requirements/dev.txt",
        "tools/requirements/pip-setuptools.txt",
        "tools/requirements/pip.txt",
    ],
    "release.yml": [
        "tools/requirements/build.txt",
        "tools/requirements/pip-setuptools.txt",
        "tools/requirements/pip.txt",
    ],
    "scorecard.yml": [],
    "smoke.yml": [
        "tools/requirements/build.txt",
        "tools/requirements/pip-setuptools.txt",
        "tools/requirements/pip.txt",
    ],
    "windows.yml": ["tools/requirements/dev-hf.txt", "tools/requirements/pip.txt"],
    "zizmor.yml": ["tools/requirements/zizmor.txt"],
}

_PIP_INSTALL_RE = re.compile(r"(?:python3?\s+-m\s+)?pip(?:\s+--?[\w][\w-]*(?:=\S+)?)*\s+install\b")
_PIP_LIST_RE = re.compile(r"['\"]pip['\"]\s*,\s*['\"]install['\"]")
_R_FILE_RE = re.compile(r"-r\s*(\S+\.txt)")


def _load_yaml(path):
    """Load a YAML file (the workflow under audit) with yaml.safe_load."""
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _triggers(doc):
    # PyYAML (YAML 1.1) parses the `on:` key as boolean True.
    """Return the workflow's trigger map (YAML parses the on key as True)."""
    return doc.get(True, doc.get("on", {}))


def _run_steps(doc):
    """Collect every run step across all jobs in the workflow."""
    for job in (doc.get("jobs") or {}).values():
        for step in job.get("steps") or []:
            run = step.get("run")
            if isinstance(run, str):
                yield run


def _install_segments(run: str) -> list[str]:
    """Split a run script into install-bearing command segments.

    Continuation lines are joined first, then the script is split
    on shell command separators so a chained second install
    cannot hide behind the first one's flags. Subprocess
    list-form installs (``['pip', 'install', ...]``) are returned
    as their own segments.
    """
    joined = run.replace("\\\n", " ")
    segments = [part for part in re.split(r"&&|\|\||;|\n", joined) if part.strip()]
    installs = []
    for segment in segments:
        if _PIP_INSTALL_RE.search(segment):
            installs.append(segment)
        for match in _PIP_LIST_RE.finditer(segment):
            installs.append(segment[match.start() :])
    return installs


def _segment_is_pinned(segment: str) -> tuple[bool, str | None]:
    """Judge one install segment: hashed -r file, or a local install."""
    if "--require-hashes" in segment:
        match = _R_FILE_RE.search(segment)
        if match is None:
            return False, None
        return (REPO_ROOT / match.group(1)).is_file(), match.group(1)
    if "--no-deps" in segment and ("-e ." in segment or "dist/*.whl" in segment):
        return True, None
    if "dist/*.whl" in segment:
        return True, None
    return False, None


class WorkflowPinningTests(unittest.TestCase):
    """Workflow pinning audits: every action is pinned and every workflow parses."""

    def test_every_workflow_pip_install_is_hash_pinned_or_local(self):
        """No workflow may install a remote package without hashes."""
        for path in WORKFLOWS:
            doc = _load_yaml(path)
            r_files: set[str] = set()
            for run in _run_steps(doc):
                for segment in _install_segments(run):
                    pinned, r_file = _segment_is_pinned(segment)
                    self.assertTrue(
                        pinned,
                        f"{path.name}: unpinned pip install segment: {segment.strip()!r}",
                    )
                    if r_file is not None:
                        r_files.add(r_file)
            self.assertEqual(
                sorted(r_files),
                _EXPECTED_R_FILES.get(path.name, []),
                f"{path.name}: hashed-install file set drifted",
            )

    def test_dockerfile_images_pinned_by_digest(self):
        """Container images must carry a digest, not just a tag."""
        for path in REPO_ROOT.glob(".clusterfuzzlite/Dockerfile"):
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.startswith("FROM "):
                    self.assertIn("@sha256:", line, f"{path}: unpinned image: {line}")

    def test_every_action_reference_is_the_reviewed_sha(self):
        """Action references are the reviewed SHA+comment pairs.

        Shape alone (40 hex chars) proves "pinned to a SHA", not
        "pinned to the reviewed SHA": a swapped SHA with a
        drifted comment must fail (BH16-34). Job-level reusable
        ``uses:`` references are audited too.
        """
        seen: set[str] = set()
        uses_re = re.compile(r"uses:\s*(\S+?)@(\S+?)(?:\s*#\s*(\S+))?\s*$")
        for path in WORKFLOWS:
            for line in path.read_text(encoding="utf-8").splitlines():
                match = uses_re.search(line.strip())
                if match is None:
                    continue
                action, ref, comment = match.group(1), match.group(2), match.group(3)
                if action.startswith("./"):
                    continue
                seen.add(action)
                self.assertIn(action, _EXPECTED_ACTIONS, f"{path.name}: unreviewed action {action}")
                expected_sha, expected_comment = _EXPECTED_ACTIONS[action]
                self.assertEqual(
                    ref, expected_sha, f"{path.name}: {action} is not at the reviewed SHA"
                )
                self.assertEqual(
                    comment,
                    expected_comment,
                    f"{path.name}: {action} version comment drifted from its SHA",
                )
        self.assertEqual(seen, set(_EXPECTED_ACTIONS), "reviewed action map has stale rows")

    def test_findings_guard_workflow_shape(self):
        """Guard waits for processing with only the required read grants."""
        from tools.release_policy import FINDINGS_GUARD_STEP

        doc = _load_yaml(REPO_ROOT / ".github" / "workflows" / "findings-guard.yml")
        on = _triggers(doc)
        self.assertIn("main", (on.get("push") or {}).get("branches") or [])
        self.assertIn("schedule", on)
        self.assertIn("workflow_dispatch", on)
        permissions = doc.get("permissions") or {}
        self.assertEqual(
            permissions, {"contents": "read", "security-events": "read", "checks": "read"}
        )
        steps = doc["jobs"]["findings-guard"]["steps"]
        gate = [step for step in steps if step.get("name") == FINDINGS_GUARD_STEP]
        self.assertEqual(len(gate), 1)
        self.assertIn("python tools/findings_guard.py --wait-for-analysis 720", gate[0]["run"])
        self.assertIn('--codeql-receipt "$RUNNER_TEMP/codeql-receipt.json"', gate[0]["run"])
        upload = next(step for step in steps if step.get("name") == "Upload the CodeQL observation")
        self.assertIn(f"steps.{gate[0]['id']}.outcome == 'failure'", upload["if"])
        self.assertIn("!cancelled()", upload["if"])
        self.assertIs(upload["continue-on-error"], True)
        self.assertTrue(upload["uses"].startswith("actions/upload-artifact@"))
        self.assertEqual(upload["with"]["name"], "codeql-receipt-${{ github.run_attempt }}")
        self.assertEqual(upload["with"]["path"], "${{ runner.temp }}/codeql-receipt.json")

    def test_fuzz_workflow_shape(self):
        """Fuzz job keeps its schedule and bounded atheris run."""
        doc = _load_yaml(REPO_ROOT / ".github" / "workflows" / "fuzz.yml")
        on = _triggers(doc)
        self.assertIn("schedule", on)
        self.assertIn("workflow_dispatch", on)
        runs = list(_run_steps(doc))
        self.assertTrue(any("fuzz_parse_results.py" in run for run in runs))
        self.assertTrue(any("--require-hashes" in run for run in runs))


def _truth() -> dict:
    """Load the recorded PyPI hash truth manifest."""
    from tools.lock_hash_truth import load_manifest

    return load_manifest(REPO_ROOT / "tools" / "requirements" / "hash_truth.json")


def _marker_env(sys_platform: str, platform_system: str, os_name: str) -> dict:
    """A marker environment for one target platform."""
    env = default_environment()
    env.update(
        {
            "sys_platform": sys_platform,
            "platform_system": platform_system,
            "os_name": os_name,
        }
    )
    return env


class HashedRequirementsMultiTargetTests(unittest.TestCase):
    """Hashed requirements install on every CI target: each interpreter and platform."""

    def test_pin_blocks_carry_complete_hash_sets(self):
        """Each pinned release lists its complete hash set.

        Scope is every lock (BH16-4): the wrapper-only locks
        have no CI install leg, so this guard is their only
        pre-push completeness check. A release whose recorded
        PyPI truth carries exactly one distribution file is
        complete with one hash; every other pin must carry at
        least two, and the count must equal the recorded set
        size (the full equality pin lives in cycle 228).
        """
        truth = _truth()["releases"]
        for path in LOCK_FILES:
            pins = parse_lock(path)
            self.assertTrue(pins, f"{path.name}: no pins parsed")
            for pin in pins:
                key = f"{pin['name']}=={pin['version']}"
                self.assertIn(key, truth, f"{path.name}: {key} has no recorded PyPI truth")
                recorded = len(set(truth[key]["files"].values()))
                if recorded == 1:
                    self.assertEqual(
                        len(pin["hashes"]), 1, f"{path.name}: {key} single-file release drift"
                    )
                else:
                    self.assertGreaterEqual(
                        len(pin["hashes"]),
                        2,
                        f"{path.name}: {key} carries {len(pin['hashes'])} hash(es); "
                        "a complete release set has one per distribution file",
                    )
                    self.assertEqual(
                        len(pin["hashes"]),
                        recorded,
                        f"{path.name}: {key} hash count != recorded PyPI file count",
                    )

    def test_build_txt_carries_windows_marker_deps(self):
        """Deps gated to Windows by their parents appear with win markers.

        build requires colorama only on os_name == "nt" and keyring
        requires pywin32-ctypes only on sys_platform == "win32"; a
        resolution produced on Linux never activates those markers,
        so without these lines the Windows smoke leg resolves two
        requirements the hashed file does not pin (cycle-217 fix).
        The markers are evaluated, not substring-matched (BH16-10):
        ``os_name == "NT"`` contains the gate name yet never fires
        on Windows.
        """
        pins = parse_lock(REPO_ROOT / "tools" / "requirements" / "build.txt")
        by_name = {pin["name"]: pin for pin in pins}
        windows = _marker_env("win32", "Windows", "nt")
        linux = _marker_env("linux", "Linux", "posix")
        for dep in ("colorama", "pywin32-ctypes"):
            self.assertIn(dep, by_name, f"build.txt is missing the Windows dep {dep}")
            marker = Marker(by_name[dep]["marker"])
            self.assertTrue(
                marker.evaluate(windows), f"build.txt: {dep} marker does not fire on Windows"
            )
            self.assertFalse(marker.evaluate(linux), f"build.txt: {dep} marker fires on Linux")
            self.assertTrue(by_name[dep]["hashes"], f"build.txt: {dep} carries no hashes")

    def test_dev_hf_python_version_split_pins(self):
        """Pins whose latest releases exclude 3.11 are marker-split.

        numpy 2.5.x and networkx 3.7 declare Requires-Python >=3.12,
        so a single exact pin can never install on the matrix's 3.11
        leg. Each carries a >=3.12 branch (the latest pin) and a
        <3.12 branch (the newest release still admitting 3.11), and
        the older branch must sort below the latest (cycle-217 fix).
        Markers compare in normalized form, so a single-quoted
        marker (valid PEP 508) is the same branch, not a failure.
        """
        from packaging.version import Version

        pins = parse_lock(REPO_ROOT / "tools" / "requirements" / "dev-hf.txt")
        for name in ("numpy", "networkx"):
            branches = [(pin["version"], pin["marker"]) for pin in pins if pin["name"] == name]
            self.assertEqual(len(branches), 2, f"dev-hf.txt: {name} must have two marker branches")
            by_marker = {str(Marker(marker)): version for version, marker in branches}
            latest = by_marker.get('python_version >= "3.12"')
            legacy = by_marker.get('python_version < "3.12"')
            self.assertIsNotNone(latest, f"dev-hf.txt: {name} lost its >=3.12 branch")
            self.assertIsNotNone(legacy, f"dev-hf.txt: {name} lost its <3.12 branch")
            assert latest is not None and legacy is not None
            self.assertLess(
                Version(legacy),
                Version(latest),
                f"dev-hf.txt: {name} <3.12 branch must be the older release",
            )


if __name__ == "__main__":
    unittest.main()
