"""Wave-20 wiring/config pins (BH20-16/17/37).

The tools themselves were clean; the pins around them were not:
CI's mypy/bandit/ruff-over-tools steps had no pin at all, and
``|| true`` / ``if: false`` / ``continue-on-error`` / ``paths:``
filters evaded the substring pins that existed (5 caught / 22
evaded of 27 mutations). The mypy config pin asserted only
``strict is True`` while per-flag overrides, a ``tools.*``
ignore-errors override, ``exclude``, and a shadowing ``mypy.ini``
all weakened it silently (same class: ``ruff.toml``, ``.bandit``).

These pins parse the workflows and assert, per required step:
exact run command, no ``continue-on-error`` (step or job), no
step/job ``if`` gate, and trigger shape (push to main +
pull_request, no path filters). Config pins assert the full
mypy/ruff sections and the absence of shadowing config files.
Every helper is plant-tested in-memory below.
"""

from __future__ import annotations

import ast
import tomllib
import unittest
from pathlib import Path

from tests._test_conventions import nonempty_glob

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"

# (workflow, job) -> exact run commands that must appear as steps.
# A run entry matches a step whose run script equals it, or whose
# multi-line script contains it as a whole line (the diff-coverage
# step's script is multi-line; the gate line itself is exact, so
# appending ``|| true`` breaks the match).
_REQUIRED_STEPS: dict[tuple[str, str], tuple[str, ...]] = {
    ("ci.yml", "static"): (
        "ruff check model_protocol_lab tests examples tools",
        "ruff format --check model_protocol_lab tests examples tools",
        "mypy model_protocol_lab",
        "mypy -p tools",
    ),
    ("ci.yml", "security"): (
        "pip-audit --desc",
        "python tools/lock_hash_truth.py --check",
        "bandit -r model_protocol_lab/ -q",
        "bandit -r tools -q",
    ),
    ("ci.yml", "test"): (
        "coverage report --fail-under=95",
        'python tools/coverage_gate.py "$RUNNER_TEMP/coverage.json" --repo . --head "$GITHUB_SHA"',
        "python tools/diff_coverage_gate.py "
        '"$RUNNER_TEMP/coverage.json" --base "$base" --head "$GITHUB_SHA"',
    ),
    ("release-readiness.yml", "readiness"): (
        "ruff check model_protocol_lab tests examples tools",
        "ruff format --check model_protocol_lab tests examples tools",
        "mypy model_protocol_lab",
        "mypy -p tools",
        "bandit -r model_protocol_lab/ -q",
        "bandit -r tools -q",
    ),
    ("windows.yml", "windows-base"): (
        "python -m mypy model_protocol_lab",
        "python -m mypy -p tools",
    ),
}

# Workflows whose triggers must stay push-to-main + pull_request
# with no path filtering (a paths filter silently skips the gate
# for exactly the changes it guards).
_PUSH_WORKFLOWS = ("ci.yml", "windows.yml")


def _load_workflow(name: str) -> dict:
    import yaml

    document = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    assert isinstance(document, dict), name
    return document


def _triggers(document: dict) -> dict:
    # YAML 1.1 parses the bare key ``on`` as boolean True.
    triggers = document.get("on", document.get(True, {}))
    return triggers if isinstance(triggers, dict) else {}


def _workflow_violations(name: str, document: dict) -> list[str]:
    """Wiring violations in one parsed workflow document."""
    violations: list[str] = []
    triggers = _triggers(document)
    if name in _PUSH_WORKFLOWS:
        push = triggers.get("push") or {}
        if push.get("branches") != ["main"]:
            violations.append(f"{name}: push branches are not exactly [main]")
        if "pull_request" not in triggers:
            violations.append(f"{name}: pull_request trigger missing")
        for event in ("push", "pull_request"):
            config = triggers.get(event) or {}
            if isinstance(config, dict) and ("paths" in config or "paths-ignore" in config):
                violations.append(f"{name}: {event} carries a path filter")
    if name == "release-readiness.yml" and set(triggers) != {"workflow_dispatch"}:
        violations.append(f"{name}: triggers are not workflow_dispatch only")

    # Wave-20 lane-A lead: COVERAGE_RCFILE / COVERAGE_FORCE_CONFIG
    # env routes reshape the coverage denominator outside the
    # pinned config; no workflow env may carry a COVERAGE_ key.
    def _env_keys(node: object) -> list[str]:
        keys: list[str] = []
        if isinstance(node, dict):
            env = node.get("env")
            if isinstance(env, dict):
                keys.extend(str(key) for key in env)
            for value in node.values():
                keys.extend(_env_keys(value))
        elif isinstance(node, list):
            for value in node:
                keys.extend(_env_keys(value))
        return keys

    for key in _env_keys(document):
        if key.startswith("COVERAGE_"):
            violations.append(f"{name}: workflow env carries {key}")
    jobs = document.get("jobs") or {}
    for (workflow, job_name), required in _REQUIRED_STEPS.items():
        if workflow != name:
            continue
        job = jobs.get(job_name)
        if not isinstance(job, dict):
            violations.append(f"{name}: job {job_name} missing")
            continue
        if job.get("continue-on-error"):
            violations.append(f"{name}:{job_name}: job continue-on-error")
        if "if" in job:
            violations.append(f"{name}:{job_name}: job if gate")
        steps = job.get("steps") or []
        for command in required:
            matches = [
                step
                for step in steps
                if isinstance(step, dict)
                and isinstance(step.get("run"), str)
                and command in [line.strip() for line in step["run"].splitlines()]
            ]
            if len(matches) != 1:
                violations.append(
                    f"{name}:{job_name}: required step {command!r} found {len(matches)} times"
                )
                continue
            step = matches[0]
            if step.get("continue-on-error"):
                violations.append(f"{name}:{job_name}: {command!r} continue-on-error")
            if "if" in step:
                violations.append(f"{name}:{job_name}: {command!r} has an if gate")
    return violations


def _config_violations(pyproject: dict, root_entries: set[str]) -> list[str]:
    """Mypy/ruff/bandit config weakening violations (BH20-17/37)."""
    violations: list[str] = []
    tool = pyproject.get("tool", {})
    expected_mypy = {
        "python_version": "3.11",
        "strict": True,
        "warn_return_any": True,
        "warn_unused_configs": True,
        "warn_redundant_casts": True,
        "show_error_codes": True,
        "overrides": [
            {
                "module": [
                    "torch",
                    "transformers",
                    "transformers.*",
                    "tokenizers",
                    "tokenizers.*",
                    "jinja2",
                    "vllm",
                    "vllm.*",
                    "crawl4ai",
                ],
                "ignore_missing_imports": True,
            }
        ],
    }
    if tool.get("mypy") != expected_mypy:
        violations.append("tool.mypy section differs from the pinned strict config")
    expected_ruff = {
        "target-version": "py311",
        "line-length": 100,
        "lint": {
            "select": ["E", "F", "I", "B", "C4", "S", "SIM", "BLE", "UP"],
            "per-file-ignores": {
                "tests/*": ["S101", "S105", "S106", "S603"],
                "tools/*": ["S603", "S607"],
            },
        },
        "format": {"quote-style": "double"},
    }
    if tool.get("ruff") != expected_ruff:
        violations.append("tool.ruff section differs from the pinned config")
    if "bandit" in tool:
        violations.append("tool.bandit section present (unpinned bandit config)")
    # Shadowing config files each tool auto-reads ahead of (or
    # instead of) pyproject: mypy.ini beats pyproject entirely,
    # ruff.toml shadows it, .bandit skips are auto-read.
    for shadow in ("mypy.ini", ".mypy.ini", "ruff.toml", ".ruff.toml", ".bandit"):
        if shadow in root_entries:
            violations.append(f"shadowing config file present: {shadow}")
    return violations


def _local_ci_violations(source: str) -> list[str]:
    """local_ci static-lane label/scope violations (BH20-16)."""
    tree = ast.parse(source)
    violations: list[str] = []
    labels = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    for label in (
        "CI lint",
        "CI format",
        "type check",
        "type check (tools)",
        "Bandit",
        "Bandit (tools)",
    ):
        if label not in labels:
            violations.append(f"local_ci static lane label missing: {label}")
    scopes = [
        [element.value for element in node.elts if isinstance(element, ast.Constant)]
        for node in ast.walk(tree)
        if isinstance(node, ast.List)
        and [getattr(element, "value", None) for element in node.elts]
        == ["model_protocol_lab", "tests", "examples", "tools"]
    ]
    if not scopes:
        violations.append("local_ci ruff scope does not include tools")
    if '"mypy", "-p", "tools"' not in source and "'mypy', '-p', 'tools'" not in source:
        # AST form: the argv list elements as constants in order.
        argv_lists = [
            [getattr(element, "value", None) for element in node.elts]
            for node in ast.walk(tree)
            if isinstance(node, (ast.List, ast.Tuple))
        ]
        if ["mypy", "-p", "tools"] not in argv_lists:
            violations.append("local_ci mypy tools argv missing")
    return violations


class WorkflowWiringPinTests(unittest.TestCase):
    """Required gate steps exist, ungated, in every workflow."""

    def test_workflows_carry_required_steps_ungated(self) -> None:
        for name in ("ci.yml", "release-readiness.yml", "windows.yml"):
            with self.subTest(workflow=name):
                self.assertEqual(_workflow_violations(name, _load_workflow(name)), [])

    def test_workflow_pin_detects_weakening_plants(self) -> None:
        import copy

        base = _load_workflow("ci.yml")

        def mutated(mutator) -> list[str]:
            document = copy.deepcopy(base)
            mutator(document)
            return _workflow_violations("ci.yml", document)

        def find_step(document, job, command):
            for step in document["jobs"][job]["steps"]:
                if isinstance(step.get("run"), str) and command in step["run"]:
                    return step
            raise AssertionError(command)

        plants = {
            "delete mypy tools": lambda d: d["jobs"]["static"]["steps"].remove(
                find_step(d, "static", "mypy -p tools")
            ),
            "or-true bandit tools": lambda d: find_step(d, "security", "bandit -r tools").update(
                run="bandit -r tools -q || true"
            ),
            "drop tools from ruff": lambda d: find_step(d, "static", "ruff check").update(
                run="ruff check model_protocol_lab tests examples"
            ),
            "diff if false": lambda d: find_step(d, "test", "diff_coverage_gate").update(
                **{"if": False}
            ),
            "hash or-true": lambda d: find_step(d, "security", "lock_hash_truth").update(
                run="python tools/lock_hash_truth.py --check || true"
            ),
            "push paths filter": lambda d: _triggers(d)["push"].update(paths=["**.md"]),
            "coverage rcfile env": lambda d: d["jobs"]["test"].update(
                env={"COVERAGE_RCFILE": "evil.toml"}
            ),
            "job continue-on-error": lambda d: d["jobs"]["static"].update(
                **{"continue-on-error": True}
            ),
            "step continue-on-error": lambda d: find_step(d, "static", "mypy -p tools").update(
                **{"continue-on-error": True}
            ),
        }
        for label, mutator in plants.items():
            with self.subTest(plant=label):
                self.assertNotEqual(mutated(mutator), [], label)
        # Readiness/windows shapes.
        readiness = _load_workflow("release-readiness.yml")
        step = next(
            s for s in readiness["jobs"]["readiness"]["steps"] if s.get("run") == "mypy -p tools"
        )
        step["continue-on-error"] = True
        self.assertNotEqual(_workflow_violations("release-readiness.yml", readiness), [])
        windows = _load_workflow("windows.yml")
        step = next(
            s
            for s in windows["jobs"]["windows-base"]["steps"]
            if s.get("run") == "python -m mypy -p tools"
        )
        step["run"] = "python -m mypy -p tools || true"
        self.assertNotEqual(_workflow_violations("windows.yml", windows), [])


class ConfigPinTests(unittest.TestCase):
    """Full mypy/ruff config pinned; no shadowing config files."""

    def test_config_is_pinned_and_unshadowed(self) -> None:
        with (ROOT / "pyproject.toml").open("rb") as handle:
            pyproject = tomllib.load(handle)
        root_entries = {entry.name for entry in ROOT.iterdir()}
        self.assertEqual(_config_violations(pyproject, root_entries), [])

    def test_config_pin_detects_weakening_plants(self) -> None:
        import copy

        with (ROOT / "pyproject.toml").open("rb") as handle:
            base = tomllib.load(handle)
        root_entries = {entry.name for entry in ROOT.iterdir()}

        def mutated(mutator, entries=None) -> list[str]:
            document = copy.deepcopy(base)
            mutator(document)
            return _config_violations(document, entries or root_entries)

        plants = {
            "per-flag weakening": lambda d: d["tool"]["mypy"].update(
                disallow_untyped_defs=False, ignore_missing_imports=True
            ),
            "tools ignore-errors override": lambda d: d["tool"]["mypy"]["overrides"].append(
                {"module": ["tools.*"], "ignore_errors": True}
            ),
            "mypy exclude": lambda d: d["tool"]["mypy"].update(exclude="probe"),
            "warn flags off": lambda d: d["tool"]["mypy"].update(
                warn_return_any=False, warn_unused_configs=False
            ),
            "strict off": lambda d: d["tool"]["mypy"].update(strict=False),
            "ruff select emptied": lambda d: d["tool"]["ruff"]["lint"].update(select=[]),
            "ruff per-file ignores widened": lambda d: d["tool"]["ruff"]["lint"][
                "per-file-ignores"
            ].update({"model_protocol_lab/*": ["S"]}),
            "bandit section": lambda d: d["tool"].update(bandit={"skips": ["B603"]}),
        }
        for label, mutator in plants.items():
            with self.subTest(plant=label):
                self.assertNotEqual(mutated(mutator), [], label)
        for shadow in ("mypy.ini", ".mypy.ini", "ruff.toml", ".ruff.toml", ".bandit"):
            with self.subTest(shadow=shadow):
                self.assertNotEqual(_config_violations(base, root_entries | {shadow}), [], shadow)


class LocalCiWiringPinTests(unittest.TestCase):
    """local_ci static lane keeps its tools checks (BH20-16)."""

    def test_local_ci_static_lane_is_wired(self) -> None:
        source = (ROOT / "tools" / "local_ci.py").read_text(encoding="utf-8")
        self.assertEqual(_local_ci_violations(source), [])

    def test_local_ci_pin_detects_plants(self) -> None:
        source = (ROOT / "tools" / "local_ci.py").read_text(encoding="utf-8")
        for label, plant in {
            "delete type check tools label": source.replace(
                '"type check (tools)"', '"type check (renamed)"'
            ),
            "delete bandit tools label": source.replace('"Bandit (tools)"', '"Bandit (renamed)"'),
            "drop tools from scope": source.replace(
                'scope = ["model_protocol_lab", "tests", "examples", "tools"]',
                'scope = ["model_protocol_lab", "tests", "examples"]',
            ),
        }.items():
            with self.subTest(plant=label):
                self.assertNotEqual(plant, source, label)
                self.assertNotEqual(_local_ci_violations(plant), [], label)


if __name__ == "__main__":
    unittest.main()


class ToolsSurfacePinTests(unittest.TestCase):
    """Indirect subprocess/urlopen surfaces bandit cannot see.

    BH20-38: bandit flags neither ``runner=subprocess.run``
    defaults nor ``OPENER.open()``; argv/URL provenance at those
    sites was audited by hand (fixed argv, fixed hosts, no-redirect
    opener). The compensating mechanical control: no ``shell=True``
    and no dynamic ``getattr(subprocess, ...)`` anywhere in tools/,
    so the indirect surfaces cannot gain a shell or a dynamic
    entry point without failing here.
    """

    def test_no_shell_or_dynamic_subprocess_in_tools(self) -> None:
        offenders = []
        for path in sorted(nonempty_glob(ROOT / "tools", "*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.keyword)
                    and node.arg == "shell"
                    and isinstance(node.value, ast.Constant)
                    and node.value.value is True
                ):
                    offenders.append(f"{path.name}:{node.value.lineno} shell=True")
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "getattr"
                    and node.args
                    and isinstance(node.args[0], ast.Name)
                    and node.args[0].id == "subprocess"
                ):
                    offenders.append(f"{path.name}:{node.lineno} getattr(subprocess, ...)")
        self.assertEqual(offenders, [])
