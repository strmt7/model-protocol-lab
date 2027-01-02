"""Bind a candidate commit on main to the required GitHub Actions evidence.

The maintainer can read one receipt for the candidate version, workflow
runs and their required jobs. Both release workflows use API mode with
read-only permissions. Each lane uses its latest eligible main run for
that commit, including an in-flight or unsuccessful run. The artifact
build and installed tests have their own downstream records.

The rehearsal-only --evidence-json mode evaluates a saved bundle with
the same rules. The recorded repository, SHA, workflow, and run and job
bindings describe the source of the evidence. Authentication of a saved
bundle depends on how it was acquired. Missing evidence rejects with
exit 1, and unreadable evidence fails closed with exit 2.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import tomllib
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING or __package__:
    from tools.github_http import OPENER
    from tools.json_input import decode_json
else:
    from github_http import OPENER
    from json_input import decode_json

API_ROOT = "https://api.github.com"
DEFAULT_REPO = "strmt7/model-protocol-lab"
USER_AGENT = "model-protocol-lab-release-policy/1.0"

# Evidence keys mapped to the workflow files that produce them.
REQUIRED_WORKFLOWS: dict[str, str] = {
    "ci": "ci.yml",
    "secret_scan": "gitleaks.yml",  # nosec B105 -- workflow filename
    "codeql": "codeql.yml",
    "findings_guard": "findings-guard.yml",
    "windows": "windows.yml",
    "smoke": "smoke.yml",
    "docs": "docs.yml",
    "scorecard": "scorecard.yml",
    # The workflow-security lint is inside the release fence
    # (movement review 2026-12-16): its workflow now runs on
    # every main push, so a candidate SHA always carries a run.
    "zizmor": "zizmor.yml",
}
REQUIRED_CI_JOB = "dependency and static security audit"
FINDINGS_GUARD_JOB = "findings guard (CodeQL + DeepSource thresholds)"
FINDINGS_GUARD_STEP = "enforce findings thresholds after CodeQL processing"
REQUIRED_JOBS = {
    "ci": (
        "lint and typecheck (no optional deps)",
        REQUIRED_CI_JOB,
        "build and twine check",
        "tests (Python 3.11, hashed dev-hf lock)",
        "tests (Python 3.12, hashed dev-hf lock)",
        "tests (Python 3.13, hashed dev-hf lock)",
    ),
    "secret_scan": ("gitleaks (history scan)",),
    "codeql": ("CodeQL (Python)",),
    "findings_guard": (FINDINGS_GUARD_JOB,),
    "windows": ("windows base layer (Python 3.12)",),
    "smoke": ("smoke (ubuntu-latest)", "smoke (macos-latest)", "smoke (windows-latest)"),
    "docs": ("build site (mkdocs --strict)",),
    "scorecard": ("Scorecard analysis",),
    "zizmor": ("zizmor (workflow security lint)",),
}
_MAIN_EVENTS = frozenset({"push", "schedule", "workflow_dispatch"})

_SHA_PATTERN = re.compile(r"[0-9a-f]{40}")
_VERSION_PATTERN = re.compile(r"^__version__ = \"([^\"]+)\"", re.MULTILINE)


class PolicyError(RuntimeError):
    """Evidence could not be obtained at all (distinct from rejection)."""


def _from_main(event: Any, branch: Any, repository: Any, expected_repo: str) -> bool:
    return (
        branch == "main"
        and isinstance(repository, str)
        and repository.casefold() == expected_repo.casefold()
        and isinstance(event, str)
        and event in _MAIN_EVENTS
    )


def _job_rejections(
    key: str, jobs: list[dict[str, Any]] | None, run: dict[str, Any], sha: str
) -> list[str]:
    run_id = run["id"]
    if jobs is None:
        return [f"absent: {key} job list for run {run_id} is unavailable"]
    reasons = [
        f"unbound: {key} job {job.get('name')!r} does not belong to run {run_id} at {sha}"
        for job in jobs
        if not job_matches_run(job, run, sha)
    ]
    # A bound job outside the required set that failed (or never
    # completed) is evidence against the candidate, not noise
    # (movement review 2026-12-16): continue-on-error jobs can
    # fail inside a successful run. Skipped/neutral extras stay
    # admissible -- conditional jobs legitimately skip.
    reasons.extend(
        f"job-not-success: {key} job {job.get('name')!r} concluded {job.get('conclusion')}"
        for job in jobs
        if job.get("name") not in REQUIRED_JOBS[key]
        and job_matches_run(job, run, sha)
        and (
            job.get("status") != "completed"
            or job.get("conclusion") not in ("success", "skipped", "neutral")
        )
    )
    for name in REQUIRED_JOBS[key]:
        matches = [job for job in jobs if job.get("name") == name]
        if len(matches) != 1:
            label = "absent" if not matches else "duplicate"
            reasons.append(f"{label}: {key} needs exactly one job {name!r} in run {run_id}")
        elif matches[0].get("status") != "completed":
            reasons.append(f"incomplete: {key} job {name!r} has status {matches[0].get('status')}")
        elif matches[0].get("conclusion") != "success":
            reasons.append(
                f"job-not-success: {key} job {name!r} concluded {matches[0].get('conclusion')}"
            )
        elif name == FINDINGS_GUARD_JOB:
            steps = [
                step for step in matches[0].get("steps", []) if step["name"] == FINDINGS_GUARD_STEP
            ]
            if not steps:
                reasons.append(f"absent: findings_guard needs step {FINDINGS_GUARD_STEP!r}")
            elif len(steps) != 1 or (steps[0]["status"], steps[0]["conclusion"]) != (
                "completed",
                "success",
            ):
                reasons.append(f"step-not-success: findings_guard step {FINDINGS_GUARD_STEP!r}")
    return reasons


# Both stable CPU release sources pin setuptools 78.1.1, excluding the
# reported fixed versions. Functional CPU evidence does not clear this
# separate dependency admission fence.
_NATIVE_BLOCKED_RELEASES = frozenset({"0.33.0", "0.34.0"})
_NATIVE_SCOPE_DETAILS = {
    "excluded": "native_dependency_not_shipped",
    "blocked": "setuptools_78_1_1_advisories",
    "unqualified": "native_runtime_not_reviewed",
    "unavailable": "project_metadata_unavailable",
}
_REQ_NAME = re.compile(r"^\s*([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)")
_NATIVE_CANONICAL = frozenset({"vllm", "vllm-cpu", "vllm-gpu", "vllm-cuda"})


def _is_native_name(canonical: str | None) -> bool:
    """True for the blocked closure's declared names (lead L1).

    The ``vllm-*`` namespace is the vLLM ecosystem's own: wrapper
    and platform-plugin distributions (vllm-metal, vllm-ascend,
    vllm-omni, vllm-tpu, vllm-rocm, vllm-xpu, ...) pull the
    blocked closure when declared directly, so any declared
    ``vllm-*`` name fails closed as unqualified until reviewed,
    exactly like the enumerated cpu/gpu/cuda spellings. The cost
    is stated: an unrelated ``vllm-*`` distribution would also
    need review before it could read excluded. Transitive
    (undeclared) wrappers stay outside this declared-name fence
    under the accepted bound in ``_canonical_name``.
    """
    return canonical is not None and (
        canonical in _NATIVE_CANONICAL or canonical.startswith("vllm-")
    )


_NATIVE_PIN = re.compile(r"^\s*==\s*(0\.33\.0|0\.34\.0)\s*$")


def _canonical_name(req: str) -> str | None:
    """PEP 503 canonical distribution name of a requirement, or None.

    Separator runs canonicalize (``vllm--cpu`` == ``vllm-cpu``), so
    respelling the blocked closure cannot read as excluded (BH19-5).
    Transitive/wrapper dependencies stay outside this declared-name
    fence by explicit accept: the hash-pinned locks and diff review
    bind the closure; this fence guards the declared serve extra.
    """
    match = _REQ_NAME.match(req)
    if match is None:
        return None
    return re.sub(r"[-_.]+", "-", match.group(1)).lower()


def _is_native(req: str) -> bool:
    return _is_native_name(_canonical_name(req))


def _native_scope_record(status: str, release: str | None = None) -> dict[str, str | None]:
    """Return a fixed-vocabulary native dependency scope observation.

    Parameters
    ----------
    status
        One of the closed native dependency scope labels.
    release
        Known blocked native release, or None for other observations.

    Returns
    -------
    dict[str, str | None]
        The selected status, release and corresponding detail label.
    """
    return {"status": status, "release": release, "detail": _NATIVE_SCOPE_DETAILS[status]}


_PEP508_SHAPE = re.compile(
    r"^\s*[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?"
    r"\s*(?:\[[A-Za-z0-9._-]+(?:\s*,\s*[A-Za-z0-9._-]+)*\])?"
    r"\s*(?:@\s*\S+|(?:===|==|!=|<=|>=|<|>|~=)\s*[^,;\s]+"
    r"(?:\s*,\s*(?:===|==|!=|<=|>=|<|>|~=)\s*[^,;\s]+)*|\([^)]*\))?"
    r"\s*(?:;.*)?$"
)


def _source_redirection_present(document: dict[str, object]) -> bool:
    """True when a tool table redirects a dependency's source (B22-7).

    The declared-name fence binds names in dependency lists; a
    source table (``tool.uv.sources``, a poetry git/path/url
    dependency value, pdm resolution overrides, flit requires) can
    install native code under an innocent declared name in a
    uv/poetry/pdm/flit-resolved environment while the fence reads
    ``excluded``. Any such table is unqualified until reviewed --
    including one naming no declared dependency today, because it
    also redirects transitive resolution. A non-setuptools build
    backend is the same class: backend code can inject what the
    declared lists never name (census binds the generator, this
    fence must not read ``excluded`` either).
    """
    build_system = document.get("build-system", {})
    if isinstance(build_system, dict):
        backend = build_system.get("build-backend")
        if backend is not None and backend != "setuptools.build_meta":
            return True
    tool = document.get("tool", {})
    if not isinstance(tool, dict):
        return True
    uv = tool.get("uv", {})
    if isinstance(uv, dict) and (
        uv.get("sources") or uv.get("index") or uv.get("dependency-metadata")
    ):
        # BH26-21: a [[tool.uv.index]] table redirects resolution
        # to another index under innocent declared names, exactly
        # like uv.sources; it must not read excluded.
        # BH30-14: [[tool.uv.dependency-metadata]] overrides
        # another distribution's metadata -- a requires-dist
        # there injects the blocked pin into uv resolution under
        # an innocent declared name (proven live offline), so
        # any non-empty table is unqualified until reviewed,
        # whatever its requires-dist names today.
        return True
    if isinstance(uv, dict):
        # BH28-14: the index-redirection settings are the same
        # redirection in scalar/list spelling -- index-url,
        # extra-index-url and find-links, at [tool.uv] and under
        # [tool.uv.pip] (validity measured against uv itself);
        # unscanned, they read excluded while [[tool.uv.index]]
        # read unqualified.
        pip = uv.get("pip", {})
        for table in (uv, pip if isinstance(pip, dict) else {}):
            if any(table.get(key) for key in ("index-url", "extra-index-url", "find-links")):
                return True
    pdm = tool.get("pdm", {})
    if isinstance(pdm, dict):
        if pdm.get("source"):
            return True
        resolution = pdm.get("resolution", {})
        if isinstance(resolution, dict) and resolution.get("overrides"):
            return True
    flit = tool.get("flit", {})
    if isinstance(flit, dict):
        metadata = flit.get("metadata", {})
        if isinstance(metadata, dict) and (
            metadata.get("requires")
            # B27-1: the sibling placements declare dependencies
            # into the same flit-resolved environment as requires;
            # unscanned, a native pin there read excluded.
            or metadata.get("requires-extra")
            or metadata.get("dev-requires")
        ):
            return True
    poetry = tool.get("poetry", {})
    if isinstance(poetry, dict):
        if poetry.get("source"):
            # BH26-21: [[tool.poetry.source]] is an index table.
            return True
        tables = [
            poetry.get("dependencies", {}),
            poetry.get("dev-dependencies", {}),
            # BH28-15: requires-plugins installs on poetry install
            # with dependency syntax; a git/path/url/source value
            # there redirects exactly like one in dependencies.
            poetry.get("requires-plugins", {}),
        ]
        group = poetry.get("group", {})
        if isinstance(group, dict):
            tables.extend(
                table.get("dependencies", {}) for table in group.values() if isinstance(table, dict)
            )
        for table in tables:
            if isinstance(table, dict):
                for value in table.values():
                    if isinstance(value, dict) and {"git", "path", "url", "source"} & set(value):
                        # BH26-21: source = "..." selects a non-default
                        # index for an innocent declared name.
                        return True
        extras = poetry.get("extras", {})
        if isinstance(extras, dict):
            for members in extras.values():
                if isinstance(members, list) and any(
                    isinstance(member, str) and _is_native_name(_canonical_name(member))
                    for member in members
                ):
                    return True
    # BH29-9: unlike the other tools' placements, setuptools
    # cmdclass/ext-modules execute under the enforced setuptools
    # backend itself -- a cmdclass hook runs at build time and
    # ext-modules builds native code -- so neither may read
    # excluded while its sibling placements read unqualified.
    # BH30-17: package-data/data-files ship prebuilt files
    # (a native .so proven in a scratch wheel) under the same
    # backend; presence is the fence, as with cmdclass -- a
    # pattern-level native-suffix scan would be evaded by
    # wildcard spellings, and any shipped payload is unreviewed
    # until qualified. The finalize_distribution_options entry
    # point is the same class: a hook setuptools runs in
    # downstream builds.
    setuptools = tool.get("setuptools", {})
    if isinstance(setuptools, dict) and (
        setuptools.get("cmdclass")
        or setuptools.get("ext-modules")
        or setuptools.get("package-data")
        or setuptools.get("data-files")
    ):
        return True
    project = document.get("project", {})
    if isinstance(project, dict):
        entry_points = project.get("entry-points", {})
        if isinstance(entry_points, dict) and entry_points.get(
            "setuptools.finalize_distribution_options"
        ):
            return True
    return False


def _native_dependency_scope(text: str | None) -> dict[str, str | None]:
    """Determine whether exact candidate package metadata ships an unqualified native dependency.

    Parameters
    ----------
    text
        Candidate pyproject.toml read from the same GitHub commit as the
        version and workflow evidence, or None when unavailable.

    Returns
    -------
    dict[str, str | None]
        Excluded, blocked, unqualified or unavailable native dependency
        scope. All declared project dependency lists are checked; a new
        native version or direct reference requires an explicit reviewed
        qualification rather than being inferred safe.

    Raises
    ------
    PolicyError
        Candidate project metadata is not valid TOML.
    """
    if text is None:
        return _native_scope_record("unavailable")
    try:
        document = tomllib.loads(text)
        project = document.get("project")
    except tomllib.TOMLDecodeError as exc:
        raise PolicyError("candidate pyproject.toml could not be parsed") from exc
    if type(project) is not dict:
        return _native_scope_record("unavailable")
    dynamic = project.get("dynamic", [])
    if (
        type(dynamic) is not list
        or any(type(field) is not str for field in dynamic)
        or {"dependencies", "optional-dependencies"} & set(dynamic)
    ):
        return _native_scope_record("unqualified")
    optional = project.get("optional-dependencies", {})
    if type(optional) is not dict:
        return _native_scope_record("unqualified")
    build_system = document.get("build-system", {})
    if type(build_system) is not dict:
        return _native_scope_record("unqualified")
    if "backend-path" in build_system:
        # A local backend is code that can inject dependencies the
        # declared lists never name (composes with census binding).
        return _native_scope_record("unqualified")
    dependency_groups = document.get("dependency-groups", {})
    if type(dependency_groups) is not dict:
        return _native_scope_record("unqualified")
    groups = [
        project.get("dependencies", []),
        *optional.values(),
        build_system.get("requires", []),
        *dependency_groups.values(),
    ]
    # Other tools' dependency placements (B21-8): uv override/
    # constraint/dev lists can force or add a native runtime in
    # resolved environments; poetry/pdm/hatch declare their own.
    # Targeted placements only -- a blanket [tool] walk would
    # false-positive on linter prose naming the package.
    tool = document.get("tool", {})
    if type(tool) is not dict:
        return _native_scope_record("unqualified")
    uv = tool.get("uv", {})
    if type(uv) is not dict:
        return _native_scope_record("unqualified")
    for key in (
        "dev-dependencies",
        "override-dependencies",
        "constraint-dependencies",
        # B27-2: build constraints resolve the build environment
        # exactly like constraint-dependencies resolves the
        # runtime one; unscanned, a native pin there read
        # excluded while its sibling read blocked.
        "build-constraint-dependencies",
    ):
        if key in uv:
            groups.append(uv[key])
    pdm = tool.get("pdm", {})
    if type(pdm) is not dict:
        return _native_scope_record("unqualified")
    pdm_dev = pdm.get("dev-dependencies", {})
    if type(pdm_dev) is not dict:
        return _native_scope_record("unqualified")
    groups.extend(pdm_dev.values())
    hatch = tool.get("hatch", {})
    if type(hatch) is not dict:
        return _native_scope_record("unqualified")
    hatch_envs = hatch.get("envs", hatch.get("env", {}))
    if type(hatch_envs) is not dict:
        return _native_scope_record("unqualified")
    for env in hatch_envs.values():
        if type(env) is not dict:
            return _native_scope_record("unqualified")
        if "dependencies" in env:
            groups.append(env["dependencies"])
        if "extra-dependencies" in env:
            # BH26-21: hatch extra-dependencies install into the
            # env exactly like dependencies; unscanned, a native
            # pin there read excluded.
            groups.append(env["extra-dependencies"])
    # BH28-15: hatch build-hook and build-target dependencies
    # are installed into each build environment, exactly like
    # the env placements above; unscanned, a native pin there
    # read excluded while its env sibling read blocked.
    hatch_build = hatch.get("build", {})
    if type(hatch_build) is not dict:
        return _native_scope_record("unqualified")
    hatch_hooks = hatch_build.get("hooks", {})
    hatch_targets = hatch_build.get("targets", {})
    if type(hatch_hooks) is not dict or type(hatch_targets) is not dict:
        return _native_scope_record("unqualified")
    hatch_build_tables = list(hatch_hooks.values())
    for target in hatch_targets.values():
        if type(target) is not dict:
            return _native_scope_record("unqualified")
        hatch_build_tables.append(target)
        target_hooks = target.get("hooks", {})
        if type(target_hooks) is not dict:
            return _native_scope_record("unqualified")
        hatch_build_tables.extend(target_hooks.values())
    for table in hatch_build_tables:
        if type(table) is not dict:
            return _native_scope_record("unqualified")
        if "dependencies" in table:
            groups.append(table["dependencies"])
    poetry_names: list[str] = []
    poetry = tool.get("poetry", {})
    if type(poetry) is not dict:
        return _native_scope_record("unqualified")
    poetry_tables = [
        poetry.get("dependencies", {}),
        poetry.get("dev-dependencies", {}),
        # BH28-15: requires-plugins are installed for the project
        # on poetry install, in dependency syntax; unscanned, a
        # native name there read excluded. A non-table spelling
        # fails the table type check below, never excluded.
        poetry.get("requires-plugins", {}),
    ]
    poetry_groups = poetry.get("group", {})
    if type(poetry_groups) is not dict:
        return _native_scope_record("unqualified")
    for group_table in poetry_groups.values():
        if type(group_table) is not dict:
            return _native_scope_record("unqualified")
        poetry_tables.append(group_table.get("dependencies", {}))
    for table in poetry_tables:
        if type(table) is not dict or any(type(name) is not str for name in table):
            return _native_scope_record("unqualified")
        poetry_names.extend(table)
    if any(
        type(group) is not list or any(type(req) is not str for req in group) for group in groups
    ):
        return _native_scope_record("unqualified")
    # B22-7: a non-PEP-508 dependency string (bare URL, git+..., -e
    # ...) is unqualified in this fence itself, not merely refused
    # downstream by census composition; source-redirection tables
    # likewise never read excluded.
    if any(_PEP508_SHAPE.fullmatch(req) is None for group in groups for req in group):
        return _native_scope_record("unqualified")
    if any("@" in req.split(";", 1)[0] for group in groups for req in group):
        # BH26-21: a direct reference (name @ URL, name (@ URL),
        # file:// included) installs whatever the URL serves
        # under the declared name; an innocent name cannot read
        # excluded, and the URL is not inspected for a native
        # payload. The marker tail is excluded from the scan so
        # a marker string containing @ is not a direct reference.
        return _native_scope_record("unqualified")
    if _source_redirection_present(document):
        return _native_scope_record("unqualified")
    project_name = project.get("name")
    if type(project_name) is str:
        canonical_project = re.sub(r"[-_.]+", "-", project_name).lower()
        # Self-reference: the published artifact of this name, at
        # whatever version/extra the requirement names, can carry
        # dependencies this tree does not declare. Unqualified
        # until a published closure can be inspected (B21-8).
        if any(_canonical_name(req) == canonical_project for group in groups for req in group):
            return _native_scope_record("unqualified")
        if any(re.sub(r"[-_.]+", "-", name).lower() == canonical_project for name in poetry_names):
            return _native_scope_record("unqualified")
    native = [req for group in groups for req in group if _is_native(req)]
    native += [name for name in poetry_names if _is_native_name(_canonical_name(name))]
    if not native:
        return _native_scope_record("excluded")
    name_match = _REQ_NAME.match(native[0]) if len(native) == 1 else None
    if name_match is not None and _canonical_name(native[0]) == "vllm":
        match = _NATIVE_PIN.fullmatch(native[0][name_match.end() :])
        if match is not None:
            return _native_scope_record("blocked", match.group(1))
    return _native_scope_record("unqualified")


def _valid_native_scope(scope: Any) -> bool:
    """Accept only the closed native observation vocabulary.

    Parameters
    ----------
    scope
        Untrusted native dependency observation from an evidence bundle.

    Returns
    -------
    bool
        True only when the keys, status, release and detail agree with
        the closed observation schema.
    """
    if type(scope) is not dict or set(scope) != {"status", "release", "detail"}:
        return False
    status, release, detail = scope["status"], scope["release"], scope["detail"]
    if type(status) is not str or status not in _NATIVE_SCOPE_DETAILS:
        return False
    if detail != _NATIVE_SCOPE_DETAILS[status]:
        return False
    if status == "blocked":
        return type(release) is str and release in _NATIVE_BLOCKED_RELEASES
    return release is None


def _native_scope_rejection(scope: Any) -> str | None:
    """Return the release rejection from one native dependency observation.

    Parameters
    ----------
    scope
        Candidate native dependency observation to validate and evaluate.

    Returns
    -------
    str | None
        Named refusal on malformed, blocked or unqualified evidence;
        None for an explicitly excluded native package dependency.
    """
    if not _valid_native_scope(scope):
        return "native-dependency-unqualified: native scope evidence is invalid"
    if scope["status"] == "excluded":
        return None
    if scope["status"] == "blocked":
        return (
            f"native-dependency-blocked: vLLM {scope['release']} CPU requirements pin "
            "setuptools 78.1.1 with known advisories; compatible fixed constraints required"
        )
    return "native-dependency-unqualified: native dependency scope is not reviewed"


def evaluate_evidence(bundle: dict[str, Any]) -> list[str]:
    """Return the named rejection reasons for a recorded or fetched bundle.

    Parameters
    ----------
    bundle
        Validated candidate evidence containing the source, run, job, and version facts.

    Returns
    -------
    list[str]
        Ordered rejection reasons. An empty list means the recorded evidence meets the
        policy.
    """
    reasons: list[str] = []
    sha = bundle["sha"]
    if bundle.get("main_merge_base_sha") != sha:
        reasons.append(f"not-on-main: could not establish that {sha} is reachable from main")
    runs = bundle["runs"]
    repository = bundle.get("repository", DEFAULT_REPO)
    for key, workflow_file in REQUIRED_WORKFLOWS.items():
        run = runs.get(key)
        if run is None:
            reasons.append(f"absent: no {key} workflow run for {sha}")
            continue
        if run.get("head_sha") != sha:
            reasons.append(
                f"wrong-sha: {key} run {run.get('id')} is bound to {run.get('head_sha')}, not {sha}"
            )
            continue
        if run.get("workflow") != workflow_file:
            reasons.append(
                f"wrong-workflow: {key} run {run.get('id')} was produced by "
                f"{run.get('workflow')}, not {workflow_file}"
            )
            continue
        if not _from_main(
            run.get("event"), run.get("head_branch"), run.get("repository"), repository
        ):
            reasons.append(
                f"wrong-source: {key} run {run.get('id')} is not a main run of {repository}"
            )
            continue
        if run.get("status") != "completed":
            reasons.append(
                f"incomplete: {key} run {run.get('id')} has status "
                f"{run.get('status')}, not completed"
            )
            continue
        conclusion = run.get("conclusion")
        if conclusion != "success":
            label = {
                "failure": "failed",
                "cancelled": "cancelled",
                "skipped": "skipped",
            }.get(str(conclusion), "not-success")
            reasons.append(f"{label}: {key} run {run.get('id')} concluded {conclusion}")
            continue
        jobs = bundle.get("ci_jobs") if key == "ci" else bundle.get("workflow_jobs", {}).get(key)
        reasons.extend(_job_rejections(key, jobs, run, sha))
    for file, field in (
        ("model_protocol_lab/__init__.py", "version_at_sha"),
        ("pyproject.toml", "project_version_at_sha"),
    ):
        version = bundle.get(field)
        if version is None:
            reasons.append(f"absent: version in {file} at {sha} could not be read")
        elif version != bundle["expected_version"]:
            reasons.append(
                f"wrong-version: {file} has {version}, expected {bundle['expected_version']}"
            )
    # The native scope observation is required evidence: a
    # bundle that omits it is rejected with a named reason
    # instead of skipping the fence (movement review
    # 2026-12-16). Historical bundles stay readable; they just
    # cannot satisfy the current fence.
    if "native_runtime" not in bundle:
        reasons.append("absent: native_runtime scope observation is missing")
    else:
        rejection = _native_scope_rejection(bundle["native_runtime"])
        if rejection is not None:
            reasons.append(rejection)
    return reasons


def _api_get(url: str, token: str | None) -> dict[str, Any]:
    # S310: every URL this tool opens is built from the fixed https
    # GitHub API root below; assert it so the invariant is checked,
    # not assumed.
    if not url.startswith(f"{API_ROOT}/"):
        raise PolicyError(f"refusing to open a non-GitHub-API URL: {url}")
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": USER_AGENT,
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)  # noqa: S310
    try:
        with OPENER.open(request, timeout=60) as response:
            payload = json.load(response)
    except (OSError, ValueError, RecursionError) as exc:
        raise PolicyError(f"GitHub API read failed for {url}: {exc}") from exc
    if not isinstance(payload, dict):
        raise PolicyError(f"GitHub API returned a non-object response for {url}")
    return payload


def _api_rows(payload: dict[str, Any], field: str) -> list[dict[str, Any]]:
    rows = payload.get(field)
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise PolicyError(f"GitHub API response is missing a valid {field!r} list")
    return rows


def _run_repository(run: dict[str, Any]) -> str | None:
    repo = run.get("head_repository")
    name = repo.get("full_name") if isinstance(repo, dict) else None
    return name if isinstance(name, str) else None


def _latest_candidate_run(
    runs: list[dict[str, Any]], sha: str, repo: str, workflow_file: str
) -> dict[str, Any] | None:
    eligible = [
        run
        for run in runs
        if run.get("head_sha") == sha
        and run.get("path") == f".github/workflows/{workflow_file}"
        and _from_main(run.get("event"), run.get("head_branch"), _run_repository(run), repo)
    ]
    if any(not _is_run_id(run.get("id")) for run in eligible):
        raise PolicyError(f"GitHub API returned an invalid run ID for {workflow_file}")

    def creation_order(run: dict[str, Any]) -> tuple[datetime, int]:
        value = run.get("created_at")
        try:
            created = datetime.fromisoformat(value if isinstance(value, str) else "")
        except ValueError as exc:
            raise PolicyError(
                f"GitHub API returned an invalid creation time for {workflow_file}"
            ) from exc
        if created.tzinfo is None:
            raise PolicyError(f"GitHub API returned an invalid creation time for {workflow_file}")
        return created, run["id"]

    return max(eligible, key=creation_order, default=None)


def read_candidate_run(
    repo: str, sha: str, workflow_file: str, token: str | None
) -> dict[str, Any] | None:
    """Read the latest eligible run without selecting from a partial inventory.

    Parameters
    ----------
    repo
        GitHub repository in owner/name form.
    sha
        Exact candidate commit.
    workflow_file
        Workflow filename identifying the required check.
    token
        Optional GitHub API token with read access to the requested evidence.

    Returns
    -------
    dict[str, Any] | None
        The latest eligible main workflow run, or None if no eligible run is present.

    Raises
    ------
    PolicyError
        The service did not return a complete valid run inventory.
    """
    payload = _api_get(
        f"{API_ROOT}/repos/{repo}/actions/workflows/{workflow_file}/runs"
        f"?branch=main&head_sha={sha}&per_page=100",
        token,
    )
    runs = _api_rows(payload, "workflow_runs")
    total = payload.get("total_count")
    if type(total) is not int or total != len(runs):
        raise PolicyError(f"GitHub API returned an incomplete run list for {workflow_file}")
    run = _latest_candidate_run(runs, sha, repo, workflow_file)
    if run is not None and (
        not _is_run_id(run.get("run_attempt"))
        or not isinstance(run.get("status"), str)
        or (run.get("conclusion") is not None and not isinstance(run["conclusion"], str))
    ):
        raise PolicyError(f"GitHub API returned an invalid run attempt for {workflow_file}")
    return run


def job_matches_run(job: dict[str, Any], run: dict[str, Any], sha: str) -> bool:
    """Check the run binding, including attempt metadata when recorded.

    Parameters
    ----------
    job
        Recorded GitHub Actions job.
    run
        Workflow run selected as candidate evidence.
    sha
        Candidate commit the job must belong to.

    Returns
    -------
    bool
        Whether the job binds to the run and its compatible attempt.
    """
    if job.get("run_id") != run["id"] or job.get("head_sha") != sha:
        return False
    attempt = run.get("run_attempt")
    if attempt is None:
        return True
    # A failed-job rerun can leave successful jobs from an earlier attempt current.
    return (
        _is_run_id(job.get("id"))
        and _is_run_id(job.get("run_attempt"))
        and (job["run_attempt"] <= attempt)
    )


def read_candidate_jobs(repo: str, run: dict[str, Any], token: str | None) -> list[dict[str, Any]]:
    """Read the latest jobs and confirm the selected workflow attempt stayed current.

    Parameters
    ----------
    repo
        GitHub repository in owner/name form.
    run
        Workflow run whose evidence is being read.
    token
        Optional GitHub API token with read access to the requested evidence.

    Returns
    -------
    list[dict[str, Any]]
        The complete latest job inventory for the selected run.

    Raises
    ------
    PolicyError
        The inventory is incomplete or invalid, or the selected attempt changed.
    """
    run_id = run["id"]
    base = f"{API_ROOT}/repos/{repo}/actions/runs/{run_id}"
    payload = _api_get(
        f"{base}/jobs?filter=latest&per_page=100",
        token,
    )
    jobs = _api_rows(payload, "jobs")
    total = payload.get("total_count")
    if type(total) is not int or total != len(jobs):
        raise PolicyError(f"GitHub API returned an incomplete job list for run {run_id}")
    if (
        any(not _is_run_id(job.get("id")) for job in jobs)
        or len({job["id"] for job in jobs}) != total
    ):
        raise PolicyError(f"GitHub API returned invalid job IDs for run {run_id}")
    current = _api_get(base, token)
    identity = ("id", "run_attempt", "head_sha", "head_branch", "event", "status", "conclusion")
    workflow_path = run.get("path", f".github/workflows/{run.get('workflow')}")
    if (
        not _is_run_id(current.get("id"))
        or not _is_run_id(current.get("run_attempt"))
        or any(current.get(key) != run.get(key) for key in identity)
        or current.get("path") != workflow_path
        or not _from_main(
            current.get("event"), current.get("head_branch"), _run_repository(current), repo
        )
    ):
        raise PolicyError(f"GitHub workflow attempt changed during job readback for run {run_id}")
    fields = ("id", "name", "status", "conclusion", "run_id", "head_sha", "run_attempt")
    records = []
    for job in jobs:
        record = {field: job.get(field) for field in fields}
        if record["name"] == FINDINGS_GUARD_JOB and "steps" in job:
            steps = _api_rows(job, "steps")
            record["steps"] = [
                {field: step.get(field) for field in ("name", "status", "conclusion")}
                for step in steps
                if step.get("name") == FINDINGS_GUARD_STEP
            ]
        records.append(record)
    return records


def _read_at_sha(repo: str, sha: str, path: str, token: str | None) -> str | None:
    payload = _api_get(f"{API_ROOT}/repos/{repo}/contents/{path}?ref={sha}", token)
    content = payload.get("content")
    if not isinstance(content, str):
        return None
    try:
        return base64.b64decode("".join(content.split()), validate=True).decode("utf-8")
    except ValueError as exc:
        raise PolicyError(f"GitHub API returned unreadable content for {path}") from exc


def _project_version(text: str | None) -> str | None:
    if text is None:
        return None
    try:
        project = tomllib.loads(text).get("project")
    except tomllib.TOMLDecodeError as exc:
        raise PolicyError("candidate pyproject.toml could not be parsed") from exc
    version = project.get("version") if isinstance(project, dict) else None
    return version if isinstance(version, str) else None


def build_bundle(repo: str, sha: str, expected_version: str, token: str | None) -> dict[str, Any]:
    """Fetch the evidence bundle for a candidate from the GitHub API.

    Parameters
    ----------
    repo
        GitHub repository in owner/name form.
    sha
        Exact candidate commit.
    expected_version
        Version the candidate is intended to carry.
    token
        Optional GitHub API token with read access to the requested evidence.

    Returns
    -------
    dict[str, Any]
        The evidence bundle containing main reachability, version observations, and
        required workflow and job records.

    Raises
    ------
    PolicyError
        The evidence service returned an unusable observation.
    """
    comparison = _api_get(f"{API_ROOT}/repos/{repo}/compare/{sha}...main?per_page=1", token)
    merge_base = comparison.get("merge_base_commit")
    runs: dict[str, Any] = {}
    jobs: dict[str, list[dict[str, Any]]] = {}
    for key, workflow_file in REQUIRED_WORKFLOWS.items():
        run = read_candidate_run(repo, sha, workflow_file, token)
        if run is None:
            runs[key] = None
            continue
        runs[key] = {
            "id": run.get("id"),
            "run_attempt": run.get("run_attempt"),
            "status": run.get("status"),
            "conclusion": run.get("conclusion"),
            "head_sha": run.get("head_sha"),
            "head_branch": run.get("head_branch"),
            "event": run.get("event"),
            "repository": _run_repository(run),
            "workflow": workflow_file,
        }
        if run.get("status") == "completed" and run.get("conclusion") == "success":
            jobs[key] = read_candidate_jobs(repo, run, token)
    initializer = _read_at_sha(repo, sha, "model_protocol_lab/__init__.py", token)
    runtime_version = _VERSION_PATTERN.search(initializer) if initializer is not None else None
    project_text = _read_at_sha(repo, sha, "pyproject.toml", token)
    project_version = _project_version(project_text)
    bundle = {
        "sha": sha,
        "repository": repo,
        "main_merge_base_sha": merge_base.get("sha") if isinstance(merge_base, dict) else None,
        "expected_version": expected_version,
        "version_at_sha": runtime_version.group(1) if runtime_version else None,
        "project_version_at_sha": project_version,
        "native_runtime": _native_dependency_scope(project_text),
        "runs": runs,
        "ci_jobs": jobs.pop("ci", None),
        "workflow_jobs": jobs,
    }
    _validate_bundle_shape(bundle)
    return bundle


def _is_run_id(value: Any) -> bool:
    return type(value) is int and value > 0


def _validate_bundle_shape(bundle: Any) -> None:
    """Raise PolicyError unless bundle matches the documented shape.

    Recorded evidence is untrusted input: every structural defect —
    a missing key, a wrong type, a binding field of the wrong type —
    means the evidence could not be obtained in the form the policy
    evaluates, so it is a PolicyError (exit 2), never a crash and
    never a policy verdict on a shape the evaluator cannot read.
    """

    def malformed(defect: str) -> PolicyError:
        return PolicyError(f"malformed evidence bundle: {defect}")

    if not isinstance(bundle, dict):
        raise malformed(f"top level must be a JSON object, got {type(bundle).__name__}")
    for key in ("sha", "runs", "ci_jobs", "version_at_sha"):
        if key not in bundle:
            raise malformed(f"missing key {key!r}")
    if not isinstance(bundle["sha"], str):
        raise malformed("'sha' must be a string")
    for field in ("expected_version", "repository"):
        if field in bundle and not isinstance(bundle[field], str):
            raise malformed(f"{field!r} must be a string")
    if bundle.get("main_merge_base_sha") is not None and not isinstance(
        bundle["main_merge_base_sha"], str
    ):
        raise malformed("'main_merge_base_sha' must be a string or null")
    for field in ("version_at_sha", "project_version_at_sha"):
        if bundle.get(field) is not None and not isinstance(bundle[field], str):
            raise malformed(f"{field!r} must be a string or null")
    if "native_runtime" in bundle and not _valid_native_scope(bundle["native_runtime"]):
        raise malformed("'native_runtime' must carry a valid native scope observation")
    runs = bundle["runs"]
    if not isinstance(runs, dict):
        raise malformed("'runs' must be an object")
    if set(runs) - set(REQUIRED_WORKFLOWS):
        raise malformed("runs contains an unknown workflow")
    run_ids = []
    for key, run in runs.items():
        if run is None:
            continue
        if not isinstance(run, dict):
            raise malformed(f"runs.{key} must be an object or null")
        if not _is_run_id(run.get("id")):
            raise malformed(f"runs.{key}.id is missing or not a positive integer")
        run_ids.append(run["id"])
        if not _is_run_id(run.get("run_attempt")):
            raise malformed(f"runs.{key}.run_attempt must be a positive integer")
        for field in ("status", "conclusion", "head_sha", "head_branch", "event", "repository"):
            if run.get(field) is not None and not isinstance(run.get(field), str):
                raise malformed(f"runs.{key}.{field} must be a string or null")
        if not isinstance(run.get("workflow"), str):
            raise malformed(f"runs.{key}.workflow is missing or not a string")
    if len(set(run_ids)) != len(run_ids):
        raise malformed("runs contains duplicate run ids")
    workflow_jobs = bundle.get("workflow_jobs", {})
    if not isinstance(workflow_jobs, dict) or set(workflow_jobs) - set(REQUIRED_WORKFLOWS):
        raise malformed("'workflow_jobs' must be an object with known workflows")
    job_lists = {"ci_jobs": bundle["ci_jobs"]}
    job_lists.update({f"workflow_jobs.{key}": jobs for key, jobs in workflow_jobs.items()})
    seen_job_ids: set[int] = set()
    for path, jobs in job_lists.items():
        if jobs is None:
            continue
        if not isinstance(jobs, list):
            raise malformed(f"{path!r} must be a list or null")
        for index, job in enumerate(jobs):
            if not isinstance(job, dict):
                raise malformed(f"{path}[{index}] must be an object")
            if not isinstance(job.get("name"), str):
                raise malformed(f"{path}[{index}].name is missing or not a string")
            if not _is_run_id(job.get("id")) or not _is_run_id(job.get("run_attempt")):
                raise malformed(f"{path}[{index}] lacks a valid id or run_attempt")
            for field in ("status", "conclusion", "head_sha"):
                if job.get(field) is not None and not isinstance(job.get(field), str):
                    raise malformed(f"{path}[{index}].{field} must be a string or null")
            if job["id"] in seen_job_ids:
                raise malformed("jobs contain duplicate job ids")
            seen_job_ids.add(job["id"])
            if not _is_run_id(job.get("run_id")):
                raise malformed(f"{path}[{index}].run_id is missing or not a positive integer")
            for field in ("id", "run_attempt"):
                if field in job and not _is_run_id(job[field]):
                    raise malformed(f"{path}[{index}].{field} must be a positive integer")
            if "steps" in job and (
                not isinstance(job["steps"], list)
                or not all(
                    isinstance(step, dict)
                    and isinstance(step.get("name"), str)
                    and isinstance(step.get("status"), str)
                    and "conclusion" in step
                    and (step["conclusion"] is None or isinstance(step["conclusion"], str))
                    for step in job["steps"]
                )
            ):
                raise malformed(f"{path}[{index}].steps must contain valid job steps")


def _load_evidence_bundle(path: Path) -> dict[str, Any]:
    """Read and shape-check a recorded evidence bundle.

    Any failure — an unreadable file, invalid JSON, or a document
    that does not match the shape build_bundle produces — raises
    PolicyError, so the CLI fails closed with exit 2 (evidence could
    not be obtained) instead of crashing on garbage input.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise PolicyError(f"evidence bundle could not be read: {path}: {exc}") from exc
    try:
        # Duplicate properties are refused, never last-wins
        # (movement review 2026-12-16): a bundle carrying two
        # "sha" values must not silently evaluate the second.
        bundle = decode_json(text)
    except (ValueError, RecursionError) as exc:
        raise PolicyError(f"evidence bundle is not valid JSON: {path}: {exc}") from exc
    _validate_bundle_shape(bundle)
    if not isinstance(bundle, dict):  # _validate_bundle_shape already raised
        raise PolicyError("malformed evidence bundle: top level must be a JSON object")
    return bundle


def main(argv: list[str] | None = None) -> int:
    """Check the candidate’s release evidence.

    Parameters
    ----------
    argv
        Command-line arguments, or None to read the process arguments.

    Returns
    -------
    int
        Zero for accepted evidence, one for rejected evidence, or two when the evidence
        cannot be read or recorded.

    Raises
    ------
    SystemExit
        Argparse handles help or a usage error.
    """
    parser = argparse.ArgumentParser(
        description="Verify that a candidate commit carries successful, "
        "exact-SHA quality evidence (RR-06 readiness fence; never publishes)."
    )
    parser.add_argument("--sha", required=True, help="full 40-hex commit SHA")
    parser.add_argument("--version", required=True, help="version the release would claim")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="owner/name")
    parser.add_argument(
        "--evidence-json",
        type=Path,
        default=None,
        help="read a recorded evidence bundle from this file instead of "
        "the GitHub API (dry-run/rehearsal; the receipt names the source)",
    )
    parser.add_argument("--out", type=Path, default=None, help="also write the receipt here")
    args = parser.parse_args(argv)
    if not _SHA_PATTERN.fullmatch(args.sha):
        parser.error("--sha must be a full 40-character hex commit SHA")
    source = "api"
    try:
        if args.evidence_json is not None:
            bundle = _load_evidence_bundle(args.evidence_json)
            if bundle["sha"] != args.sha:
                print(
                    json.dumps(
                        {
                            "verdict": "reject",
                            "sha": args.sha,
                            "reasons": [
                                (
                                    "wrong-sha: evidence bundle is bound to "
                                    f"{bundle['sha']}, not {args.sha}"
                                )
                            ],
                        },
                        indent=2,
                    )
                )
                return 1
            bundle["expected_version"] = args.version
            bundle["repository"] = args.repo
            source = f"evidence-file:{args.evidence_json}"
        else:
            token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
            bundle = build_bundle(args.repo, args.sha, args.version, token)
    except PolicyError as exc:
        print(f"release-policy: {exc}", file=sys.stderr)
        return 2
    reasons = evaluate_evidence(bundle)
    receipt = {
        "verdict": "accept" if not reasons else "reject",
        "sha": args.sha,
        "version": args.version,
        "evidence_source": source,
        "native_runtime": bundle.get("native_runtime", {"status": "not_recorded"}),
        "runs": {key: (bundle["runs"].get(key) or {}).get("id") for key in REQUIRED_WORKFLOWS},
        "reasons": reasons,
    }
    text = json.dumps(receipt, indent=2)
    print(text)
    if args.out is not None:
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0 if not reasons else 1


if __name__ == "__main__":
    raise SystemExit(main())
