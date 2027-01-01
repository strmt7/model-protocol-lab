#!/usr/bin/env python3
"""Check the exact combined statement and branch coverage against 95%.

The totals are recomputed from the per-file evidence, never trusted.
With ``--repo``/``--head`` the evidence roster is also bound to the
package at that commit: the per-file keys must name exactly the
package ``.py`` files present at head, so a fake-only, diluted, or
omitting report is an evidence error, not a pass. Non-regular or
non-Python payloads under the package (symlink, gitlink, bytecode,
archive) are refused while computing that roster, because they are
importable code the coverage evidence cannot name.

``# pragma: no branch`` is not admitted evidence (BH20-19):
coverage.py counts a pragma-suppressed arc as a covered branch in
its summary while omitting it from the arc lists, so the summary
cannot be recomputed from the evidence. That shape is refused with
a named reason rather than a generic disagreement, and a pin test
keeps the pragma out of the package source.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess  # nosec B404 -- subprocess is this tool's purpose; calls audited
import sys
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING or __package__:
    from .json_input import decode_json
else:
    from json_input import decode_json

MINIMUM = 95
PACKAGE = "model_protocol_lab"
_PACKAGE_ALLOWLIST = frozenset({f"{PACKAGE}/py.typed"})
_GIT_ENV_OVERRIDES = frozenset(
    {
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_ATTR_SOURCE",
        "GIT_COMMON_DIR",
        "GIT_CONFIG",
        "GIT_CONFIG_COUNT",
        "GIT_CONFIG_GLOBAL",
        "GIT_CONFIG_PARAMETERS",
        "GIT_CONFIG_SYSTEM",
        "GIT_DIR",
        "GIT_GRAFT_FILE",
        "GIT_IMPLICIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_PREFIX",
        "GIT_REPLACE_REF_BASE",
        "GIT_SHALLOW_FILE",
        "GIT_WORK_TREE",
    }
)


# Wave-25/26/27 egress discipline (BH25-30, BH26-13/23/24/25,
# BH27 D-1..D-4/D-7): one rule for every child-env builder,
# byte-identical in every copy (the wave-27 drift guard pins the
# whole block, constants and functions, not just the predicate).
# Ambient credentials (exact, case-variant, and generic shapes),
# redirect variables, interpreter/loader/git execution variables
# (the whole PYTHON namespace -- PYTHONPYCACHEPREFIX crafted
# bytecode and PYTHONOPTIMIZE assert-stripping included --
# PYTEST_*/COVERAGE_*/LD_*/DYLD_*/GIT_*/NODE_*/PERL*/RUBY*/
# OPENSSL_*), and the HOME family (operator config/token files)
# never reach a child; the eight proven opt-outs and
# PYTHONNOUSERSITE are forced, never inherited, and HOME is
# replaced with an isolated directory (deleting it alone leaves
# the passwd-database fallback resolving the operator home).
# Callers that legitimately need a home or a search path set an
# isolated one explicitly after scrubbing. Proxy and
# package-index variables pass through as host egress config,
# but embedded userinfo credentials are stripped by default:
# only install/download children that must authenticate to the
# proxy/index keep them (keep_egress_credentials). This remains
# a denylist: a credential shape none of the names, prefixes,
# suffixes or substrings below recognise still passes, which is
# why foreign-code children use allowlists instead.
_EGRESS_OPT_OUTS = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",  # nosec B105 -- env flag, not a credential
    "DO_NOT_TRACK": "1",
    "LITELLM_LOCAL_MODEL_COST_MAP": "True",
    "LITELLM_OFFLINE_MODE": "true",
    "LITELLM_TELEMETRY": "False",
}
# Host egress configuration that survives scrubbing (see above).
_EGRESS_KEPT_NAMES = frozenset(
    {"PIP_EXTRA_INDEX_URL", "PIP_INDEX_URL", "UV_DEFAULT_INDEX", "UV_INDEX_URL"}
)
# Retained egress variables that may embed userinfo credentials;
# scrubbing strips the userinfo unless the caller keeps it.
_EGRESS_CREDENTIAL_BEARING_NAMES = _EGRESS_KEPT_NAMES | frozenset(
    {"ALL_PROXY", "FTP_PROXY", "HTTP_PROXY", "HTTPS_PROXY"}
)
_CREDENTIAL_NAMES = frozenset(
    {
        "ACTIONS_ID_TOKEN_REQUEST_URL",
        "APPDATA",
        "AWS_ACCESS_KEY_ID",
        "AWS_CONFIG_FILE",
        "BASH_ENV",
        "BROWSER",
        "DATABASE_URL",
        "DISPLAY",
        "DOCKER_CONFIG",
        "DOCKER_HOST",
        "EDITOR",
        "ENV",
        "FCEDIT",
        "GNUPGHOME",
        "HOME",
        "HOMEDRIVE",
        "HOMEPATH",
        "JDK_JAVA_OPTIONS",
        "KUBECONFIG",
        "LESSCLOSE",
        "LESSOPEN",
        "LOCALAPPDATA",
        "NETRC",
        "OLDPWD",
        "PAGER",
        "PGPASSFILE",
        "PWD",
        "PYTHONBREAKPOINT",
        "PYTHONEXECUTABLE",
        "PYTHONHOME",
        "PYTHONINSPECT",
        "PYTHONNOUSERSITE",
        "PYTHONPATH",
        "PYTHONSTARTUP",
        "PYTHONUSERBASE",
        "PYTHONWARNINGS",
        "REDIS_URL",
        "SHELL",
        "SHLVL",
        "SSH_ASKPASS",
        "SSL_CERT_DIR",
        "SSL_CERT_FILE",
        "SUDO_ASKPASS",
        "USERPROFILE",
        "VISUAL",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_RUNTIME_DIR",
        "XDG_STATE_HOME",
        "ZDOTDIR",
        "_",
        "_JAVA_OPTIONS",
    }
)
_CREDENTIAL_SUFFIXES = (
    "_ADDR",
    "_API_BASE",
    "_API_KEYS",
    "_BASE_URL",
    "_CONFIG_FILE",
    "_CONNECTION_STRING",
    "_ENDPOINT",
    "_ENDPOINTS",
    "_HOME",
    "_KEY",
    "_KEYS",
    "_KEY_ID",
    "_PASS",
    "_PASS_ID",
    "_PWD",
    "_SESSION",
    "_SESSIONS",
    "_SESSION_ID",
    "_URI",
    "_URL",
)
_CREDENTIAL_SUBSTRINGS = (
    "APIKEY",
    "AUTH",
    "BEARER",
    "COOKIE",
    "CREDENTIAL",
    "DSN",
    "ENCRYPTION",
    "JWT",
    "PASSWORD",
    "PASSWD",
    "PRIVATE",
    "SECRET",
    "SESSION",
    "SIGNING",
    "TOKEN",
    "WEBHOOK",
)
# Whole provider/tool namespaces are ambient-decided surface: strip
# the namespace, then force back only the proven opt-outs (and any
# isolated value a caller sets explicitly after scrubbing). The
# PIP_/UV_ namespaces keep only the index names above; PYTHON
# (no underscore) covers every interpreter variable, present and
# future, including PYTHONPYCACHEPREFIX/PYTHONOPTIMIZE.
_CREDENTIAL_PREFIXES = (
    "ANTHROPIC_",
    "AWS_",
    "AZURE_",
    "CARGO_",
    "COCOINDEX_",
    "CONDA_",
    "CONSUL_",
    "COVERAGE_",
    "DBUS_",
    "DOCKER_",
    "DYLD_",
    "GEMINI_",
    "GIT_",
    "GRADLE_",
    "HF_",
    "HUGGINGFACE_",
    "JAVA_",
    "LD_",
    "LITELLM_",
    "NODE_",
    "NOMAD_",
    "NPM_",
    "OPENAI_",
    "OPENSSL_",
    "PERL",
    "PIP_",
    "PLAYWRIGHT_",
    "PYTEST_",
    "PYTHON",
    "RUBY",
    "RUSTUP_",
    "SENTENCE_TRANSFORMERS_",
    "SESSION_",
    "TRANSFORMERS_",
    "UV_",
    "VAULT_",
    "VLLM_",
)
_REDIRECT_NAMES = frozenset(
    {
        "CURL_CA_BUNDLE",
        "HUGGINGFACE_CO_STAGING",
        "PIP_CONFIG_FILE",
        "REQUESTS_CA_BUNDLE",
        "UV_CONFIG_FILE",
        "VIRTUAL_ENV",
    }
)
# Per-process isolated HOME replacement (BH27 D-2): created once,
# reused so repeated scrubs in one process agree (daemon
# fingerprints bind the resulting env). Callers with their own
# isolated home overwrite it after scrubbing.
_ISOLATED_HOME: str | None = None


def _is_credential_or_redirect(name: str) -> bool:
    upper = name.upper()
    if upper in _EGRESS_KEPT_NAMES:
        return False
    return (
        upper in _CREDENTIAL_NAMES
        or upper in _REDIRECT_NAMES
        or upper in _EGRESS_OPT_OUTS
        or upper.startswith(_CREDENTIAL_PREFIXES)
        or upper.endswith(_CREDENTIAL_SUFFIXES)
        or any(part in upper for part in _CREDENTIAL_SUBSTRINGS)
    )


def _strip_url_userinfo(value: str) -> str:
    """Drop ``user:password@`` from a proxy/index URL (BH27 D-4).

    Scheme-less proxy spellings (``user:pass@host:port``) are
    handled too; a value with no userinfo passes unchanged.
    """
    scheme, separator, rest = value.partition("://")
    if not separator:
        scheme, rest = "", value
    authority, slash, tail = rest.partition("/")
    if "@" not in authority:
        return value
    rebuilt = authority.rpartition("@")[2] + slash + tail
    return f"{scheme}://{rebuilt}" if separator else rebuilt


def _scrubbed_child_env(
    *, offline: bool = True, keep_egress_credentials: bool = False
) -> dict[str, str]:
    """Ambient env minus credentials/redirects/execution surface.

    ``offline=False`` is only for the ccc first-download arm: both
    offline spellings are absent (never ambient-decided) while the
    other six opt-outs stay forced. ``keep_egress_credentials``
    is only for install/download children (ccc/crawl) that must
    authenticate to the ambient proxy/index; every other child
    gets the same egress config with userinfo stripped (BH27
    D-4). HOME/USERPROFILE are replaced with an isolated
    directory, never merely deleted (BH27 D-2). Matching is
    case-insensitive, so lowercase spellings of stripped/forced
    names never survive (BH26 Windows-case lead; on Windows
    ``os.environ`` itself is case-insensitive, so kept-name
    duplicates cannot arise from the ambient env there, and on
    POSIX both spellings are legitimately distinct, e.g.
    ``no_proxy``/``NO_PROXY``).
    """
    global _ISOLATED_HOME
    result = {
        key: value for key, value in os.environ.items() if not _is_credential_or_redirect(key)
    }
    if not keep_egress_credentials:
        for key in list(result):
            if key.upper() in _EGRESS_CREDENTIAL_BEARING_NAMES:
                result[key] = _strip_url_userinfo(result[key])
    if _ISOLATED_HOME is None:
        import tempfile

        _ISOLATED_HOME = tempfile.mkdtemp(prefix="mpl-isolated-home-")
    result["HOME"] = _ISOLATED_HOME
    result["USERPROFILE"] = _ISOLATED_HOME
    result.update(_EGRESS_OPT_OUTS)
    result["PYTHONNOUSERSITE"] = "1"
    if not offline:
        result.pop("HF_HUB_OFFLINE", None)
        result.pop("TRANSFORMERS_OFFLINE", None)
    return result


def git_env() -> dict[str, str]:
    """Return an environment that cannot redirect git's evidence reads."""
    return {
        **{
            key: value
            for key, value in _scrubbed_child_env().items()
            if key not in _GIT_ENV_OVERRIDES
        },
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_SYSTEM": "/dev/null",
        # BH26-23: repo-local execution keys overridden via env
        # config; ambient GIT_* never survives the scrub.
        "GIT_CONFIG_COUNT": "2",
        "GIT_CONFIG_KEY_0": "core.fsmonitor",
        "GIT_CONFIG_VALUE_0": "false",
        "GIT_CONFIG_KEY_1": "core.hooksPath",
        "GIT_CONFIG_VALUE_1": "/dev/null",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_NO_REPLACE_OBJECTS": "1",
    }


def git_bytes(repo: Path, *args: str) -> bytes:
    """Run git in ``repo`` and return stdout bytes, failing closed.

    The environment cannot redirect the read (see ``git_env``), and
    the diff prefix options are pinned so repo-local config cannot
    rename the ``a/``/``b/`` prefixes the diff parser expects.
    """
    env = git_env()
    git_bin = shutil.which("git", path=env.get("PATH"))
    if git_bin is None:
        raise ValueError("git executable not found on PATH")
    try:
        # Absolute git, internally built argv; the repo path is the
        # operator's checkout, one argv element after -C.
        run = subprocess.run(  # nosec B603 -- fixed argv, shell disabled
            [
                git_bin,
                "-C",
                str(repo),
                "-c",
                "core.quotePath=false",
                "-c",
                "diff.mnemonicPrefix=false",
                "-c",
                "diff.noprefix=false",
                *args,
            ],
            env=env,
            capture_output=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError(f"git could not read the evidence ({type(error).__name__})") from None
    if run.returncode:
        raise ValueError("git could not resolve the diff base/head evidence")
    return run.stdout


def package_roster(repo: Path, head: str, package: str = PACKAGE) -> frozenset[str]:
    """Return the package ``.py`` paths at ``head``, refusing payloads.

    Every tree entry under the package must be a regular file: a
    symlink, gitlink, or non-Python payload (bytecode, extension,
    archive) is importable code the coverage evidence cannot name,
    so its presence is an evidence error rather than a zero
    denominator. ``py.typed`` is the one allowlisted non-Python file.
    """
    raw = git_bytes(repo, "ls-tree", "-r", "-z", head, "--", package)
    roster: set[str] = set()
    for entry in raw.split(b"\0"):
        if not entry:
            continue
        meta, _, path_bytes = entry.partition(b"\t")
        parts = meta.split(b" ")
        if len(parts) != 3:
            raise ValueError("git tree entry is malformed")
        mode = parts[0].decode("ascii", "replace")
        kind = parts[1].decode("ascii", "replace")
        try:
            path = path_bytes.decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError("package path is not UTF-8") from None
        if mode == "120000":
            raise ValueError(f"symlink under the package is unmeasured code: {path}")
        if mode == "160000" or kind == "commit":
            raise ValueError(f"gitlink under the package is unmeasured code: {path}")
        if mode not in {"100644", "100755"} or kind != "blob":
            raise ValueError(f"non-regular entry under the package: {path} ({mode} {kind})")
        if path in _PACKAGE_ALLOWLIST:
            continue
        if not path.startswith(f"{package}/") or not path.endswith(".py"):
            raise ValueError(f"non-Python payload under the package: {path}")
        roster.add(path)
    if not roster:
        raise ValueError("package roster at head is empty")
    return frozenset(roster)


@dataclass(frozen=True)
class CoverageTotals:
    """Integer counts from a branch-enabled coverage.py JSON report."""

    covered_lines: int
    num_statements: int
    covered_branches: int
    num_branches: int

    @classmethod
    def from_report(
        cls, raw: bytes, expected_files: Collection[str] | None = None
    ) -> CoverageTotals:
        """Read and validate the statement and branch denominators.

        When ``expected_files`` is given (the package roster at the
        measured head), the report's per-file keys must equal it
        exactly: fabricated, extra, or omitted files refuse.
        """
        report = decode_json(raw)
        if not isinstance(report, dict):
            raise ValueError("coverage report must be a JSON object")
        meta = report.get("meta")
        if not isinstance(meta, dict) or meta.get("branch_coverage") is not True:
            raise ValueError("coverage JSON does not contain branch coverage")
        totals = report.get("totals")
        if not isinstance(totals, dict):
            raise ValueError("coverage JSON has no totals")
        keys = ("covered_lines", "num_statements", "covered_branches", "num_branches")
        counts = []
        for key in keys:
            value = totals.get(key)
            if type(value) is not int:
                raise ValueError("coverage counts must be integers")
            counts.append(value)
        lines, statements, covered_branches, branches = counts
        if not (0 <= lines <= statements and 0 <= covered_branches <= branches):
            raise ValueError("coverage counts disagree with their denominators")
        if not statements or not branches:
            raise ValueError("coverage needs positive statement and branch denominators")
        files = report.get("files")
        if not isinstance(files, dict) or not files:
            raise ValueError("coverage JSON has no per-file evidence")
        if expected_files is not None and any(not isinstance(path, str) for path in files):
            raise ValueError("coverage per-file evidence is malformed")
        if expected_files is not None and set(files) != set(expected_files):
            extra = sorted(set(files) - set(expected_files))[:5]
            absent = sorted(set(expected_files) - set(files))[:5]
            raise ValueError(
                "coverage roster does not match the package at head "
                f"(extra {extra}, absent {absent})"
            )
        recomputed = [0, 0, 0, 0]
        for path, record in files.items():
            if not isinstance(path, str) or not path or not isinstance(record, dict):
                raise ValueError("coverage per-file evidence is malformed")
            line_sets = []
            for key in ("executed_lines", "missing_lines"):
                value = record.get(key)
                if (
                    not isinstance(value, list)
                    or any(type(item) is not int or item <= 0 for item in value)
                    or len(set(value)) != len(value)
                ):
                    raise ValueError(f"coverage {key} for {path} is malformed")
                line_sets.append(set(value))
            if line_sets[0] & line_sets[1]:
                raise ValueError(f"coverage lines for {path} are both executed and missing")
            arc_sets = []
            for key in ("executed_branches", "missing_branches"):
                value = record.get(key)
                arcs = set()
                if not isinstance(value, list):
                    raise ValueError(f"coverage {key} for {path} is malformed")
                for item in value:
                    if (
                        not isinstance(item, list)
                        or len(item) != 2
                        or type(item[0]) is not int
                        or type(item[1]) is not int
                        or item[0] <= 0
                        or item[1] == 0
                    ):
                        raise ValueError(f"coverage {key} for {path} is malformed")
                    arcs.add((item[0], item[1]))
                if len(arcs) != len(value):
                    raise ValueError(f"coverage {key} for {path} contains duplicates")
                arc_sets.append(arcs)
            if arc_sets[0] & arc_sets[1]:
                raise ValueError(f"coverage branches for {path} are both executed and missing")
            summary = record.get("summary")
            if summary is not None:
                if not isinstance(summary, dict):
                    raise ValueError(f"coverage summary for {path} is malformed")
                expected_summary = {
                    "covered_lines": len(line_sets[0]),
                    "num_statements": len(line_sets[0]) + len(line_sets[1]),
                    "covered_branches": len(arc_sets[0]),
                    "num_branches": len(arc_sets[0]) + len(arc_sets[1]),
                }
                if any(summary.get(key) != value for key, value in expected_summary.items()):
                    # BH20-19: a '# pragma: no branch' arc is counted
                    # covered in the summary but omitted from the arc
                    # lists; name that shape instead of reporting a
                    # generic evidence disagreement.
                    covered_excess = summary.get("covered_branches")
                    total_excess = summary.get("num_branches")
                    if (
                        summary.get("covered_lines") == expected_summary["covered_lines"]
                        and summary.get("num_statements") == expected_summary["num_statements"]
                        and type(covered_excess) is int
                        and type(total_excess) is int
                        and covered_excess - expected_summary["covered_branches"]
                        == total_excess - expected_summary["num_branches"]
                        > 0
                    ):
                        suppressed = covered_excess - expected_summary["covered_branches"]
                        raise ValueError(
                            f"coverage summary for {path} counts {suppressed} branch(es) "
                            "suppressed by '# pragma: no branch'; suppressed branches "
                            "are not admitted evidence -- remove the pragma"
                        )
                    raise ValueError(f"coverage summary for {path} disagrees with its evidence")
            recomputed[0] += len(line_sets[0])
            recomputed[1] += len(line_sets[0]) + len(line_sets[1])
            recomputed[2] += len(arc_sets[0])
            recomputed[3] += len(arc_sets[0]) + len(arc_sets[1])
        if recomputed != counts:
            # Same pragma shape at totals level when per-file
            # summaries are absent (BH20-19).
            if (
                recomputed[0] == counts[0]
                and recomputed[1] == counts[1]
                and counts[2] - recomputed[2] == counts[3] - recomputed[3] > 0
            ):
                raise ValueError(
                    f"coverage totals count {counts[2] - recomputed[2]} branch(es) "
                    "suppressed by '# pragma: no branch'; suppressed branches "
                    "are not admitted evidence -- remove the pragma"
                )
            raise ValueError("coverage totals disagree with per-file evidence")
        return cls(lines, statements, covered_branches, branches)

    @property
    def covered(self) -> int:
        return self.covered_lines + self.covered_branches

    @property
    def total(self) -> int:
        return self.num_statements + self.num_branches

    @property
    def passes(self) -> bool:
        return 100 * self.covered >= MINIMUM * self.total


_REF = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]*\Z")


def resolve_commit(repo: Path, ref: str, label: str) -> str:
    """Resolve ``ref`` to a full commit SHA, refusing unsafe spellings."""
    if not _REF.fullmatch(ref) or ".." in ref or ref.endswith(("/", ".", ".lock")):
        raise ValueError(f"{label} is not a safe git ref")
    resolved = (
        git_bytes(repo, "rev-parse", "--verify", f"{ref}^{{commit}}")
        .decode("ascii", "replace")
        .strip()
    )
    if not re.fullmatch(r"[0-9a-f]{40}", resolved):
        raise ValueError(f"{label} did not resolve to a commit")
    return resolved


def main(argv: list[str] | None = None) -> int:
    """Report the measured ratio and return its exact gate result.

    With ``--repo``/``--head`` the report roster is bound to the
    package files at that head; without them the verdict is over
    the report's self-declared roster and says so.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="coverage.py JSON report")
    parser.add_argument("--repo", type=Path, help="repository root for roster binding")
    parser.add_argument("--head", help="head commit or ref for roster binding")
    args = parser.parse_args(argv)
    if (args.repo is None) != (args.head is None):
        print("Coverage evidence error: --repo and --head must be given together", file=sys.stderr)
        return 2
    try:
        expected: frozenset[str] | None = None
        if args.repo is not None:
            expected = package_roster(args.repo, resolve_commit(args.repo, args.head, "head"))
        totals = CoverageTotals.from_report(args.report.read_bytes(), expected_files=expected)
    except (OSError, ValueError, RecursionError) as error:
        print(f"Coverage evidence error: {error}", file=sys.stderr)
        return 2
    result = "passed" if totals.passes else "failed"
    bound = "roster bound to head" if expected is not None else "roster UNBOUND"
    print(
        f"Exact {MINIMUM}% coverage gate {result} "
        f"({totals.covered}/{totals.total} covered; {bound})"
    )
    return 0 if totals.passes else 1


if __name__ == "__main__":
    raise SystemExit(main())
