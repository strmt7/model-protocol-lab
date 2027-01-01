"""Origin-asserting smoke test for a built wheel (W5-1, RR-11).

Monday morning: the release engineer runs this on the exact wheel a
release would publish and learns that the wheel itself works — not
that the commands can run against the checkout that happens to sit
next to it.

Why this exists: the release pipeline's previous smoke installed the
wheel into a fresh venv and then ran the venv's console scripts from
the checkout, with the checkout reachable. The W5 readiness lane
proved by sabotage that the smoke could not tell the artifact from
the tree: with no artifact installed at all and the checkout on
PYTHONPATH, every smoke command exited 0 (arm A); with the wheel
installed but the checkout on PYTHONPATH, the console scripts
silently imported the checkout instead of the wheel (arm B). A smoke
that passes in both of those worlds proves nothing about the
artifact.

This tool therefore controls the whole environment itself:

1. It snapshots the wheel and installs that copy into a fresh venv
   with --no-index. The receipt binds the tested bytes and requires
   the original wheel to still match them.
2. Every subprocess runs from an empty external directory with a
   scrubbed environment — no PYTHONPATH, no PYTHONHOME, no user
   site — so the checkout is unreachable by construction.
3. Before any command output is trusted, an origin probe imports
   the package in the venv interpreter and asserts that the package,
   the CLI module and the MCP server module all resolve under that
   venv's site-packages, and that the imported version equals the
   version in the wheel's own dist-info METADATA.
4. Only then does it exercise the artifact: every subcommand's
   --help, the catalog (byte-compared against the same command run
   from the source tree), a fixtures build + inspect round-trip, a
   diff of the shipped sample report against a copy of itself, a
   pack + verify --bundle round-trip, and the MCP self-test — all
   on inputs copied into the external directory.

Any failed step raises SmokeFailure and the tool exits 1 with the
reason on stderr; nothing is reported as passed that was not run.

Usage: python tools/artifact_smoke.py --wheel dist/<wheel file> --source-tree .
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess  # nosec B404 -- subprocess is this tool's purpose; calls audited
import sys
import tempfile
import zipfile
from pathlib import Path

_PROBE = """
import argparse
import json
import sysconfig

import model_protocol_lab
import model_protocol_lab.cli
import model_protocol_lab.mcp_server

commands = []
parser = model_protocol_lab.cli.build_parser()
for action in parser._actions:
    if isinstance(action, argparse._SubParsersAction) and action.dest == "command":
        commands = sorted(action.choices)
print(
    json.dumps(
        {
            "version": model_protocol_lab.__version__,
            "purelib": sysconfig.get_paths()["purelib"],
            "files": {
                "package": model_protocol_lab.__file__,
                "cli": model_protocol_lab.cli.__file__,
                "mcp_server": model_protocol_lab.mcp_server.__file__,
            },
            "commands": commands,
        }
    )
)
"""

_SOURCE_CATALOG = "from model_protocol_lab.cli import main; raise SystemExit(main(['catalog']))"

_COMMAND_TIMEOUT = 300
_INSTALL_TIMEOUT = 900


class SmokeFailure(Exception):
    """The smoke ran and the artifact (or the setup) failed it."""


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


def smoke_env() -> dict[str, str]:
    """The only environment a smoke subprocess may see.

    Deliberately an allowlist, not a denylist: PYTHONPATH, PYTHONHOME
    and PYTHONSTARTUP from the caller's shell must not reach the
    artifact (readiness arm B is exactly that leak), and neither may
    anything the next caller adds to their shell. PATH survives
    because console-script shebangs and venv plumbing expect it; the
    Windows system variables survive because the interpreter needs
    them to start at all.

    Returns
    -------
    dict[str, str]
        A fresh allowlisted environment for the wheel smoke subprocess.
    """
    env: dict[str, str] = {}
    for key in ("PATH", "SystemRoot", "windir", "TEMP", "TMP"):
        if key in os.environ:
            env[key] = os.environ[key]
    # BH25-14 sibling: isolated HOME (no operator token file) and the
    # eight opt-outs forced, same discipline as every other builder.
    home = tempfile.mkdtemp(prefix="mpl-smoke-home-")
    env["HOME"] = home
    env["USERPROFILE"] = home
    env.update(_EGRESS_OPT_OUTS)
    env["PYTHONNOUSERSITE"] = "1"
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    return env


def check_origin(files: dict[str, str], purelib: str) -> None:
    """Refuse any probed module that resolved outside the venv.

    This assertion is the whole point of the tool: it is what fails
    in both readiness sabotage arms, where the import resolves to
    the checkout while every command still exits 0.

    Parameters
    ----------
    files
        Imported module paths keyed by their probe labels.
    purelib
        Expected site-packages directory of the isolated environment.

    Returns
    -------
    None
        No value. Every import must be inside the expected directory.

    Raises
    ------
    SmokeFailure
        A probed module came from outside the installed package location.
    """
    # Resolve before comparing: a lexical "site-packages/../.."
    # path satisfied the parents test while pointing at the
    # checkout (movement review 2026-12-16).
    if set(files) != {"package", "cli", "mcp_server"} or any(
        not isinstance(file, str) or not file for file in files.values()
    ):
        raise SmokeFailure("origin assertion failed: probe did not report every module")
    pure = Path(purelib).resolve()
    for key, file in files.items():
        resolved = Path(file).resolve()
        if pure not in resolved.parents:
            raise SmokeFailure(
                f"origin assertion failed: {key} imported from {file}, "
                f"which is outside the smoke venv site-packages {purelib}"
            )


def check_version(imported: str, expected: str) -> None:
    """Refuse an installed package whose version is not the wheel's.

    Parameters
    ----------
    imported
        Version reported by the isolated package import.
    expected
        Version declared by wheel metadata.

    Returns
    -------
    None
        No value. The version strings must match exactly.

    Raises
    ------
    SmokeFailure
        The installed version differs from the wheel version.
    """
    if imported != expected:
        raise SmokeFailure(
            f"version assertion failed: installed package reports {imported}, "
            f"wheel METADATA carries {expected}"
        )


def wheel_version(wheel: Path) -> str:
    """The version the wheel itself declares, from its METADATA.

    Parameters
    ----------
    wheel
        Path to the wheel archive.

    Returns
    -------
    str
        The version string from its single distribution METADATA entry.

    Raises
    ------
    SmokeFailure
        The wheel or its required version metadata cannot be identified.
    """
    if not wheel.is_file():
        raise SmokeFailure(f"wheel not found: {wheel}")
    try:
        with zipfile.ZipFile(wheel) as archive:
            metadata_names = [
                name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
            ]
            if len(metadata_names) != 1:
                raise SmokeFailure(
                    f"wheel carries {len(metadata_names)} dist-info METADATA files: {wheel}"
                )
            # Bounded header read: the Version line lives in the
            # header block; a whole-member read let a small wheel
            # force unbounded RSS (movement review 2026-12-16).
            with archive.open(metadata_names[0]) as member:
                raw = member.read((1 << 20) + 1)
            if len(raw) > (1 << 20) and b"\n\n" not in raw:
                raise SmokeFailure(f"wheel METADATA header exceeds the bounded read: {wheel}")
            metadata = raw.decode("utf-8")
    except zipfile.BadZipFile as error:
        raise SmokeFailure(f"not a readable wheel (zip) file: {wheel}: {error}") from error
    headers = metadata.replace("\r\n", "\n").split("\n\n", 1)[0]
    fields: dict[str, list[str]] = {}
    for line in headers.splitlines():
        if line[:1] in (" ", "\t") or ":" not in line:
            continue  # folded continuation, never a field
        key, value = line.split(":", 1)
        fields.setdefault(key.strip().lower(), []).append(value.strip())
    names, versions = fields.get("name", []), fields.get("version", [])
    canon = re.sub(r"[-_.]+", "-", names[0]).lower() if len(names) == 1 else ""
    if canon != "model-protocol-lab" or len(versions) != 1 or not versions[0]:
        raise SmokeFailure(f"wheel METADATA identity is malformed: {wheel}")
    return versions[0]


def _venv_python(venv: Path) -> Path:
    """Return the venv python."""
    if os.name == "nt":
        return venv / "Scripts" / "python.exe"
    return venv / "bin" / "python"


def _venv_script(venv: Path, name: str) -> Path:
    """Return the venv script."""
    if os.name == "nt":
        return venv / "Scripts" / f"{name}.exe"
    return venv / "bin" / name


def _run(
    argv: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    label: str,
    timeout: int = _COMMAND_TIMEOUT,
) -> subprocess.CompletedProcess[bytes]:
    """Run one smoke subprocess; any failure is a SmokeFailure."""
    try:
        # Callers build venv python/CLI/MCP commands from the built
        # wheel; env is the allowlisted smoke_env(); timeout set.
        result = subprocess.run(  # nosec B603 -- argv list, shell disabled
            argv, cwd=cwd, env=env, capture_output=True, timeout=timeout, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise SmokeFailure(f"{label}: could not run {argv[0]}: {error}") from error
    if result.returncode != 0:
        tail = result.stderr.decode("utf-8", "replace").strip().splitlines()
        detail = tail[-1] if tail else f"no stderr, exit {result.returncode}"
        raise SmokeFailure(f"{label}: exited {result.returncode}: {detail}")
    return result


def create_venv(venv: Path) -> Path:
    """Create the smoke venv and return its interpreter path.

    Parameters
    ----------
    venv
        Path where the temporary smoke environment should be created.

    Returns
    -------
    Path
        Path to the environment’s platform-specific Python executable.

    Raises
    ------
    SmokeFailure
        The environment creation command returned a failure status.
    """
    try:
        # sys.executable -m venv into the tool's own temp dir.
        result = subprocess.run(  # nosec B603 -- fixed argv, shell disabled
            [sys.executable, "-m", "venv", str(venv)],
            capture_output=True,
            timeout=_INSTALL_TIMEOUT,
            check=False,
            env=smoke_env(),
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise SmokeFailure(f"venv creation failed: {error}") from error
    if result.returncode != 0:
        tail = result.stderr.decode("utf-8", "replace").strip().splitlines()
        detail = tail[-1] if tail else f"exit {result.returncode}"
        raise SmokeFailure(f"venv creation failed: {detail}")
    return _venv_python(venv)


def install_wheel(python: Path, wheel: Path, env: dict[str, str]) -> None:
    """Install the wheel into the smoke venv, offline by construction.

    Parameters
    ----------
    python
        Python executable inside the smoke environment.
    wheel
        Wheel to install.
    env
        Allowlisted environment for the pip subprocess.

    Returns
    -------
    None
        No value. A successful call completes the offline installation.

    Raises
    ------
    SmokeFailure
        The installation subprocess failed.
    """
    _run(
        [
            str(python),
            "-m",
            "pip",
            "install",
            "--quiet",
            "--no-input",
            "--no-index",
            str(wheel),
        ],
        cwd=Path(tempfile.gettempdir()),
        env=env,
        label="wheel install",
        timeout=_INSTALL_TIMEOUT,
    )


def probe_installed(python: Path, *, cwd: Path, env: dict[str, str]) -> dict[str, object]:
    """Import the package in the venv interpreter and report origin.

    Returns the probe's JSON: version, purelib, the resolved module
    files and the CLI's subcommand names. Raises SmokeFailure when
    the import itself fails (the nothing-installed arm without a
    PYTHONPATH crutch lands here).

    Parameters
    ----------
    python
        Python executable inside the smoke environment.
    cwd
        Working directory outside the source checkout.
    env
        Allowlisted environment for the probe subprocess.

    Returns
    -------
    dict[str, object]
        The collected import locations, version, purelib path, and available command
        names.

    Raises
    ------
    SmokeFailure
        The subprocess or its response could not be verified.
    """
    result = _run([str(python), "-c", _PROBE], cwd=cwd, env=env, label="origin probe")
    try:
        probe = json.loads(result.stdout.decode("utf-8").strip().splitlines()[-1])
    except (ValueError, IndexError) as error:
        raise SmokeFailure(f"origin probe printed no JSON verdict: {error}") from error
    if not isinstance(probe, dict) or "files" not in probe or "purelib" not in probe:
        raise SmokeFailure(f"origin probe verdict is malformed: {probe!r}")
    return probe


def run_smoke(wheel: Path, source_tree: Path, work: Path) -> list[str]:
    """Run the whole smoke; return the report lines on success.

    Parameters
    ----------
    wheel
        Path to the distribution under test.
    source_tree
        Checkout containing the fixture and report examples.
    work
        Scratch directory for the isolated venv and smoke inputs.

    Returns
    -------
    list[str]
        Ordered report lines for the successful installation and CLI checks.

    Raises
    ------
    SmokeFailure
        The wheel, origin, version, or a CLI smoke check failed.
    """
    expected_version = wheel_version(wheel)
    examples = source_tree / "examples"
    for needed in (examples / "fixtures.csv", examples / "sample-report"):
        if not needed.exists():
            raise SmokeFailure(f"source tree is missing a smoke input: {needed}")
    work.mkdir(parents=True, exist_ok=True)
    external = work / "external"
    external.mkdir(exist_ok=True)
    env = smoke_env()
    venv = work / "venv"
    python = create_venv(venv)
    install_wheel(python, wheel, env)
    report: list[str] = []
    probe = probe_installed(python, cwd=external, env=env)
    files = probe["files"]
    purelib = probe["purelib"]
    if not isinstance(files, dict) or not isinstance(purelib, str):
        raise SmokeFailure(f"origin probe verdict is malformed: {probe!r}")
    check_origin(files, purelib)
    check_version(str(probe["version"]), expected_version)
    report.append("origin: package, cli and mcp_server resolve in the isolated venv")
    report.append(f"version: installed {probe['version']} == wheel METADATA")
    commands = probe["commands"]
    if not isinstance(commands, list) or not commands:
        raise SmokeFailure("installed CLI exposes no subcommands")
    cli = _venv_script(venv, "model-protocol-lab")
    mcp = _venv_script(venv, "model-protocol-lab-mcp")
    _run([str(cli), "--help"], cwd=external, env=env, label="model-protocol-lab --help")
    for name in commands:
        _run(
            [str(cli), str(name), "--help"],
            cwd=external,
            env=env,
            label=f"model-protocol-lab {name} --help",
        )
    report.append(f"help: top level plus {len(commands)} subcommands render")
    installed_catalog = _run(
        [str(cli), "catalog"], cwd=external, env=env, label="installed catalog"
    ).stdout
    if not installed_catalog.strip():
        raise SmokeFailure("installed catalog printed nothing")
    source_catalog = _run(
        [sys.executable, "-c", _SOURCE_CATALOG],
        cwd=source_tree,
        env={**env, "PYTHONPATH": str(source_tree)},
        label="source-tree catalog",
    ).stdout
    if installed_catalog != source_catalog:
        raise SmokeFailure(
            "installed catalog output differs from the source tree's "
            f"({len(installed_catalog)} bytes vs {len(source_catalog)})"
        )
    report.append(f"catalog: {len(installed_catalog)} bytes, byte-identical to the source tree")
    csv_copy = external / "fixtures.csv"
    shutil.copyfile(examples / "fixtures.csv", csv_copy)
    built = external / "fixtures.json"
    _run(
        [str(cli), "fixtures", "build", str(csv_copy), "--output", str(built)],
        cwd=external,
        env=env,
        label="fixtures build",
    )
    inspected = _run(
        [str(cli), "inspect", str(built)], cwd=external, env=env, label="inspect"
    ).stdout
    if not inspected.strip():
        raise SmokeFailure("inspect printed no verdict for the built fixtures")
    report.append("fixtures build + inspect: round-trip on external inputs")
    report_a = external / "report_a"
    report_b = external / "report_b"
    shutil.copytree(examples / "sample-report", report_a)
    shutil.copytree(examples / "sample-report", report_b)
    _run(
        [str(cli), "diff-reports", str(report_a), str(report_b)],
        cwd=external,
        env=env,
        label="diff-reports on the sample report",
    )
    report.append("diff-reports: the sample report compares identical to its copy")
    _run(
        [str(cli), "pack", str(report_a)],
        cwd=external,
        env=env,
        label="pack the sample report",
    )
    bundle = external / "report_a.bundle.zip"
    if not bundle.is_file():
        raise SmokeFailure(f"pack did not produce the expected bundle: {bundle}")
    _run(
        [str(cli), "verify", "--bundle", str(bundle)],
        cwd=external,
        env=env,
        label="verify --bundle",
    )
    report.append("pack + verify --bundle: the sealed sample report verifies")
    _run([str(mcp), "--self-test"], cwd=external, env=env, label="MCP self-test")
    report.append("mcp: model-protocol-lab-mcp --self-test passes")
    return report


def _wheel_digest(wheel: Path) -> str:
    with wheel.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main(argv: list[str] | None = None) -> int:
    """Run the installed-wheel smoke from the command line.

    Parameters
    ----------
    argv
        Command-line arguments, or None to read the process arguments.

    Returns
    -------
    int
        Process status. Zero marks a successful smoke and one marks an artifact or setup
        failure.

    Raises
    ------
    SystemExit
        Argparse handles help or a usage error.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True, help="the wheel to smoke")
    parser.add_argument(
        "--source-tree",
        type=Path,
        default=Path("."),
        help="checkout carrying the smoke inputs (examples/) and the catalog comparison baseline",
    )
    parser.add_argument(
        "--work",
        type=Path,
        default=None,
        help="parent directory for the temporary venv and external inputs",
    )
    parser.add_argument(
        "--result-json",
        type=Path,
        default=None,
        help="on success, write a JSON result bound to the wheel's "
        "SHA-256 (consumed by tools/artifact_manifest.py)",
    )
    args = parser.parse_args(argv)
    try:
        wheel = args.wheel.resolve()
        work = args.work.resolve() if args.work is not None else None
        if work is not None:
            work.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="mpl_artifact_smoke_", dir=work) as directory:
            scratch = Path(directory)
            snapshot = scratch / wheel.name
            shutil.copyfile(wheel, snapshot)
            digest = _wheel_digest(snapshot)
            report = run_smoke(snapshot, args.source_tree.resolve(), scratch)
            if _wheel_digest(snapshot) != digest or _wheel_digest(wheel) != digest:
                raise SmokeFailure("wheel changed during the smoke test")
        if args.result_json is not None:
            result = {
                "tool": "artifact_smoke",
                "artifact": {"name": wheel.name, "sha256": digest},
                "report": report,
                "result": "passed",
            }
            args.result_json.write_text(
                json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
    except (OSError, SmokeFailure) as error:
        print(f"artifact smoke FAILED: {error}", file=sys.stderr)
        return 1
    for line in report:
        print(f"  {line}")
    print("artifact smoke: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
