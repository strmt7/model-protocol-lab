"""Install and invoke the lab's isolated, self-hosted development crawler.

This product includes software developed by UncleCode (https://x.com/unclecode)
as part of the Crawl4AI project (https://github.com/unclecode/crawl4ai).

Adapted from strmt7/FlitzZip tools/crawl4ai_tool.py (MIT). FlitzZip-specific
machinery (Windows process-ownership contracts, NLTK security source builds,
repaired-wheel admission) is intentionally not ported: this repo installs the
upstream release directly with a fully hash-pinned dependency lock
(tools/requirements/crawl4ai.txt, enforced with --require-hashes). The
Chromium build Playwright downloads is identified by the revision pinned in
the hash-verified Playwright wheel's browsers.json; install verifies the
installed revision directory against it and records the revision in the
install receipt. Upstream publishes no content hash for the browser archives
themselves, so that download rests on HTTPS and the pinned revision alone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess  # nosec B404 -- subprocess is this tool's purpose; calls audited
import sys
import tempfile
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCK = ROOT / "tools" / "requirements" / "crawl4ai.txt"
VERSION = "0.9.5"
ATTRIBUTION = (
    "This product includes software developed by UncleCode (https://x.com/unclecode) "
    "as part of the Crawl4AI project (https://github.com/unclecode/crawl4ai)."
)


def cache_home(override: str | None = None) -> Path:
    """Resolve the portable crawler cache outside the source checkout.

    Parameters
    ----------
    override
        Absolute cache path, with an optional tilde. An unset value uses
        ``MPL_CRAWL4AI_HOME`` or the platform's per-user cache directory.

    Returns
    -------
    Path
        Resolved absolute cache path.

    Raises
    ------
    ValueError
        The explicit path is relative or resolves inside the source checkout.
    """
    selected = override or os.environ.get("MPL_CRAWL4AI_HOME")
    if selected:
        result = Path(selected).expanduser()
        if not result.is_absolute():
            raise ValueError("Crawler home must be an absolute path")
    elif sys.platform == "win32":
        result = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData/Local")))
        result = result / "model-protocol-lab/crawl4ai"
    elif sys.platform == "darwin":
        result = Path.home() / "Library/Caches/model-protocol-lab/crawl4ai"
    else:
        result = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
        result = result / "model-protocol-lab/crawl4ai"
    result = result.resolve()
    if result == ROOT or ROOT in result.parents:
        raise ValueError("Crawler environment must stay outside the source checkout")
    return result


def text_identity(path: Path) -> str:
    """Hash the bytes at ``path`` with CRLF normalized to LF."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def environment_paths(home: Path) -> tuple[Path, Path, str]:
    """Identify the interpreter for one locked crawler installation.

    Parameters
    ----------
    home
        External cache root.

    Returns
    -------
    tuple[Path, Path, str]
        Version-specific environment directory, interpreter path, and SHA-256
        of the lock after newline normalization.
    """
    identity = text_identity(LOCK)
    name = f"{VERSION}-py{sys.version_info.major}{sys.version_info.minor}-{identity[:16]}"
    directory = home / name
    python = directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return directory, python, identity


def tool_environment(home: Path) -> dict[str, str]:
    """Return the child process environment for crawler cache root ``home``.

    The returned copy includes Playwright and crawler cache settings and
    applies the integration's telemetry defaults. The litellm opt-outs
    use the spellings proven against litellm 1.114.2 (wave-23 BH23-3):
    ``LITELLM_TELEMETRY="False"`` alone does not stop its import-time
    model-cost-map fetch, while ``LITELLM_LOCAL_MODEL_COST_MAP="True"``
    (exact ``true``; ``"1"`` does not work) and
    ``LITELLM_OFFLINE_MODE="true"`` do. Wave 24 probed this closure's
    ``unclecode-litellm`` fork (D24-3): it honours ONLY
    ``LITELLM_LOCAL_MODEL_COST_MAP="True"`` -- ``LITELLM_OFFLINE_MODE``
    alone and ``=1`` both still fetch -- so that variable must never
    be removed in reliance on offline mode. Ambient credentials
    (Hugging Face, GitHub, DeepSource, OpenAI) are dropped rather
    than inherited: nothing in this closure needs one, and the hub
    is forced offline since no model download is legitimate here.
    """
    env = dict(os.environ)
    for name in (
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "GITHUB_TOKEN",
        "GH_TOKEN",
        "DEEPSOURCE_TOKEN",
        "OPENAI_API_KEY",
    ):
        env.pop(name, None)
    env.update(
        PLAYWRIGHT_BROWSERS_PATH=str(home / "browsers"),
        CRAWL4_AI_BASE_DIRECTORY=str(home / "data"),
        PYTHONUTF8="1",
        PYTHONNOUSERSITE="1",
        DO_NOT_TRACK="1",
        LITELLM_LOCAL_MODEL_COST_MAP="True",
        LITELLM_OFFLINE_MODE="true",
        LITELLM_TELEMETRY="False",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",  # noqa: S106 -- env flag, not a credential  # nosec B106 -- env flag name, not a credential
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    return env


def _run(args: list[str], env: dict[str, str], timeout: float = 900) -> None:
    """Run child ``args`` with ``env`` and a ``timeout`` in seconds.

    Capture UTF-8 output, including stderr, for a nonzero-exit exception.
    """
    # Callers build venv python/pip/playwright commands from the lock.
    subprocess.run(  # nosec B603 -- argv list, shell disabled
        args,
        env=env,
        timeout=timeout,
        check=True,
        text=True,
        encoding="utf-8",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        errors="replace",
    )


def verify_versions(python: Path, env: dict[str, str]) -> None:
    """Check the crawler package version in the selected interpreter.

    Parameters
    ----------
    python
        Interpreter executable inside the crawler environment.
    env
        Child process environment for the version probe.

    Raises
    ------
    ValueError
        The installed Crawl4AI version differs from the reviewed pin.
    subprocess.SubprocessError
        The version probe exits unsuccessfully or exceeds its deadline.
    """
    # Pinned crawl4ai venv interpreter, literal version probe.
    output = subprocess.run(  # nosec B603 -- fixed argv, shell disabled
        [
            str(python),
            "-c",
            "import importlib.metadata; print(importlib.metadata.version('crawl4ai'))",
        ],
        env=env,
        timeout=60,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    ).stdout.strip()
    if output != VERSION:
        raise ValueError(
            f"crawler version {output} does not match the reviewed integration {VERSION}"
        )


def _chromium_revision(browsers_json: str, name: str = "chromium") -> str:
    """Read the numeric revision for ``name`` from ``browsers_json``.

    Raise RuntimeError when the requested browser has no usable revision.
    """
    document = json.loads(browsers_json)
    browsers = document.get("browsers") if isinstance(document, dict) else None
    if not isinstance(browsers, list):
        raise RuntimeError("browsers.json does not contain a browser list")
    for browser in browsers:
        if isinstance(browser, dict) and browser.get("name") == name:
            revision = str(browser.get("revision", ""))
            if revision.isascii() and revision.isdigit():
                return revision
    raise RuntimeError(f"browsers.json does not pin a {name} revision")


def _pinned_chromium_revisions(python: Path, env: dict[str, str]) -> tuple[str, str, str]:
    """Read full Chromium and headless shell revisions from ``python``'s Playwright.

    The bounded child probe uses ``env`` and reads the manifest shipped in
    the hash-pinned wheel. Return the browser revision followed by the shell.
    """
    probe = (
        "import pathlib, playwright;"
        "print((pathlib.Path(playwright.__file__).parent"
        " / 'driver' / 'package' / 'browsers.json').read_text(encoding='utf-8'))"
    )
    # Pinned crawl4ai venv interpreter, literal browsers.json probe.
    completed = subprocess.run(  # nosec B603 -- fixed argv, shell disabled
        [str(python), "-c", probe],
        env=env,
        timeout=120,
        check=False,
        text=True,
        encoding="utf-8",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        errors="replace",
    )
    if completed.returncode != 0 or not completed.stdout:
        raise RuntimeError("could not read browsers.json from the installed Playwright")
    return (
        _chromium_revision(completed.stdout),
        _chromium_revision(completed.stdout, "chromium-headless-shell"),
        # Playwright installs ffmpeg beside Chromium for video capture;
        # the reuse check must cover it or a cache missing ffmpeg is
        # silently reused (wave-24 ffmpeg lead).
        _chromium_revision(completed.stdout, "ffmpeg"),
    )


def _browser_revisions_present(env: dict[str, str], chromium: str, shell: str, ffmpeg: str) -> bool:
    """Check chromium, shell and ffmpeg revisions in the browser cache from ``env``."""
    browsers = Path(env["PLAYWRIGHT_BROWSERS_PATH"])
    return (
        (browsers / f"chromium-{chromium}").is_dir()
        and (browsers / f"chromium_headless_shell-{shell}").is_dir()
        and (browsers / f"ffmpeg-{ffmpeg}").is_dir()
    )


def _can_reuse_install(receipt: Path, python: Path, identity: str, env: dict[str, str]) -> bool:
    """Determine whether the crawler cache can be reused.

    Parameters
    ----------
    receipt
        Existing cache's installation receipt file.
    python
        Interpreter expected to host the cached installation.
    identity
        Normalized digest of the current dependency lock.
    env
        Child process environment with the intended Chromium cache path.

    Returns
    -------
    bool
        Whether the cached interpreter, dependency identity, and both
        pinned browser revision directories pass the reuse checks.
    """
    if not receipt.is_file() or not python.is_file():
        return False
    try:
        recorded = json.loads(receipt.read_text(encoding="utf-8"))
        if not isinstance(recorded, dict) or (
            recorded.get("schema") != 1
            or recorded.get("version") != VERSION
            or recorded.get("lock_sha256") != identity
        ):
            return False
        verify_versions(python, env)
        chromium, shell, ffmpeg = _pinned_chromium_revisions(python, env)
    except (FileNotFoundError, ValueError, RuntimeError, subprocess.SubprocessError):
        return False
    return (
        recorded.get("chromium_revision") == chromium
        and recorded.get("chromium_headless_shell_revision", shell) == shell
        and recorded.get("ffmpeg_revision", ffmpeg) == ffmpeg
        and _browser_revisions_present(env, chromium, shell, ffmpeg)
    )


def _write_install_receipt(
    receipt: Path, identity: str, chromium: str, shell: str, ffmpeg: str
) -> None:
    """Publish the verified crawler identity in one file replacement.

    Bind ``receipt`` to lock digest ``identity`` and the pinned ``chromium``
    and ``shell`` revisions. Clean up any temporary file on failure.
    """
    record = {
        "schema": 1,
        "version": VERSION,
        "lock_sha256": identity,
        "platform": platform.system(),
        "chromium_revision": chromium,
        "chromium_headless_shell_revision": shell,
        "ffmpeg_revision": ffmpeg,
    }
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=receipt.parent, prefix=".install-", delete=False
        ) as output:
            temporary = Path(output.name)
            json.dump(record, output)
            output.write("\n")
        temporary.replace(receipt)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def install(home: Path) -> Path:
    """Provision or reuse the locked crawler and its Chromium components.

    Parameters
    ----------
    home
        External cache root that owns the Python environment, downloads, and
        local receipt. Provisioning may contact the package and browser hosts.

    Returns
    -------
    Path
        Isolated interpreter whose installed crawler version and pinned
        browser directories have passed the checks.

    Raises
    ------
    ValueError
        The installed crawler version differs from the pin after provisioning.
    RuntimeError
        Playwright's browser revisions are missing or the download is incomplete.
    subprocess.SubprocessError
        A provisioning child exits unsuccessfully or exceeds its deadline.
    """
    directory, python, identity = environment_paths(home)
    receipt = directory / "install-receipt.json"
    env = tool_environment(home)
    if _can_reuse_install(receipt, python, identity, env):
        return python
    home.mkdir(parents=True, exist_ok=True)
    if not python.exists():
        venv.EnvBuilder(with_pip=True).create(directory)
    _run(
        [
            str(python),
            "-m",
            "pip",
            "install",
            "--quiet",
            "--disable-pip-version-check",
            "--no-input",
            "--require-hashes",
            "-r",
            str(LOCK),
        ],
        env,
        timeout=1800,
    )
    _run([str(python), "-m", "pip", "check"], env, timeout=120)
    verify_versions(python, env)
    _run([str(python), "-m", "playwright", "install", "chromium"], env, timeout=1800)
    chromium, shell, ffmpeg = _pinned_chromium_revisions(python, env)
    if not _browser_revisions_present(env, chromium, shell, ffmpeg):
        raise RuntimeError(
            f"Playwright browser cache is missing pinned Chromium {chromium}, "
            f"shell {shell} or ffmpeg {ffmpeg}"
        )
    _write_install_receipt(receipt, identity, chromium, shell, ffmpeg)
    return python


def doctor(home: Path) -> bool:
    """Print crawler cache and installation diagnostics for ``home`` as JSON.

    If the interpreter exists, include pip's dependency check and the exact
    crawler-version check. The command uses the existing installation only.
    """
    directory, python, identity = environment_paths(home)
    report = {
        "version": VERSION,
        "lock_sha256": identity,
        "home": str(home),
        "directory": str(directory),
        "python_exists": python.exists(),
    }
    if python.exists():
        env = tool_environment(home)
        try:
            _run([str(python), "-m", "pip", "check"], env, timeout=120)
            report["pip_check"] = "ok"
        except subprocess.CalledProcessError as exc:
            report["pip_check"] = f"failed: {exc}"
        try:
            verify_versions(python, env)
            report["version_check"] = "ok"
        except (ValueError, subprocess.CalledProcessError) as exc:
            report["version_check"] = f"failed: {exc}"
    print(json.dumps(report, indent=2))
    return bool(
        report["python_exists"]
        and report.get("pip_check") == "ok"
        and report.get("version_check") == "ok"
    )


def check_lock(home: Path, requirements: Path = LOCK) -> None:
    """Resolve the package lock in an isolated disposable environment.

    Parameters
    ----------
    home
        External root for the temporary environment.
    requirements
        Hash-pinned requirements file to resolve. The crawler lock is the default.

    Raises
    ------
    subprocess.SubprocessError
        The resolver exits unsuccessfully or exceeds its deadline.

    On success, print JSON containing the normalized lock digest. The resolver
    runs in dry-run mode.
    """
    lines = [
        line.strip()
        for line in requirements.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not lines:
        raise ValueError("requirements lock contains no pins")
    home.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lock-validation-", dir=home) as owned:
        directory = Path(owned)
        venv.EnvBuilder(with_pip=True).create(directory)
        python = directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        _run(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "--dry-run",
                "--ignore-installed",
                "--disable-pip-version-check",
                "--no-input",
                "--require-hashes",
                "-r",
                str(requirements),
            ],
            tool_environment(home),
            timeout=900,
        )
    print(json.dumps({"dependency_lock": "resolved", "lock_sha256": text_identity(requirements)}))


def main(argv: list[str] | None = None) -> int:
    """Run the selected crawler maintenance or research command.

    Parameters
    ----------
    argv
        Arguments without the program name. None uses the process arguments.

    Returns
    -------
    int
        Zero for completed maintenance, or the exit status of the delegated
        Crawl4AI or qualification command.

    Raises
    ------
    SystemExit
        The parser handles help or rejects invalid arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__, epilog=ATTRIBUTION)
    parser.add_argument(
        "--home",
        help="Absolute external cache root; environment override: MPL_CRAWL4AI_HOME",
    )
    parser.add_argument("command", choices=("install", "doctor", "crawl", "qualify", "check-lock"))
    parser.add_argument(
        "arguments",
        nargs=argparse.REMAINDER,
        help="Arguments forwarded to the selected tool",
    )
    args = parser.parse_args(argv)
    remaining = args.arguments
    if remaining and remaining[0] == "--":
        remaining = remaining[1:]
    home = cache_home(args.home)
    env = tool_environment(home)
    if args.command == "check-lock":
        if remaining:
            parser.error("check-lock takes no additional arguments")
        check_lock(home)
        return 0
    if args.command == "install":
        if remaining:
            parser.error("install takes no additional arguments")
        python = install(home)
        print(json.dumps({"installed": VERSION, "python": str(python)}))
        return 0
    if args.command == "doctor":
        if remaining:
            parser.error("doctor takes no additional arguments")
        return 0 if doctor(home) else 1
    python = install(home)
    if args.command == "crawl":
        command = [str(python), "-m", "crawl4ai.cli", "crawl", *remaining]
    else:
        command = [str(python), "-m", "tools.crawl4ai_research", args.command, *remaining]
    # Operator-tail forwarding: executable/module are fixed (pinned
    # venv python -m crawl4ai.cli / tools.crawl4ai_research); the
    # remaining argv is the operator's own CLI tail, argv-list form
    # so no shell interpretation. Intentional, not fixed-argv.
    completed = subprocess.run(  # nosec B603 -- operator tail, shell disabled
        command, env=env, timeout=1800, check=False
    )
    return completed.returncode


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        print(f"crawl4ai: {error}", file=sys.stderr)
        raise SystemExit(1) from error
