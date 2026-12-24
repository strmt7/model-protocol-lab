#!/usr/bin/env python3
"""Print the test modules of one W3-3 layer, one per line.

Who uses this on Monday morning: a contributor (or a CI job) who
needs to run only the tests that work in the environment at hand --
the base layer on a .[dev]-only or Windows setup, the HF layer where
the adapter stack is installed -- without hand-maintaining a file
list. The single source of truth is tests/test_layers.json (pinned
against an AST import scan by tests/test_w3_test_layers.py); this
tool only reads it.

Usage:
    python tools/layer_paths.py --layer base            # tests/test_*.py paths
    python tools/layer_paths.py --layer hf --format modules
    python -m pytest -q $(python tools/layer_paths.py --layer base)
    python -m unittest $(python tools/layer_paths.py --layer base --format modules)

Layers: base, hf, posix, excluded (hf + posix), all.
Formats: paths (tests/<file>) or modules (tests.<stem>, for unittest).
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST = REPO_ROOT / "tests" / "test_layers.json"
LAYERS = ("base", "hf", "posix", "excluded", "all")


def layer_members(manifest: dict[str, Any], layer: str) -> list[str]:
    """Return the sorted module filenames for one layer."""
    if not isinstance(manifest, dict) or not isinstance(manifest.get("layers"), dict):
        raise ValueError("test layer manifest is malformed")
    layers = manifest["layers"]
    if layer in layers:
        members = layers[layer]
    elif layer == "excluded":
        members = (
            layers.get("hf", []) + layers.get("posix", [])
            if isinstance(layers.get("hf"), list) and isinstance(layers.get("posix"), list)
            else None
        )
    elif layer == "all":
        members = (
            [name for values in layers.values() for name in values]
            if all(isinstance(values, list) for values in layers.values())
            else None
        )
    else:
        raise ValueError(f"unknown layer: {layer!r} (expected one of {', '.join(LAYERS)})")
    if (
        not isinstance(members, list)
        or not members
        or any(
            not isinstance(name, str)
            or not name.startswith("test_")
            or not name.endswith(".py")
            or "/" in name
            or "\\" in name
            for name in members
        )
        or len(set(members)) != len(members)
    ):
        raise ValueError(f"test layer {layer!r} is empty or malformed")
    return sorted(members)


def main(argv: list[str] | None = None) -> int:
    """Run the layer-paths printer."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--layer", required=True, choices=LAYERS)
    parser.add_argument("--format", choices=("paths", "modules"), default="paths")
    args = parser.parse_args(argv)
    try:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        members = layer_members(manifest, args.layer)
    except (OSError, ValueError) as error:
        print(f"layer_paths: {error}", file=sys.stderr)
        return 1
    lines = [
        f"tests/{name}" if args.format == "paths" else f"tests.{Path(name).stem}"
        for name in members
    ]
    # Byte-exact output is the contract: the documented use is shell
    # command substitution (`pytest $(python tools/layer_paths.py
    # ...)`), and a Windows text-mode stdout translates "\n" to
    # "\r\n", gluing a carriage return onto every printed path so
    # the consumer rejects paths that exist (proven by the first
    # Windows portable run, W3-6). Write bytes so the output is
    # identical on every platform.
    data = ("\n".join(lines) + "\n").encode("utf-8")
    return _emit(data)


def _emit(data: bytes) -> int:
    """Write ``data`` to stdout; 0 on success, 1 on a dead consumer.

    A filter whose consumer has gone away -- a pipe whose read end
    closed (`| head`, a dead downstream), or fd 1 closed before the
    interpreter started, which leaves ``sys.stdout`` as None -- must
    die quietly: no BrokenPipeError traceback, and fd 1 redirected
    to devnull so the interpreter-shutdown flush cannot print one
    either (the CPython documentation's BrokenPipeError idiom).
    The exit code is the conventional 1: the tool produced no
    output, so it must not report success.
    """
    try:
        buffer = getattr(sys.stdout, "buffer", None)
        if buffer is not None:
            buffer.write(data)
            buffer.flush()
            return 0
        if sys.stdout is None:
            raise BrokenPipeError("standard output is closed")
        sys.stdout.write(data.decode("utf-8"))
        sys.stdout.flush()
        return 0
    except OSError as exc:
        # A dead reader surfaces as EPIPE on POSIX but as EINVAL
        # on Windows (RR-18 follow-up): both are the quiet death
        # this function exists to produce. Anything else is a
        # real write failure and propagates.
        if not isinstance(exc, BrokenPipeError) and exc.errno not in (errno.EPIPE, errno.EINVAL):
            raise
        with contextlib.suppress(OSError):
            os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
        return 1


if __name__ == "__main__":
    sys.exit(main())
