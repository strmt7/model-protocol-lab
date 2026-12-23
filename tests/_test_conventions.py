"""Shared test-integrity conventions (cycle 282).

Two shared mechanisms retiring the Dec 16 flake-scan residuals:

- ``property_settings`` is the one hypothesis profile: derandomized
  (same examples on every run, so a failure reproduces from the code
  alone) with no per-example deadline (host load is not a property of
  the code under test). Per-test ``max_examples`` and justified
  health-check suppressions stay explicit at the call site.
- ``nonempty_glob`` / ``nonempty_rglob`` are the census-collection
  convention: a glob that matches nothing fails loudly instead of
  letting every per-file assertion in the loop pass vacuously.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from hypothesis import settings

if TYPE_CHECKING:
    from collections.abc import Iterable

    from hypothesis import HealthCheck


def property_settings(
    max_examples: int,
    suppress_health_check: Iterable[HealthCheck] = (),
) -> settings:
    """Return the shared derandomized, deadline-free hypothesis profile."""
    return settings(
        derandomize=True,
        deadline=None,
        max_examples=max_examples,
        suppress_health_check=list(suppress_health_check),
    )


def nonempty_glob(root: Path, *patterns: str) -> list[Path]:
    """Return the sorted union of ``root.glob`` matches, never empty."""
    matches = sorted({path for pattern in patterns for path in root.glob(pattern)})
    if not matches:
        raise AssertionError(
            f"census glob matched nothing: {root} patterns={patterns!r}; "
            "a vacuous loop would pass every per-file assertion"
        )
    return matches


def nonempty_rglob(root: Path, *patterns: str) -> list[Path]:
    """Return the sorted union of ``root.rglob`` matches, never empty."""
    matches = sorted({path for pattern in patterns for path in root.rglob(pattern)})
    if not matches:
        raise AssertionError(
            f"census rglob matched nothing: {root} patterns={patterns!r}; "
            "a vacuous loop would pass every per-file assertion"
        )
    return matches
