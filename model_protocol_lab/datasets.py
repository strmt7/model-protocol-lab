"""Bounded JSON fixture loading without executable configuration."""

import json
import os
import re
import stat
from pathlib import Path
from typing import Any, Literal, NoReturn

from .core import (
    AdmissionError,
    BudgetRefusalError,
    Fixture,
    InvalidInputError,
    Message,
    Split,
)

MAX_BYTES = 2_000_000
MAX_CASES_PER_SPLIT = 100
MAX_MESSAGES = 21
MAX_TEXT = 16_384


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Return the unique object."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise AdmissionError("Duplicate JSON field")
        result[key] = value
    return result


def _reject_constant(_value: str) -> NoReturn:
    """Return the reject constant."""
    raise AdmissionError("Nonfinite JSON")


_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def _fields(value: Any, expected: tuple[str, ...]) -> None:
    """Fields."""
    if type(value) is not dict or set(value) != set(expected):
        raise AdmissionError("Unexpected or missing JSON fields")


def _text(value: Any, *, nonblank: bool = False) -> str:
    """Return the text."""
    if type(value) is not str or len(value) > MAX_TEXT:
        raise AdmissionError("Invalid or oversized text field")
    if _SURROGATE_RE.search(value) is not None:
        # Escape-form surrogates in the source decode to lone
        # surrogates, which no UTF-8 fixture file can store; the
        # serializer refuses them (cycle 86), so the loader must too
        # (cycle 172). The check runs on the decoded value, so a
        # valid surrogate pair (one astral character) is unaffected.
        raise AdmissionError("Text field contains a lone surrogate")
    if nonblank and not value.strip():
        raise AdmissionError("Blank identifier")
    return value


def _fixture(value: Any, label: str) -> Fixture:
    """Return the fixture."""
    _fields(value, ("id", "group", "messages", "expected"))
    messages = value["messages"]
    if type(messages) is not list or not 1 <= len(messages) <= MAX_MESSAGES:
        raise AdmissionError(f"{label}: conversation must have 1-{MAX_MESSAGES} messages")
    parsed = []
    for index, item in enumerate(messages):
        _fields(item, ("role", "content"))
        role = item["role"]
        if role != ("user" if index % 2 == 0 else "assistant"):
            raise AdmissionError(f"{label}: conversation must alternate user/assistant")
        parsed.append(Message(role, _text(item["content"])))
    if parsed[-1].role != "user":
        raise AdmissionError(f"{label}: conversation must end with user")
    return Fixture(
        _text(value["id"], nonblank=True),
        tuple(parsed),
        _text(value["expected"]),
        _text(value["group"], nonblank=True),
    )


def parse_dataset(text: str) -> Split:
    """Parse and validate a JSON dataset within the fixture byte limit.

    Parameters
    ----------
    text
        JSON text encodable as UTF-8. Object keys must be unique. The top-level
        object holds ``search`` and ``held_out`` arrays with bounded fixture counts.

    Returns
    -------
    Split
        Admitted search and held-out fixtures with validated message order
        and split isolation.

    Raises
    ------
    ValueError
        The input exceeds the byte limit, has invalid JSON syntax, or fails
        structural or fixture validation.
    """
    if type(text) is not str:
        raise InvalidInputError("Dataset exceeds size limit")
    try:
        encoded_size = len(text.encode("utf-8"))
    except UnicodeEncodeError:
        # A raw lone surrogate in the source text cannot be encoded
        # at all; name it in the module's vocabulary instead of
        # leaking the codec's error (cycle 172).
        raise AdmissionError("Dataset text contains a lone surrogate") from None
    if encoded_size > MAX_BYTES:
        raise BudgetRefusalError("Dataset exceeds size limit")
    try:
        raw = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except RecursionError:
        # Deeply nested input within the byte cap exhausts the parser stack;
        # report it in the module's error vocabulary, not as a bare RuntimeError.
        raise AdmissionError("Dataset nesting too deep") from None
    _fields(raw, ("search", "held_out"))
    partitions = []
    for name in ("search", "held_out"):
        values = raw[name]
        if type(values) is not list or not 1 <= len(values) <= MAX_CASES_PER_SPLIT:
            raise AdmissionError("Invalid fixture count")
        partitions.append(
            tuple(_fixture(value, f"{name}[{index}]") for index, value in enumerate(values))
        )
    return Split(*partitions)


def _stat_not_regular(path: Path) -> bool:
    """Classify a failed open when ``path`` still resolves to a non-regular file."""
    try:
        return not stat.S_ISREG(os.stat(path).st_mode)
    except OSError:
        return False


def _read_fixture_text(path: str | Path, *, kind: Literal["fixture", "authoring"]) -> str:
    """Read bounded UTF-8 fixture text from a regular file.

    Parameters
    ----------
    path
        Local path to read using the shared fixture byte limit.
    kind
        Diagnostic vocabulary for a JSON fixture or CSV authoring file.

    Returns
    -------
    str
        Decoded text with original line endings.

    Raises
    ------
    ValueError
        If the input is unreadable, non-regular, oversized, or invalid UTF-8.
    """
    label = kind.capitalize()
    if not isinstance(path, (str, Path)):
        raise InvalidInputError(f"Invalid {kind} path")
    target = Path(path)
    # A FIFO can block on open. Validate the opened descriptor after the
    # nonblocking open so a separate path check cannot admit a replaced file.
    try:
        fd = os.open(target, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    except OSError:
        # Windows can refuse an open before we get a descriptor to classify.
        if _stat_not_regular(target):
            raise InvalidInputError(f"{label} path is not a regular file") from None
        raise InvalidInputError(f"Unreadable {kind} file") from None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise InvalidInputError(f"{label} path is not a regular file")
        with os.fdopen(fd, "rb") as handle:
            fd = -1  # ownership moved to the file object
            try:
                content = handle.read(MAX_BYTES + 1)
            except OSError:
                # Some procfs entries pass S_ISREG and still fail on read.
                raise AdmissionError(f"Unreadable {kind} file") from None
    finally:
        if fd != -1:
            os.close(fd)
    if len(content) > MAX_BYTES:
        source = "Dataset" if kind == "fixture" else "Authoring file"
        raise BudgetRefusalError(f"{source} exceeds size limit")
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        raise AdmissionError(f"{label} file is not valid UTF-8") from None


def load_dataset(path: str | Path) -> Split:
    """Read and validate a size-bounded UTF-8 JSON dataset file.

    Parameters
    ----------
    path
        Path to an existing regular file within the fixture byte limit.

    Returns
    -------
    Split
        The search and held-out fixtures validated by ``parse_dataset``.

    Raises
    ------
    ValueError
        The path, contents, encoding, or fixture structure is inadmissible.
    """
    return parse_dataset(_read_fixture_text(path, kind="fixture"))
