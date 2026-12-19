"""Author evaluation fixtures from a compact CSV source.

The lab's runtime schema is strict JSON with a search/held-out discipline
(ID uniqueness, group non-overlap across partitions, no identical message
sequences across partitions, NFC-normalized comparisons). Hand-writing that
JSON is verbose and the discipline is easy to violate; this module offers a
compact authoring surface -- one CSV row per fixture -- that enforces the
discipline at *build* time, before any file is written:

- the ``partition`` column assigns every fixture explicitly, so leakage is
  caught while authoring (with row numbers) instead of at ``inspect`` time;
- the emitted JSON is round-tripped through the strict
  :func:`datasets.parse_dataset` loader before it is returned, so a built
  file satisfies the runtime schema by construction -- the builder refuses
  to produce a violating file.

CSV layout (header row required)::

    id,group,partition,expected,user_1,assistant_1,user_2,assistant_2,...

``partition`` is exactly ``search`` or ``held_out``. Message columns must
form ``user_1, assistant_1, user_2, ...`` pairs in order, starting with
``user_1``; the conversation ends at the first empty message cell, and an
empty cell followed by a non-empty later cell is an error (so empty-string
message content is not expressible here -- use JSON for that). Cells are
used verbatim: no whitespace stripping, no formula evaluation. Quoted cells
may contain newlines. Limits mirror the runtime schema (2 MB source, 100
fixtures per partition, 21 messages, 16,384 characters per cell).

``fixtures build`` also runs a special-token literal audit over the built
split (see :func:`audit_special_token_literals`) and records the findings
in a ``<output>.audit.json`` sidecar next to the fixture file. The findings
cannot live inside the fixture JSON itself: the strict runtime schema
(:func:`datasets.parse_dataset`) rejects any top-level key beyond
``search``/``held_out``, so an in-file ``_audit`` key would make the built
file unloadable. Findings are warnings only and never block the build.
"""

import contextlib
import csv
import io
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from .core import (
    BudgetRefusalError,
    Fixture,
    Format,
    InvalidInputError,
    Message,
    Split,
)
from .datasets import (
    MAX_BYTES,
    MAX_CASES_PER_SPLIT,
    MAX_MESSAGES,
    MAX_TEXT,
    _read_fixture_text,
    parse_dataset,
)

_FIXED_COLUMNS = ("id", "group", "partition", "expected")
_PARTITIONS = ("search", "held_out")

_CONTROL_CHARS = re.compile(
    r"[\x00-\x1f\x7f-\x9f\ud800-\udfff\u200e\u200f\u2028\u2029\u202a-\u202e\u2066-\u2069]"
)
# Lone surrogates are stripped too: they crash strict stream writes with
# UnicodeEncodeError and are never valid text on their own. The \u200e-\u2069
# ranges strip Unicode bidi controls: hostile authoring input like
# "safe-\u202e-evil" renders right-to-left (Trojan Source spoofing,
# CVE-2021-42574), and U+2028/U+2029 break line discipline. Other invisible
# format characters (BOM, zero-width space, soft hyphen, ...) are deliberately
# preserved: they are diagnostically valuable in error messages (e.g. a
# BOM-prefixed CSV header shows the operator exactly why it was rejected)
# and cannot reorder displayed text. Mirrors cli._CONTROL_CHARS.


def _safe(value: str) -> str:
    """Strip control characters so hostile authoring input cannot inject
    terminal escape sequences into error messages, and apply the R4-7
    200-character preview cap: before the cap, one 131,071-character
    id produced a 131,115-character exception message (oversight
    security S-9a).
    """
    cleaned = _CONTROL_CHARS.sub("", value)
    if len(cleaned) > 200:
        return cleaned[:200] + "..."
    return cleaned


def read_authoring_file(path: str | Path) -> str:
    """Read bounded UTF-8 authoring input from a regular local file.

    Parameters
    ----------
    path
        Local file path. The byte limit is ``MAX_BYTES``.

    Returns
    -------
    str
        Decoded file content with its original line endings.

    Raises
    ------
    ValueError
        If the path is invalid or unreadable, the file is non-regular or
        oversized, or its bytes are invalid UTF-8.
    """
    return _read_fixture_text(path, kind="authoring")


def _expected_message_headers(count: int) -> tuple[str, ...]:
    """Return the expected message headers."""
    headers: list[str] = []
    index = 1
    while len(headers) < count:
        headers.append(f"user_{index}")
        if len(headers) < count:
            headers.append(f"assistant_{index}")
            index += 1
    return tuple(headers)


def parse_fixture_csv(text: str) -> tuple[Split, list[str]]:
    """Parse authoring CSV and validate fixture separation.

    Parameters
    ----------
    text
        CSV source within ``MAX_BYTES`` when encoded as UTF-8. Both
        partitions must have fixtures and valid alternating message columns.

    Returns
    -------
    tuple[Split, list[str]]
        Validated search and held-out split and the IDs of fixtures whose
        empty expected answer causes a vacuous pass.

    Raises
    ------
    ValueError
        If the source violates encoding, size, column, row, partition, or
        separation rules. Row errors identify their source line when available.
    """
    if type(text) is not str:
        raise InvalidInputError("CSV source must be text")
    try:
        source_size = len(text.encode("utf-8"))
    except UnicodeEncodeError:
        # A raw lone surrogate cannot be encoded at all; name it in
        # the module's vocabulary instead of leaking the codec's
        # error (cycle 172).
        raise InvalidInputError("CSV source contains a lone surrogate") from None
    if source_size > MAX_BYTES:
        raise BudgetRefusalError("CSV source exceeds size limit")
    reader = csv.reader(io.StringIO(text))
    header: list[str] | None = None
    rows: list[tuple[int, list[str]]] = []
    try:
        for record in reader:
            if header is None:
                if not record or all(not cell for cell in record):
                    continue  # leading blank lines are not a header
                header = record
                continue
            if not record or all(not cell for cell in record):
                continue  # blank lines between rows carry no fixture
            rows.append((reader.line_num, record))
    except csv.Error as exc:
        # A single field bigger than the csv module's field limit (131072
        # chars) aborts the parser before the per-cell MAX_TEXT check below
        # can run; normalize it to ValueError so callers (which catch only
        # ValueError) report a fixed error instead of a traceback. Other
        # parse errors (e.g. bare-CR line endings) raise csv.Error too and
        # must not be misreported as a size problem (cycle 172).
        if "field larger than field limit" in str(exc):
            raise BudgetRefusalError(
                f"CSV field exceeds the parser limit near row {reader.line_num}"
            ) from None
        raise InvalidInputError(f"CSV parse error near row {reader.line_num}") from None
    if header is None:
        raise InvalidInputError("CSV source has no header row")
    if tuple(header[:4]) != _FIXED_COLUMNS:
        raise InvalidInputError(
            "CSV header must start with 'id,group,partition,expected', "
            f"got {','.join(_safe(cell) for cell in header[:4])!r}"
        )
    message_headers = tuple(header[4:])
    if not 1 <= len(message_headers) <= MAX_MESSAGES:
        raise InvalidInputError(
            f"CSV needs 1-{MAX_MESSAGES} message columns after 'expected', "
            f"got {len(message_headers)}"
        )
    if message_headers != _expected_message_headers(len(message_headers)):
        raise InvalidInputError(
            "Message columns must be 'user_1,assistant_1,user_2,...' in order, "
            f"got {','.join(_safe(cell) for cell in message_headers)!r}"
        )
    if len(rows) > 2 * MAX_CASES_PER_SPLIT:
        raise BudgetRefusalError(f"CSV holds more than {2 * MAX_CASES_PER_SPLIT} fixtures")
    search: list[Fixture] = []
    held_out: list[Fixture] = []
    empty_expected: list[str] = []
    for line_num, record in rows:
        label = f"row {line_num}"
        cells = list(record) + [""] * (len(header) - len(record))
        if len(cells) > len(header):
            raise InvalidInputError(f"{label}: {len(record)} cells, header has {len(header)}")
        fid, group, partition, expected = cells[0], cells[1], cells[2], cells[3]
        if not fid.strip():
            raise InvalidInputError(f"{label}: fixture id is blank")
        if not group.strip():
            raise InvalidInputError(f"{label} (id {_safe(fid)!r}): fixture group is blank")
        if partition not in _PARTITIONS:
            raise InvalidInputError(
                f"{label} (id {_safe(fid)!r}): partition must be 'search' or "
                f"'held_out', got {_safe(partition)!r}"
            )
        texts = cells[4:]
        # id and group obey the same MAX_TEXT limit as the message cells
        # and expected: the JSON schema enforces it on every field, and
        # split_to_json_text refuses oversized identifiers, so accepting
        # them here would return a Split its own writer rejects
        # (red-team A1, cycle 172).
        if (
            len(fid) > MAX_TEXT
            or len(group) > MAX_TEXT
            or any(len(cell) > MAX_TEXT for cell in texts)
            or len(expected) > MAX_TEXT
        ):
            raise BudgetRefusalError(f"{label} (id {_safe(fid)!r}): text field exceeds size limit")
        if not texts[0]:
            raise InvalidInputError(f"{label} (id {_safe(fid)!r}): fixture needs a user_1 message")
        messages: list[Message] = []
        ended = False
        for position, cell in enumerate(texts):
            if not cell:
                ended = True
                continue
            if ended:
                raise InvalidInputError(
                    f"{label} (id {_safe(fid)!r}): empty message followed by content "
                    f"at {message_headers[position]!r}"
                )
            role: Literal["user", "assistant"] = "user" if position % 2 == 0 else "assistant"
            messages.append(Message(role, cell))
        if messages[-1].role != "user":
            raise InvalidInputError(
                f"{label} (id {_safe(fid)!r}): conversation must end with a user message"
            )
        fixture = Fixture(id=fid, messages=tuple(messages), expected=expected, group=group)
        if not expected:
            empty_expected.append(fid)
        (search if partition == "search" else held_out).append(fixture)
    for name, cases in (("search", search), ("held_out", held_out)):
        if not cases:
            raise InvalidInputError(f"CSV has no '{name}' fixtures")
        if len(cases) > MAX_CASES_PER_SPLIT:
            raise BudgetRefusalError(f"CSV has more than {MAX_CASES_PER_SPLIT} '{name}' fixtures")
    # The Split constructor enforces the search/held-out discipline (global
    # ID uniqueness, group non-overlap, identical-message leakage, all
    # NFC-normalized); a violation raises here, before any file is written.
    try:
        split = Split(tuple(search), tuple(held_out))
    except ValueError as exc:
        raise InvalidInputError(f"CSV fixtures violate the split discipline: {exc}") from None
    return split, empty_expected


def split_to_json_text(split: Split) -> str:
    """Serialize a split to the strict fixture JSON, verified by construction.

    Parameters
    ----------
    split
        Validated search and held-out fixtures.

    Returns
    -------
    str
        Indented fixture JSON with a trailing line feed, checked by the
        normal dataset parser before it is returned.

    Raises
    ------
    ValueError
        If the input is of the wrong type or violates the parser's schema,
        encoding, or size rules.
    """
    if type(split) is not Split:
        raise InvalidInputError("split_to_json_text needs a Split")

    def fixture_json(case: Fixture) -> dict[str, Any]:
        """Return the fixture json."""
        return {
            "id": case.id,
            "group": case.group,
            "messages": [
                {"role": message.role, "content": message.content} for message in case.messages
            ],
            "expected": case.expected,
        }

    payload = {
        "search": [fixture_json(case) for case in split.search],
        "held_out": [fixture_json(case) for case in split.held_out],
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    # A lone surrogate is legal in a Python str but cannot be encoded to the
    # UTF-8 bytes a fixture file requires. Refuse deliberately with the fixed
    # ValueError vocabulary instead of letting the encode (or the later file
    # write) die with a bare UnicodeEncodeError.
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise InvalidInputError(
            "split_to_json_text: fixture text contains a lone surrogate "
            "(not valid Unicode -- cannot be written to a UTF-8 fixture file)"
        ) from exc
    # By-construction guarantee: the runtime loader must accept what we emit.
    parse_dataset(text)
    return text


def write_fixture_file(text: str, path: str | Path) -> Path:
    """Write built fixture JSON to a new file with owner-only permissions.

    Parameters
    ----------
    text
        UTF-8 encodable fixture text, written with its original line endings.
    path
        New local filename whose parent directory already exists.

    Returns
    -------
    Path
        Path to the exclusively created file, requested with mode ``0o600``.

    Raises
    ------
    ValueError
        If the inputs are invalid or the file cannot be created exclusively.
    OSError
        If writing fails after creation. The writer attempts to remove the
        partial file before propagating the error.
    UnicodeEncodeError
        If the text contains a lone surrogate.
    """
    if type(text) is not str:
        raise InvalidInputError("Fixture text must be a string")
    if not isinstance(path, (str, Path)):
        raise InvalidInputError("Invalid fixture output path")
    target = Path(path)
    if target.parent != Path(".") and not target.parent.is_dir():
        raise InvalidInputError("Fixture output parent directory does not exist")
    try:
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        raise InvalidInputError("Fixture output already exists; use a fresh path") from None
    except OSError:
        raise InvalidInputError("Fixture output is not writable") from None
    try:
        # newline="" — the text is the file's exact content (a
        # built fixture is re-read byte-faithfully); text-mode
        # newline translation (CRLF on Windows) would smuggle \r
        # into the last field of every CSV line (RR-18 follow-up).
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            fd = -1  # ownership moved to the file object
            handle.write(text)
    except BaseException:
        # A partial write must not leave a half-built fixture file
        # behind. Close before unlinking: when fdopen itself failed
        # the descriptor is still ours, and on Windows an open file
        # cannot be unlinked — the partial would survive the very
        # cleanup this branch exists to perform (RR-18 follow-up;
        # same defect class as the pack writer's fix).
        if fd != -1:
            with contextlib.suppress(OSError):
                os.close(fd)
            fd = -1
        with contextlib.suppress(OSError):
            os.unlink(target)
        raise
    finally:
        if fd != -1:
            os.close(fd)
    return target


# ---------------------------------------------------------------------------
# Special-token literal audit (fixture hygiene).
#
# Advisory GHSA-g5f9-3xfg-p9mf (Decepticon v1.1.17): role-boundary forgery via
# chat-template special-token literals embedded in untrusted input that is
# later composed into an LLM context. For the lab this is a fixture-hygiene
# property: a fixture whose message text contains a literal such as
# ``<|im_start|>`` would poison the experiment, because the measured
# "boundary" would come from the fixture text rather than the model.
#
# The audit scans fixture message contents for exact, case-sensitive
# substring matches against the special-token inventory of the candidate
# formats under test. The inventory is *derived from the formats
# themselves* (their bos/user_prefix/assistant_prefix/turn_end framing
# fields, plus the optional per-role turn terminators and open suffix when
# set), never from a hardcoded token list, so the audit stays in sync with
# whatever catalog the operator audits against. The extractor is
# deliberately conservative: it recognizes only four fixed token shapes --
# ``<|...|>``, ``<...>``, ``[...]`` (letter- or slash-leading, e.g.
# ``[INST]``, ``[/INST]``, ``[s]``), and the full-width DeepSeek-style
# ``＜｜...｜＞`` -- matched as literal substrings, case-sensitive, with no
# regex heuristics beyond those four shapes. Anything not token-shaped in
# the format fields is not audited (plain words like ``user`` or trailing
# newlines are ordinary text, not special tokens).


@dataclass(frozen=True)
class AuditFinding:
    """One special-token literal found in audited text.

    ``fixture_id`` identifies the fixture ("" for raw-string input);
    ``field`` locates the text: ``"<role>_<n>"`` per message for fixtures
    (``user_1``, ``assistant_1``, ``user_2``, ...), ``"text"`` for a single
    raw string, ``"text_<n>"`` for each item of a raw-string tuple.
    ``literal`` is the exact matched substring, ``format_name`` the
    candidate format whose inventory contains it, and ``offset`` the
    character offset of the match within the field text.
    """

    fixture_id: str
    field: str
    literal: str
    format_name: str
    offset: int

    def __post_init__(self) -> None:
        """Validate the finding text fields at construction."""
        if (
            type(self.fixture_id) is not str
            or type(self.field) is not str
            or type(self.literal) is not str
            or type(self.format_name) is not str
        ):
            raise InvalidInputError("AuditFinding text fields must be strings")
        if not self.field.strip() or not self.literal or not self.format_name.strip():
            raise InvalidInputError("AuditFinding field, literal and format_name must be nonblank")
        if type(self.offset) is not int or self.offset < 0:
            raise InvalidInputError("AuditFinding offset must be a nonnegative int")


# Fixed token shapes, most specific first so ``<|...|>`` is extracted as one
# token rather than also matching the looser ``<...>`` shape (the inventory
# dedupes by string anyway; the order only keeps first-seen order stable).
_TOKEN_SHAPES = (
    re.compile(r"＜｜[^＜＞\n]+｜＞"),  # full-width DeepSeek-style ＜｜...｜＞
    re.compile(r"<\|[^<>\n]+\|>"),  # <|im_start|> style
    re.compile(r"\[[A-Za-z/][^\[\]\n]*\]"),  # [INST], [/INST], [s]
    re.compile(r"<[^<>\n]+>"),  # <bos>, <s>, <start_of_turn>
)


def _extract_special_tokens(fmt: Format) -> tuple[str, ...]:
    """Token-shaped substrings of a format's framing fields, deduplicated.

    Scans bos, user_prefix, assistant_prefix, turn_end, then the optional
    per-role turn terminators and open suffix (None fields are skipped --
    the base turn_end/assistant_prefix they fall back to was already
    scanned, so only non-None overrides can add new text). First-seen
    order is the inventory order the audit reports in.
    """
    if type(fmt) is not Format:
        raise InvalidInputError("_extract_special_tokens needs a Format")
    seen: list[str] = []
    fields = (
        fmt.bos,
        fmt.user_prefix,
        fmt.assistant_prefix,
        fmt.turn_end,
        fmt.user_turn_end,
        fmt.assistant_turn_end,
        fmt.open_suffix,
    )
    for text in fields:
        if text is None:
            continue
        for shape in _TOKEN_SHAPES:
            for match in shape.finditer(text):
                token = match.group(0)
                if token not in seen:
                    seen.append(token)
    return tuple(seen)


def _audit_targets(
    fixture_or_texts: Fixture | Split | tuple[Fixture | str, ...] | str,
) -> tuple[tuple[str, str, str], ...]:
    """Normalize audit input to (fixture_id, field, text) triples."""
    targets: list[tuple[str, str, str]] = []

    def add_fixture(case: Fixture) -> None:
        """Add fixture."""
        for index, message in enumerate(case.messages):
            targets.append((case.id, f"{message.role}_{index // 2 + 1}", message.content))

    if type(fixture_or_texts) is Fixture:
        add_fixture(fixture_or_texts)
    elif type(fixture_or_texts) is Split:
        for case in (*fixture_or_texts.search, *fixture_or_texts.held_out):
            add_fixture(case)
    elif type(fixture_or_texts) is str:
        targets.append(("", "text", fixture_or_texts))
    elif type(fixture_or_texts) is tuple:
        for position, item in enumerate(fixture_or_texts):
            if type(item) is Fixture:
                add_fixture(item)
            elif type(item) is str:
                targets.append(("", f"text_{position + 1}", item))
            else:
                raise InvalidInputError("audit input tuple must hold Fixture or str items")
    else:
        raise InvalidInputError(
            "audit input must be a Fixture, Split, str, or tuple of Fixture/str"
        )
    return tuple(targets)


def audit_special_token_literals(
    fixture_or_texts: Fixture | Split | tuple[Fixture | str, ...] | str,
    formats: tuple[Format, ...],
) -> tuple[AuditFinding, ...]:
    """Scan fixture message text for exact, case-sensitive framing literals.

    Parameters
    ----------
    fixture_or_texts
        Fixture, split, raw string, or tuple mixing fixtures and strings.
        For a split, both partitions are scanned.
    formats
        Nonempty tuple of formats whose framing literals form the inventories.

    Returns
    -------
    tuple[AuditFinding, ...]
        Occurrences ordered by input, message, format, literal, then ascending
        character offset. Overlapping occurrences each receive a finding.

    Raises
    ------
    ValueError
        If either input violates the documented shapes.

    Notes
    -----
    Embedded framing literals can change how a prompt marks role boundaries.
    See advisory GHSA-g5f9-3xfg-p9mf.
    """
    if type(formats) is not tuple or not formats or any(type(fmt) is not Format for fmt in formats):
        raise InvalidInputError("audit needs a nonempty tuple of Format")
    inventories = tuple((fmt.name, _extract_special_tokens(fmt)) for fmt in formats)
    findings: list[AuditFinding] = []
    for fixture_id, field, text in _audit_targets(fixture_or_texts):
        for format_name, tokens in inventories:
            for token in tokens:
                start = 0
                while True:
                    offset = text.find(token, start)
                    if offset < 0:
                        break
                    findings.append(
                        AuditFinding(
                            fixture_id=fixture_id,
                            field=field,
                            literal=token,
                            format_name=format_name,
                            offset=offset,
                        )
                    )
                    start = offset + 1
    return tuple(findings)


_AUDIT_SCHEMA = "model-protocol-lab.audit/v1"


def audit_findings_json(findings: tuple[AuditFinding, ...], *, source: str) -> str:
    """Serialize the separate audit document for a built fixture file.

    Parameters
    ----------
    findings
        Ordered audit findings to preserve in the document.
    source
        Filename of the fixture document the findings describe.

    Returns
    -------
    str
        Versioned JSON with a trailing line feed for the ``.audit.json`` sidecar.

    Raises
    ------
    ValueError
        If ``findings`` is not a tuple of findings or ``source`` is not a string.
    """
    if type(findings) is not tuple or any(type(item) is not AuditFinding for item in findings):
        raise InvalidInputError("audit_findings_json needs a tuple of AuditFinding")
    if type(source) is not str:
        raise InvalidInputError("audit sidecar source must be a string")
    payload = {
        "schema": _AUDIT_SCHEMA,
        "source": source,
        "findings": [
            {
                "fixture_id": finding.fixture_id,
                "field": finding.field,
                "literal": finding.literal,
                "format_name": finding.format_name,
                "offset": finding.offset,
            }
            for finding in findings
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
