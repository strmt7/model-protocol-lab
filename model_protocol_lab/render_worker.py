"""Owned worker process for checkpoint-controlled chat-template renders.

A checkpoint's Jinja ``chat_template`` is attacker-influenced code: a
legal template can burn CPU in a loop or materialize gigabytes of
output. Rendering it in the CLI's own process (the pre-W4 design)
contained those failure modes with a SIGALRM watchdog and a transient
address-space cap — two guards that degrade *silently* exactly where
containment matters most: the watchdog cannot arm off the main thread
or on Windows, and without ``resource``/``/proc`` the cap cannot
install, so the render ran unbounded in the host process (RR-10).

This module is the replacement boundary. :class:`RenderSession` (the
parent side, used by :mod:`model_protocol_lab.doctor`) spawns one
worker per doctor-section invocation — ``python -m
model_protocol_lab.render_worker`` on the parent's own interpreter, so
the transformers/jinja2 versions are the parent's by construction and
are cross-checked at the init handshake. The worker constructs the
checkpoint tokenizer, then serves render/encode requests over a
length-prefixed JSON frame protocol on its stdio. Containment is
structural, not best-effort:

* the parent uses one deadline for sending a frame and receiving
  its reply. On expiry cleanup begins and the pair becomes
  ``"unavailable"``. The next pair can
  start a fresh worker after successful cleanup;
* the worker renders under the same transient address-space cap as
  before (now process-local, inside the worker, via
  :mod:`model_protocol_lab.platform_caps`), so a memory bomb raises
  there or kills at most the worker — never the parent;
* the rendered-length cap is enforced in the worker *before* the text
  crosses the wire, and both directions enforce a hard frame ceiling,
  so a hostile or broken worker cannot make the parent read
  unboundedly;
* three consecutive worker deaths trip a circuit breaker: the section
  fails closed with the fixed detail ``render_worker_failed``. There
  is no in-process fallback — a fallback would be the RR-10 failure
  surface under a new name (worker-or-refuse, audit decision D-1).

The worker never sends exception text: render/encode failures cross
the wire as fixed-vocabulary codes, the same sanitization doctrine as
``doctor._loader_failure_code``. Its stderr is /dev/null for the same
reason — diagnostics from checkpoint-influenced code must not reach
the operator's terminal.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import platform
import queue
import re
import signal
import struct
import subprocess  # nosec B404 -- spawning the owned worker is this module's purpose; see the Popen call site
import sys
import threading
import time
from collections.abc import Callable
from importlib import metadata
from typing import IO, Any, NamedTuple

from . import platform_caps
from .core import (
    BudgetRefusalError,
    InvalidInputError,
    ProtocolViolationError,
    StackUnavailableError,
)

#: Rendered-text cap, enforced in the worker before the text crosses
#: the wire. Mirrors ``doctor._RENDERED_MAX_CHARS`` (the parent keeps
#: its own post-render check as well); a test pins the two equal.
MAX_RENDERED_CHARS = 1_000_000

#: Hard ceiling on one protocol frame, either direction. The largest
#: legitimate frame is an encode reply for a cap-sized render (at most
#: MAX_RENDERED_CHARS token ids) or a JSON-escaped cap-sized text —
#: both far below this; the ceiling exists so a hostile or broken peer
#: cannot make either side allocate unboundedly on a length prefix.
_MAX_FRAME_BYTES = 33_554_432

#: Address-space headroom for one render inside the worker — the same
#: 256 MiB the in-process cap used (doctor.py, pre-W4).
_HEADROOM_BYTES = 256 * 1024 * 1024

#: Consecutive worker deaths that trip the circuit breaker.
_MAX_CONSECUTIVE_DEATHS = 3

#: Liveness bound for the init handshake (one tokenizer load). Not a
#: measurement value and never recorded; a wedged load is a broken
#: environment, not a slow one.
_INIT_DEADLINE_S = 60.0

#: Default per-request deadline: the pre-W4 render CPU budget.
_DEFAULT_BUDGET_S = 10.0

#: How the parent spawns the worker. A module-level constant (read at
#: session construction) so tests can substitute a scripted fake worker
#: through the real protocol.
WORKER_ARGV: tuple[str, ...] = (
    sys.executable,
    "-m",
    "model_protocol_lab.render_worker",
)


#: Special-token roles a checkpoint may declare, in the order
#: transformers registers them (``SPECIAL_TOKENS_ATTRIBUTES`` minus the
#: additional list). Registration order decides which fresh ids
#: previously-unregistered specials receive, so plumbing must follow
#: it exactly to reproduce the serving load's id surface (BH17-29).
SPECIAL_ROLE_ORDER: tuple[str, ...] = (
    "bos_token",
    "eos_token",
    "unk_token",
    "sep_token",
    "pad_token",
    "cls_token",
    "mask_token",
)

#: ``added_tokens_decoder`` declared-id grammar (serving int-parses
#: the key; anything else is a load failure there, BH18-1).
_ADDED_ID_RE = re.compile(r"[+-]?[0-9]+")


class AddedTokenSpec(NamedTuple):
    """One ``added_tokens_decoder`` entry, in registration order."""

    content: str
    single_word: bool = False
    lstrip: bool = False
    rstrip: bool = False
    normalized: bool = False
    special: bool = False


class DeclaredSpecials(NamedTuple):
    """Every declared token surface, resolved serving-exactly.

    ``roles`` covers :data:`SPECIAL_ROLE_ORDER` (``None`` when
    undeclared or declared null); ``extra`` is the resolved
    extra-specials list; ``model_specific`` the custom ``*_token``
    declarations in registration order; ``added_tokens`` the
    ``added_tokens_decoder`` entries sorted by declared id.
    Registration order is added tokens, roles, model-specific,
    extra (execute-verified, BH18-1).
    """

    roles: dict[str, str | None]
    extra: list[str]
    model_specific: list[str]
    added_tokens: list[AddedTokenSpec]


def _special_value(value: Any, *, mapping_form: bool) -> str | None:
    """One declared special value, or None when the key is absent/null.

    A present value must be a string (the empty string is a real
    declaration: serving defines the Jinja variable as ``""``, BH17-30).
    The ``{"content": ...}`` mapping form is accepted only where
    ``mapping_form`` holds (``special_tokens_map.json``); serving
    rejects it in ``tokenizer_config.json`` with a TypeError, so the
    lab fails closed there too (BH17-27, execute-verified).
    """
    if value is None:
        return None
    if type(value) is dict and mapping_form:
        value = value.get("content")
    if type(value) is not str:
        raise StackUnavailableError("special_tokens_unplumbable")
    return value


def _extra_values(value: Any) -> list[str]:
    """One extra/additional-specials list declaration.

    Entries must be non-empty strings: serving raises TypeError for
    mapping-form entries in either document (execute-verified,
    BH18-1), so the lab fails closed instead of registering a shape
    serving never produces.
    """
    if value is None:
        return []
    if type(value) is not list:
        raise StackUnavailableError("special_tokens_unplumbable")
    out: list[str] = []
    for entry in value:
        if type(entry) is not str or not entry:
            raise StackUnavailableError("special_tokens_unplumbable")
        out.append(entry)
    return out


def _added_token_specs(value: Any) -> list[AddedTokenSpec]:
    """``added_tokens_decoder`` entries sorted by declared id.

    Serving registers the contents sequentially from the vocab end
    in declared-id order (the declared id itself is not preserved
    when it disagrees with the vocab size) and raises on a
    non-integer key or a malformed entry; the lab fails closed with
    the fixed code on the same shapes (BH18-1).
    """
    if type(value) is not dict:
        raise StackUnavailableError("special_tokens_unplumbable")
    by_id: dict[int, AddedTokenSpec] = {}
    for key, entry in value.items():
        if type(key) is not str or not _ADDED_ID_RE.fullmatch(key):
            raise StackUnavailableError("special_tokens_unplumbable")
        if type(entry) is not dict:
            raise StackUnavailableError("special_tokens_unplumbable")
        content = entry.get("content")
        if type(content) is not str or not content:
            raise StackUnavailableError("special_tokens_unplumbable")
        attrs: dict[str, bool] = {}
        for name in ("single_word", "lstrip", "rstrip", "normalized", "special"):
            attr = entry.get(name, False)
            if type(attr) is not bool:
                raise StackUnavailableError("special_tokens_unplumbable")
            attrs[name] = attr
        if set(entry) - {"content", *attrs}:
            raise StackUnavailableError("special_tokens_unplumbable")
        by_id[int(key)] = AddedTokenSpec(content=content, **attrs)
    return [by_id[key] for key in sorted(by_id)]


def declared_specials_from_docs(
    config_doc: dict[str, Any] | None,
    map_doc: dict[str, Any] | None,
) -> DeclaredSpecials:
    """Resolve declared specials from the two declaration documents.

    ``tokenizer_config.json`` and ``special_tokens_map.json`` are both
    declaration surfaces a serving load reads; specials declared only
    in the map were invisible to every lab render path (BH17-21).
    The merge semantics are serving's, execute-verified against
    ``AutoTokenizer.from_pretrained`` on transformers 5.27.1
    (BH18-1):

    * a config carrying ``added_tokens_decoder`` makes serving skip
      ``special_tokens_map.json`` entirely;
    * otherwise the map wins per role, including a null role
      overriding a config declaration;
    * ``extra_special_tokens`` lists merge config-then-map;
      ``additional_special_tokens`` converts to extra only when no
      extra list survives, so a surviving extra list drops every
      additional list;
    * the dict form of ``extra_special_tokens`` and custom
      ``*_token`` config keys declare model-specific specials.

    Any present-but-invalid shape raises
    ``StackUnavailableError("special_tokens_unplumbable")`` so
    callers fail closed instead of rendering unplumbed.
    """
    roles: dict[str, str | None] = dict.fromkeys(SPECIAL_ROLE_ORDER)
    config: dict[str, Any] = {}
    if config_doc is not None:
        if type(config_doc) is not dict:
            raise StackUnavailableError("special_tokens_unplumbable")
        config = config_doc
    added_tokens: list[AddedTokenSpec] = []
    map_is_read = True
    if "added_tokens_decoder" in config:
        added_tokens = _added_token_specs(config["added_tokens_decoder"])
        map_is_read = False
    for name in SPECIAL_ROLE_ORDER:
        if name in config:
            roles[name] = _special_value(config[name], mapping_form=False)
    # Model-specific declarations: custom *_token config keys in
    # document order, overridden in place by the dict form of
    # extra_special_tokens (execute-verified, BH18-1).
    model_specific: dict[str, str] = {}
    for key, value in config.items():
        if (
            key.endswith("_token")
            and key not in SPECIAL_ROLE_ORDER
            and type(value) is str
            and value
        ):
            model_specific[key] = value
    config_extra = config.get("extra_special_tokens")
    extra: list[str] | None = None
    if type(config_extra) is dict:
        for key, entry in config_extra.items():
            if type(entry) is not str or not entry:
                raise StackUnavailableError("special_tokens_unplumbable")
            model_specific[key] = entry
    elif config_extra is not None:
        extra = _extra_values(config_extra)
    # additional converts to extra only when no extra list
    # survives (absent, null, empty, or dict form consumed).
    if not extra and not config_extra and "additional_special_tokens" in config:
        extra = _extra_values(config["additional_special_tokens"])
    if map_is_read and map_doc is not None:
        if type(map_doc) is not dict:
            raise StackUnavailableError("special_tokens_unplumbable")
        for name in SPECIAL_ROLE_ORDER:
            if name in map_doc:
                roles[name] = _special_value(map_doc[name], mapping_form=True)
        for key, value in map_doc.items():
            if (
                key.endswith("_token")
                and key not in SPECIAL_ROLE_ORDER
                and type(value) is str
                and value
            ):
                model_specific[key] = value
        map_extra = map_doc.get("extra_special_tokens")
        if type(map_extra) is dict:
            # The map dict overwrites any config extra list in the
            # serving merge; the entries declare model-specific
            # specials instead (execute-verified, BH18-1).
            extra = []
            for key, entry in map_extra.items():
                if type(entry) is not str or not entry:
                    raise StackUnavailableError("special_tokens_unplumbable")
                model_specific[key] = entry
        elif map_extra is not None:
            merged = list(extra or [])
            for entry in _extra_values(map_extra):
                if entry not in merged:
                    merged.append(entry)
            extra = merged
        if extra is None and "additional_special_tokens" in map_doc:
            extra = _extra_values(map_doc["additional_special_tokens"])
    return DeclaredSpecials(
        roles=roles,
        extra=list(dict.fromkeys(extra or [])),
        model_specific=list(model_specific.values()),
        added_tokens=added_tokens,
    )


def plumb_declared_specials(tokenizer: Any, declared: DeclaredSpecials) -> None:
    """Make a bare-loaded tokenizer carry the declared specials.

    Registers in serving order — ``added_tokens_decoder`` entries,
    roles, model-specific specials, extra specials — so fresh ids
    match the serving load exactly (BH17-29, BH18-1). Empty-string
    role declarations are set as attributes only (they define the
    Jinja variable; there is nothing to register). The
    post-condition is verified, never assumed: every declared role
    must read back equal, every model-specific and extra special
    must be registered, and every added token must be in the vocab,
    else ``StackUnavailableError("special_tokens_unplumbable")`` —
    the pre-fix suppress-and-proceed is what let divergent renders
    certify as clean (BH17-21/25).
    """
    try:
        if declared.added_tokens:
            from transformers import AddedToken

            tokenizer.add_tokens(
                [
                    AddedToken(
                        spec.content,
                        single_word=spec.single_word,
                        lstrip=spec.lstrip,
                        rstrip=spec.rstrip,
                        normalized=spec.normalized,
                        special=spec.special,
                    )
                    for spec in declared.added_tokens
                ],
                special_tokens=False,
            )
        registration: dict[str, Any] = {}
        for name in SPECIAL_ROLE_ORDER:
            value = declared.roles.get(name)
            if type(value) is str and value:
                registration[name] = value
        # One call: a second extra_special_tokens call replaces the
        # first list instead of unioning (execute-verified, BH18-1).
        # Model-specific entries precede extra entries, matching
        # serving registration order.
        combined_extra = [*declared.model_specific, *declared.extra]
        if combined_extra:
            registration["extra_special_tokens"] = combined_extra
        if registration:
            tokenizer.add_special_tokens(registration)
        for name in SPECIAL_ROLE_ORDER:
            value = declared.roles.get(name)
            if type(value) is str:
                setattr(tokenizer, name, value)
    except Exception:  # noqa: BLE001 -- any plumb failure is the fixed code
        raise StackUnavailableError("special_tokens_unplumbable") from None
    for name in SPECIAL_ROLE_ORDER:
        value = declared.roles.get(name)
        if type(value) is str and getattr(tokenizer, name, None) != value:
            raise StackUnavailableError("special_tokens_unplumbable")
    wanted = [*declared.model_specific, *declared.extra]
    if wanted:
        registered = getattr(tokenizer, "all_special_tokens", None)
        if not isinstance(registered, (list, tuple)) or not set(wanted) <= set(registered):
            raise StackUnavailableError("special_tokens_unplumbable")
    if declared.added_tokens:
        vocab = tokenizer.get_vocab()
        if type(vocab) is not dict or any(
            spec.content not in vocab for spec in declared.added_tokens
        ):
            raise StackUnavailableError("special_tokens_unplumbable")


class RenderWorkerError(Exception):
    """Base class for render-worker failures."""


class RenderFailed(RenderWorkerError):
    """The worker answered with an error/oversize status.

    Pair-level: the worker is alive and healthy; this one render (or
    encode) failed or exceeded the rendered cap. Degrades one pair to
    ``"unavailable"``, exactly like a render exception did pre-W4.
    """


class WorkerDied(RenderWorkerError):
    """The worker died or broke the protocol mid-request.

    Transport-level: timeout kill, EOF, a malformed or oversize frame.
    The current pair degrades; a fresh worker is spawned for the next
    request. Consecutive deaths trip the circuit breaker (see
    :class:`WorkerUnavailable`).
    """


class WorkerUnavailable(RenderWorkerError):
    """The section cannot be served at all; ``code`` is the detail.

    Raised when the worker cannot be spawned, when the init handshake
    reports a fixed failure (``transformers_not_installed`` /
    ``tokenizer_load_failed`` — the pre-W4 section details, carried
    verbatim), or when the circuit breaker trips
    (``render_worker_failed``, the one detail code W4 adds).
    """

    def __init__(self, code: str) -> None:
        """Init."""
        super().__init__(code)
        self.code = code


def _encode_frame(payload: dict[str, Any]) -> bytes:
    """Encode frame."""
    body = json.dumps(payload).encode("utf-8")
    return struct.pack(">I", len(body)) + body


def _send_frame(stream: IO[bytes], payload: dict[str, Any]) -> None:
    """Send a length-prefixed JSON frame."""
    _write_frame(stream, _encode_frame(payload))


def _write_frame(stream: IO[bytes], frame: bytes) -> None:
    # An unbuffered pipe may accept only part of the frame on each write.
    remaining = memoryview(frame)
    while remaining:
        sent = stream.write(remaining)
        if sent is None or sent <= 0:
            raise OSError("render worker pipe accepted no data")
        remaining = remaining[sent:]
    stream.flush()


def _read_exact(stream: IO[bytes], count: int) -> bytes | None:
    """Read exact."""
    chunks: list[bytes] = []
    remaining = count
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _read_frame(stream: IO[bytes]) -> dict[str, Any] | None:
    """Read one frame; ``None`` on EOF or an over-ceiling announcement.

    A malformed JSON body raises — the worker treats that as a dead
    channel and exits; the parent's reader thread classifies it as a
    closed worker.
    """
    header = _read_exact(stream, 4)
    if header is None:
        return None
    (size,) = struct.unpack(">I", header)
    if size > _MAX_FRAME_BYTES:
        return None
    body = _read_exact(stream, size)
    if body is None:
        return None
    parsed = json.loads(body)
    return parsed if type(parsed) is dict else None


class _FrameReader(threading.Thread):
    """Pump worker frames into a queue; any transport failure closes it.

    Runs as a daemon thread so the parent can wait on a frame with a
    deadline (the containment primitive the SIGALRM watchdog used to
    approximate, now portable to every thread and platform). A frame
    announcing more than the ceiling is a protocol violation: the pump
    stops without reading the body, so the parent never allocates on
    a hostile length prefix.
    """

    def __init__(self, stream: IO[bytes], inbox: queue.Queue[tuple[str, Any]]) -> None:
        """Init."""
        super().__init__(daemon=True, name="mpl-render-worker-reader")
        self._stream = stream
        self._inbox = inbox

    def run(self) -> None:
        """Run."""
        try:
            with self._stream as stream:
                while (frame := _read_frame(stream)) is not None:
                    self._inbox.put_nowait(("frame", frame))
        except Exception:  # noqa: BLE001 -- a broken pipe/frame is a closed worker
            return
        finally:
            with contextlib.suppress(queue.Full):
                self._inbox.put_nowait(("closed", None))


class _FrameWriter(threading.Thread):
    """Own stdin so the session can wait for a send with a deadline."""

    def __init__(self, stream: IO[bytes]) -> None:
        super().__init__(daemon=True, name="mpl-render-worker-writer")
        self._stream = stream
        self._pending: queue.Queue[tuple[bytes, queue.Queue[bool]] | None] = queue.Queue(maxsize=1)
        self._stopping = threading.Event()

    def submit(self, frame: bytes) -> queue.Queue[bool]:
        """Enqueue the session's single outstanding frame."""
        completed: queue.Queue[bool] = queue.Queue(maxsize=1)
        self._pending.put_nowait((frame, completed))
        return completed

    def stop(self) -> None:
        """Wake an idle writer or let an active writer exit after its send."""
        self._stopping.set()
        with contextlib.suppress(queue.Full):
            self._pending.put_nowait(None)

    def run(self) -> None:
        """Pump complete writes until the session closes or the pipe fails."""
        with self._stream as stream:
            if (
                sys.platform != "win32"
                and hasattr(signal, "pthread_sigmask")
                and hasattr(signal, "SIGPIPE")
            ):
                # This thread owns only internal pipe writes. Keep any SIGPIPE
                # from those writes blocked until the thread exits.
                signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGPIPE})
            while (job := self._pending.get()) is not None and not self._stopping.is_set():
                frame, completed = job
                try:
                    _write_frame(stream, frame)
                except (OSError, ValueError):
                    completed.put_nowait(False)
                    return
                completed.put_nowait(True)


def _exchange_frame(
    writer: _FrameWriter, inbox: queue.Queue[tuple[str, Any]], frame: bytes, timeout: float
) -> tuple[str, Any]:
    deadline = time.monotonic() + timeout
    written = writer.submit(frame)
    if not written.get(timeout=max(0, deadline - time.monotonic())):
        raise OSError("the render worker input pipe closed")
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise queue.Empty
    reply = inbox.get(timeout=remaining)
    if time.monotonic() > deadline:
        raise queue.Empty
    return reply


class RenderSession:
    """Parent-side client for one per-invocation render worker.

    One session serves one doctor-section call and is used from one
    thread. Requests are single-flight. The deadline covers the send
    and reply. The session owns the worker lifecycle:
    spawn + init handshake (:meth:`start`), respawn after a death,
    the consecutive-death circuit breaker, and reap-on-close.
    """

    def __init__(
        self,
        tokenizer_file: str,
        template: str,
        bos_token: str | None,
        *,
        eos_token: str | None = None,
        pad_token: str | None = None,
        unk_token: str | None = None,
        sep_token: str | None = None,
        cls_token: str | None = None,
        mask_token: str | None = None,
        extra_special_tokens: tuple[str, ...] = (),
        model_specific_special_tokens: tuple[str, ...] = (),
        added_tokens: tuple[AddedTokenSpec, ...] = (),
        budget_s: float = _DEFAULT_BUDGET_S,
        argv: tuple[str, ...] | None = None,
    ) -> None:
        """Init."""
        if not math.isfinite(budget_s) or budget_s <= 0:
            # The pre-W4 watchdog treated a non-positive/non-finite
            # budget as "disabled" — a documented escape hatch the
            # worker design deliberately removes (the deadline is
            # structural now). Refuse the value instead of letting it
            # reach a queue wait, where inf would block forever and
            # nan would behave arbitrarily.
            raise InvalidInputError("render budget must be positive and finite")
        self._tokenizer_file = tokenizer_file
        self._template = template
        self._bos_token = bos_token
        self._eos_token = eos_token
        self._pad_token = pad_token
        self._unk_token = unk_token
        self._sep_token = sep_token
        self._cls_token = cls_token
        self._mask_token = mask_token
        self._extra_special_tokens = extra_special_tokens
        self._model_specific_special_tokens = model_specific_special_tokens
        self._added_tokens = added_tokens
        self._budget_s = budget_s
        self._argv = argv if argv is not None else WORKER_ARGV
        self._proc: subprocess.Popen[bytes] | None = None
        self._reader: _FrameReader | None = None
        self._writer: _FrameWriter | None = None
        self._inbox: queue.Queue[tuple[str, Any]] | None = None
        self._deaths = 0
        self._failed_code: str | None = None
        self._closed = False

    def __enter__(self) -> RenderSession:
        """Enter."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Exit."""
        self.close()

    def start(self) -> None:
        """Spawn the worker and run the init handshake.

        Raises :class:`WorkerUnavailable` with the section detail the
        caller should report: the pre-W4 codes for a missing
        transformers or an unloadable tokenizer, or
        ``render_worker_failed`` when the worker itself cannot run.
        """
        self._ensure_worker()

    def render(self, conversation: list[dict[str, str]]) -> str:
        """Render one conversation using the owned worker.

        Parameters
        ----------
        conversation
            List of role/content message dictionaries.

        Returns
        -------
        str
            Text rendered by the worker's admitted template.

        Raises
        ------
        RenderFailed
            The worker returns an unsuccessful render response.
        RenderWorkerError
            The owned worker is unavailable or its protocol fails.
        """
        reply = self._request({"op": "render", "conversation": conversation})
        if reply.get("status") == "ok":
            text = reply.get("text")
            if type(text) is str:
                return text
        if reply.get("status") == "oversize":
            # Keep the oversize outcome distinguishable from a render
            # error: the template rendered, its output exceeded the
            # cap (wave-17 lead; the two outcomes were collapsed).
            raise RenderFailed("render_oversize")
        raise RenderFailed(str(reply.get("code", "render_failed")))

    def encode(self, text: str) -> tuple[int, ...]:
        """Encode text with the owned worker's checkpoint tokenizer.

        Parameters
        ----------
        text
            Exact text to encode.

        Returns
        -------
        tuple[int, ...]
            Validated integer token sequence returned by the worker.

        Raises
        ------
        RenderFailed
            The worker returns an unsuccessful encode response or malformed IDs.
        RenderWorkerError
            The owned worker is unavailable or its protocol fails.
        """
        reply = self._request({"op": "encode", "text": text})
        if reply.get("status") == "ok":
            ids = reply.get("ids")
            if type(ids) is list and all(type(i) is int for i in ids):
                return tuple(ids)
        raise RenderFailed(str(reply.get("code", "encode_failed")))

    def close(self) -> None:
        """Kill and reap the worker if one is alive; idempotent."""
        self._closed = True
        self._kill()

    def _ensure_worker(self) -> None:
        """Ensure worker."""
        if self._closed:
            raise RenderWorkerError("render session is closed")
        if self._failed_code is not None:
            raise WorkerUnavailable(self._failed_code)
        if self._proc is None:
            try:
                self._spawn_and_init()
            except WorkerUnavailable as exc:
                # Latch: a worker that cannot initialize will not start
                # succeeding inside the same section call.
                self._failed_code = exc.code
                raise

    def _spawn_and_init(self) -> None:
        """Spawn and init."""
        try:
            # Fixed argv (this interpreter, this package's worker
            # module), never a shell, never checkpoint-derived input.
            proc: subprocess.Popen[bytes] = subprocess.Popen(  # noqa: S603  # nosec B603
                list(self._argv),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                # The input pipe must close without flushing a failed send.
                bufsize=0,
                start_new_session=os.name == "posix",
            )
        except OSError:
            raise WorkerUnavailable("render_worker_failed") from None
        self._proc = proc
        if proc.stdout is None or proc.stdin is None:
            self._kill()
            raise WorkerUnavailable("render_worker_failed")
        try:
            # One reply plus EOF fits. Additional queued replies indicate
            # a protocol violation and cannot grow memory indefinitely.
            inbox: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=2)
            self._reader = _FrameReader(proc.stdout, inbox)
            writer = self._writer = _FrameWriter(proc.stdin)
            self._inbox = inbox
            self._reader.start()
            writer.start()
            frame = _encode_frame(
                {
                    "op": "init",
                    "tokenizer_file": self._tokenizer_file,
                    "template": self._template,
                    "bos_token": self._bos_token,
                    "eos_token": self._eos_token,
                    "pad_token": self._pad_token,
                    "unk_token": self._unk_token,
                    "sep_token": self._sep_token,
                    "cls_token": self._cls_token,
                    "mask_token": self._mask_token,
                    "extra_special_tokens": list(self._extra_special_tokens),
                    "model_specific_special_tokens": list(self._model_specific_special_tokens),
                    "added_tokens": [spec._asdict() for spec in self._added_tokens],
                }
            )
            if len(frame) > _MAX_FRAME_BYTES:
                raise BudgetRefusalError("the render worker init frame is too large")
            kind, value = _exchange_frame(writer, inbox, frame, _INIT_DEADLINE_S)
        except (OSError, RuntimeError, ValueError, queue.Empty, queue.Full):
            self._kill()
            raise WorkerUnavailable("render_worker_failed") from None
        if kind != "frame" or type(value) is not dict:
            self._kill()
            raise WorkerUnavailable("render_worker_failed")
        status = value.get("status")
        if status == "init_error":
            code = value.get("code")
            self._kill()
            raise WorkerUnavailable(
                code
                if code in ("transformers_not_installed", "tokenizer_load_failed")
                else "tokenizer_load_failed"
            )
        if status != "ok":
            self._kill()
            raise WorkerUnavailable("render_worker_failed")
        # The worker must be running this parent's own environment:
        # same interpreter by construction, verified here for every
        # version the parent can read — a worker reporting a different
        # transformers/jinja2 version would make every render a
        # cross-version measurement. A version the parent cannot read
        # (broken metadata) is not checked: the doctor sections stamp
        # such versions "unavailable" and proceed, by design.
        versions = value.get("versions")
        expected: dict[str, str] = {}
        for package in ("transformers", "jinja2"):
            try:
                expected[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                continue
        if type(versions) is not dict or any(
            versions.get(name) != want for name, want in expected.items()
        ):
            self._kill()
            raise WorkerUnavailable("render_worker_failed")

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Request."""
        self._ensure_worker()
        proc = self._proc
        inbox = self._inbox
        writer = self._writer
        if proc is None or inbox is None or writer is None:
            raise RenderWorkerError("render worker is not running")
        try:
            exited = proc.poll() is not None
        except OSError:
            raise self._death() from None
        if exited:
            # Skip a worker that exited between requests. The writer
            # blocks SIGPIPE if the worker exits during a send.
            raise self._death() from None
        try:
            inbox.get_nowait()
        except queue.Empty:
            pass
        else:
            # The reader already reported the channel closed, or the
            # worker sent an unsolicited frame — single-flight means
            # the inbox is empty at the start of every request, and a
            # worker that broke that is dead for protocol purposes.
            raise self._death()
        frame = _encode_frame(payload)
        if len(frame) > _MAX_FRAME_BYTES:
            raise RenderFailed("request_frame_too_large")
        try:
            kind, value = _exchange_frame(writer, inbox, frame, self._budget_s)
        except (OSError, ValueError, queue.Empty, queue.Full):
            raise self._death() from None
        if kind != "frame" or type(value) is not dict:
            raise self._death()
        # Any well-formed reply — including an error status — proves
        # the worker is alive; only transport failures count as deaths.
        self._deaths = 0
        return value

    def _death(self) -> RenderWorkerError:
        """Death."""
        self._kill()
        self._deaths += 1
        if self._failed_code is not None or self._deaths >= _MAX_CONSECUTIVE_DEATHS:
            self._failed_code = "render_worker_failed"
            return WorkerUnavailable("render_worker_failed")
        return WorkerDied("render worker died or broke the protocol")

    def _kill(self) -> None:
        """Reap the owned process and release its pipes, or retain it for retry."""
        proc, reader, writer = self._proc, self._reader, self._writer
        self._inbox = None
        if proc is None:
            return
        if writer is not None:
            writer.stop()
        try:
            with contextlib.suppress(OSError):
                proc.kill()
            proc.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            self._failed_code = "render_worker_failed"
        else:
            self._proc = None
            self._reader = None
            self._writer = None
        finally:
            # Started threads close their own pipes. A native pipe operation
            # may outlive the child while another handle holds the pipe open.
            join_deadline = time.monotonic() + 1
            for worker, stream in ((writer, proc.stdin), (reader, proc.stdout)):
                if worker is not None and worker.ident is not None:
                    worker.join(timeout=max(0, join_deadline - time.monotonic()))
                elif stream is not None:
                    with contextlib.suppress(OSError):
                        stream.close()


def _render_once(tokenizer: Any, conversation: list[dict[str, str]]) -> str:
    """Render one conversation under the worker-local address-space cap.

    The cap formula is the pre-W4 one (current VmSize + 256 MiB,
    :func:`platform_caps.address_space_cap`); what changed is whose
    process it constrains. Where the cap cannot install (no
    ``resource``/``/proc``), the render runs unbounded *inside the
    worker only* — the parent's deadline and the frame discipline
    still bound the consequence, and a memory bomb can kill at most
    this worker.
    """
    with platform_caps.address_space_cap(_HEADROOM_BYTES):
        rendered = tokenizer.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=True,
        )
        if type(rendered) is not str:
            raise ProtocolViolationError("chat_template_did_not_render_text")
        return rendered


def _init_worker(frame: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Init worker."""
    try:
        from transformers import PreTrainedTokenizerFast
    except ImportError:
        return None, {"status": "init_error", "code": "transformers_not_installed"}
    try:
        # Untyped transformers boundary: bind through a typed Callable
        # so strict mode stays clean with or without transformers
        # installed (the same pattern doctor.py used pre-W4).
        factory: Callable[..., Any] = PreTrainedTokenizerFast
        tokenizer: Any = factory(
            tokenizer_file=str(frame["tokenizer_file"]),
            clean_up_tokenization_spaces=False,
        )
        tokenizer.chat_template = str(frame["template"])
        # A bare tokenizer.json load leaves every special-token role
        # unset, and transformers then omits the corresponding Jinja
        # variable entirely: a template referencing eos_token raises
        # UndefinedError on every render (TinyLlama, BH16-1) -- and
        # unplumbed specials diverge silently in conditional/default
        # forms (BH17-21). Plumb every declared special the parent
        # resolved, with the post-condition verified: a tokenizer
        # that cannot carry its declarations fails the init instead
        # of rendering a checkpoint serving never produces.
        roles: dict[str, str | None] = {}
        for name in SPECIAL_ROLE_ORDER:
            value = frame.get(name)
            if value is not None and type(value) is not str:
                return None, {"status": "init_error", "code": "tokenizer_load_failed"}
            roles[name] = value
        extra_raw = frame.get("extra_special_tokens")
        if extra_raw is None:
            extra_raw = []
        if type(extra_raw) is not list or any(type(item) is not str for item in extra_raw):
            return None, {"status": "init_error", "code": "tokenizer_load_failed"}
        model_raw = frame.get("model_specific_special_tokens")
        if model_raw is None:
            model_raw = []
        if type(model_raw) is not list or any(type(item) is not str for item in model_raw):
            return None, {"status": "init_error", "code": "tokenizer_load_failed"}
        added_raw = frame.get("added_tokens")
        if added_raw is None:
            added_raw = []
        if type(added_raw) is not list:
            return None, {"status": "init_error", "code": "tokenizer_load_failed"}
        added_specs: list[AddedTokenSpec] = []
        for entry in added_raw:
            if type(entry) is not dict or type(entry.get("content")) is not str:
                return None, {"status": "init_error", "code": "tokenizer_load_failed"}
            added_specs.append(
                AddedTokenSpec(
                    content=entry["content"],
                    single_word=entry.get("single_word") is True,
                    lstrip=entry.get("lstrip") is True,
                    rstrip=entry.get("rstrip") is True,
                    normalized=entry.get("normalized") is True,
                    special=entry.get("special") is True,
                )
            )
        plumb_declared_specials(
            tokenizer,
            DeclaredSpecials(
                roles=roles,
                extra=list(extra_raw),
                model_specific=list(model_raw),
                added_tokens=added_specs,
            ),
        )
        versions: dict[str, str] = {"python": platform.python_version()}
        for package in ("transformers", "jinja2"):
            try:
                versions[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                versions[package] = "unavailable"
        return tokenizer, {
            "status": "ok",
            "versions": versions,
            "tokenizer_vocab_size": len(tokenizer),
        }
    except Exception:  # noqa: BLE001 -- any load failure maps to the fixed code
        return None, {"status": "init_error", "code": "tokenizer_load_failed"}


def _render_reply(tokenizer: Any, frame: dict[str, Any]) -> dict[str, Any]:
    """Render reply."""
    conversation = frame.get("conversation")
    if type(conversation) is not list:
        return {"status": "error", "code": "render_failed"}
    try:
        text = _render_once(tokenizer, conversation)
    except Exception:  # noqa: BLE001 -- fixed vocabulary only, never exception text
        return {"status": "error", "code": "render_failed"}
    if len(text) > MAX_RENDERED_CHARS:
        # The cap is enforced here so the payload never crosses the wire.
        return {"status": "oversize"}
    return {"status": "ok", "text": text}


def _encode_reply(tokenizer: Any, frame: dict[str, Any]) -> dict[str, Any]:
    """Encode reply."""
    text = frame.get("text")
    if type(text) is not str:
        return {"status": "error", "code": "encode_failed"}
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
    except Exception:  # noqa: BLE001 -- fixed vocabulary only
        return {"status": "error", "code": "encode_failed"}
    return {"status": "ok", "ids": [int(i) for i in ids]}


def main() -> int:
    """Serve the owned rendering worker's framed standard-I/O requests.

    Returns
    -------
    int
        Zero when the request loop ends, including parent pipe closure or a
        malformed input frame. The parent owns worker-exit classification; no
        in-process fallback is implied.
    """
    tokenizer: Any = None
    ready = False
    while True:
        try:
            frame = _read_frame(sys.stdin.buffer)
        except Exception:  # noqa: BLE001 -- a malformed frame is a dead channel
            return 0
        if frame is None:
            return 0
        op = frame.get("op")
        try:
            if op == "init":
                tokenizer, reply = _init_worker(frame)
                ready = tokenizer is not None
                _send_frame(sys.stdout.buffer, reply)
            elif not ready:
                _send_frame(sys.stdout.buffer, {"status": "error", "code": "not_initialized"})
            elif op == "render":
                _send_frame(sys.stdout.buffer, _render_reply(tokenizer, frame))
            elif op == "encode":
                _send_frame(sys.stdout.buffer, _encode_reply(tokenizer, frame))
            else:
                _send_frame(sys.stdout.buffer, {"status": "error", "code": "unknown_op"})
        except (OSError, ValueError):
            # The parent is gone or the pipe broke; nothing else to do.
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
