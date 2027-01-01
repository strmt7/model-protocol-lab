"""Execution backends: measured stop/cache behaviour of real serving stacks.

The lab's stop-semantics results come from *emulating* vendor stop
rules over recorded generations (:mod:`model_protocol_lab.diffbackends`).
This module is the measured counterpart: it drives a real serving
stack over HTTP with raw token ids under a pinned deterministic
sampler configuration ("Tier-A"), records what the stack actually
did — firing step, stop winner, disposition, cache reuse — and
compares the record against the lab's own predictor, so a fidelity
report can say, per stack × weights digest × configuration, whether
the emulation the lab ships agrees with the stack it describes.

Monday-morning utility: a team serving a checkpoint behind
llama.cpp can run one command and learn whether the stop behaviour
their serving stack exhibits is the stop behaviour the lab's
emulations assume — before a silent divergence (a stop string kept
when the emulation strips it, an EOS that loses to a later stop)
reaches their users.

Design commitments (docs/SERVING_BACKENDS_DESIGN.md):

* The :class:`ExecutionBackend` protocol lives *beside*
  ``core.Backend``, never inside it: ``core.Backend`` answers "what
  would this checkpoint generate", an execution backend answers
  "what did this serving stack do with these exact ids". The two
  protocols never merge.
* Capability is data, recorded in three places: the identity's
  posture block, the capabilities record, and per-cell
  ``capability_absent`` records. A request that exercises an
  unsupported capability produces an absent *cell*, never a degraded
  execution and never an omitted row.
* No silent fallback: a probe gate that fails stops the stage with a
  fixed-vocabulary detail; nothing retries under a weaker posture.
* Records carry full prompt ids and SHA-256 digests of text, never
  raw prompt or completion text, and stop winners as list indices /
  token ids, never raw stop text (§6.3 of the design record).
* This module is stdlib-only: HTTP via :mod:`urllib.request` pinned
  to loopback, no proxies, no redirects.

The llama.cpp arm is pinned to one build window (tag ``b12182``,
commit ``fd27b2034905f8dadd8bd6d2cc44595f4929d391``); identity binds
the commit prefix reported in ``build_info`` (the build counter is
recorded verbatim but is an acquisition artefact — a shallow clone
reports ``b1`` for the same commit), the resolved model path, and
the checkpoint's SHA-256. The vLLM arm ships as
:class:`VllmOfflineBackend` (pinned window: vLLM 0.33.0, CPU,
from-source build), driving the engine in-process; the two arms
share the frozen record schema, each populating only the fields
its stack can report.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import http.client
import json
import math
import os
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

from . import diffbackends
from .core import (
    AdmissionError,
    BudgetRefusalError,
    InternalInvariantError,
    InvalidInputError,
    ProtocolViolationError,
    StackUnavailableError,
    request_seed_for,
)
from .determinism import compare_token_ids
from .diffbackends import DIVERGENCE_SEVERITY, _checked_stop_texts, _observation_ids
from .diffreports_core import parse_results_bytes
from .instrumentkernel import canonical_json as canonical_json
from .instrumentkernel import digest_bytes as sha256_hex
from .report_schema import MAX_DIVERGENCE_OBSERVATIONS, MAX_RESULTS_BYTES

__all__ = [
    "EXECUTION_BUDGET_DETAIL",
    "FINISH_CLASSES",
    "HARDWARE_CLASSES",
    "LLAMA_CACHE_QUANTUM",
    "LLAMACPP_COMMIT",
    "LLAMACPP_STACK",
    "LLAMACPP_TAG",
    "MAX_EXECUTIONS_PER_RUN",
    "MAX_RECORD_BYTES",
    "PROTOCOL_VERSION",
    "SENTINEL_TEXT",
    "VLLM_STACK",
    "ExecutionBackend",
    "ExecutionCancelled",
    "LlamacppHttpBackend",
    "RecordSink",
    "VllmOfflineBackend",
    "StackCapabilities",
    "StackIdentity",
    "StackObservation",
    "StackRequest",
    "aggregate_fidelity",
    "fidelity_section_data",
    "build_execution_record",
    "canonical_json",
    "config_fingerprint_for",
    "load_records_artifact",
    "predict_stop_outcome",
    "read_gguf_declared_tokens",
    "run_cache_sequence",
    "run_exec_backends",
    "run_stage",
    "serving_backends_analysis",
    "sha256_hex",
    "tier_a_sampler_params",
    "tier_a_sampling_params_vllm",
]

#: The execution-protocol version string, bound into every identity
#: fingerprint: a verdict is only ever read against the protocol
#: that produced it.
PROTOCOL_VERSION = "exec-backends-protocol-1"

#: Stack identifier for the llama.cpp arm.
LLAMACPP_STACK = "llamacpp"

#: Stack identifier for the vLLM arm (admitted window: vLLM 0.33.0,
#: CPU, from-source build — see docs/SERVING_BACKENDS_DESIGN.md).
VLLM_STACK = "vllm"

#: The pinned llama.cpp build window (§8.6 of the design record):
#: tag ``b12182``; the commit is the identity — ``build_info``
#: reports a short prefix of it.
LLAMACPP_TAG = "b12182"
LLAMACPP_COMMIT = "fd27b2034905f8dadd8bd6d2cc44595f4929d391"

#: The probe sentinel: five tokens under the GPT-2 tokenizer; the
#: probe derives the ids from the *injected* tokenizer, never from a
#: hard-coded list (the ids are checkpoint evidence, not constants).
SENTINEL_TEXT = "The capital of France is"

#: One token: the granularity at which llama.cpp's slot layer
#: reports reuse (``timings.cache_n``). A cold or divergent arm
#: reporting more reuse than one quantum is contaminated (C-3).
LLAMA_CACHE_QUANTUM = 1

#: Fixed budgets (§8.5 of the design record): executions per run and
#: the records-artifact byte budget. Over-budget work degrades by
#: labelled omission, never by exception or silent truncation.
MAX_EXECUTIONS_PER_RUN = 512
MAX_RECORD_BYTES = 16_777_216
EXECUTION_BUDGET_DETAIL = "serving_backends_record_budget_exceeded"

#: Reader-side bound for load_records_artifact (RTI-04): the sink
#: budgets the record bytes it writes, but the header/footer envelope
#: lines and the finalized single-document re-wrap are not inside
#: that budget, so the reader allows the record budget plus a fixed
#: envelope allowance. Anything larger was not written by the sink
#: and is refused before parsing, never read into memory whole.
_MAX_RECORD_ARTIFACT_BYTES = MAX_RECORD_BYTES + 65_536

#: The fixed hardware-class vocabulary (§6.2). A class outside this
#: set is refused at construction, never recorded raw.
HARDWARE_CLASSES = ("cpu", "cuda", "metal", "rocm", "vulkan")

#: The A9(i) finish-class allowlist for vLLM-shaped stacks plus the
#: llama stop-type classes, unified: a finish outside this set is
#: ``stack_response_unclassified``, never exported raw.
FINISH_CLASSES = (
    "stop",
    "length",
    "abort",
    "error",
    "repetition",
    "eos",
    "word",
    "none",
    "unclassified",
)

#: Llama.cpp ``stop_type`` values the classifier accepts; anything
#: else is ``stack_response_unclassified``.
_LLAMA_STOP_TYPES = ("eos", "word", "limit", "none")

#: Cache positions (§5.4) plus the standalone stop/fidelity position.
CACHE_POSITIONS = (
    "cold",
    "warm_repeat",
    "shared_prefix",
    "divergent_control",
    "standalone",
)

#: Fixed detail used when an execution is refused because the stack
#: does not offer the exercised capability (capability-as-data).
CAPABILITY_ABSENT = "capability_absent"

_MAX_RESPONSE_BYTES = 16_777_216
_GGUF_MAX_METADATA_KEYS = 100_000
_GGUF_MAX_STRING_BYTES = 1_048_576


class ExecutionCancelled(Exception):
    """Raised inside a driver when the caller's cancel event is set.

    Cancellation produces no observation: cells that never executed
    are absent from the section (their absence is carried by the
    run's planned/executed counts, and by the incremental artifact's
    ``cell_not_executed`` rows when a run dies mid-plan).
    """


class _StackUnreachable(Exception):
    """Internal: the stack could not be reached at all."""


def _text_digest(text: str) -> str:
    return sha256_hex(text.encode("utf-8"))


def _ids_digest(ids: Iterable[int]) -> str:
    return sha256_hex(canonical_json(list(ids)).encode("utf-8"))


def tier_a_sampler_params(seed: int) -> dict[str, Any]:
    """The Tier-A deterministic sampler tuple (§5.3), at ``seed``.

    Temperature 0 with the sampler chain pinned to
    ``top_k → top_p → min_p → temperature``. ``repeat_penalty`` is
    pinned at exactly 1.0 — the value the spike's three executed
    reads at b12182 established as the server-neutral point (the
    earlier "server default 1.1" rationale was wrong and is deleted
    everywhere, per amendment R-1). The returned dict is the exact
    field set the G2 echo gate compares against the stack's
    ``generation_settings`` echo.

    Parameters
    ----------
    seed
        Nonnegative integer request seed.

    Returns
    -------
    dict[str, Any]
        The deterministic llama.cpp sampler fields checked against the request echo.

    Raises
    ------
    ValueError
        The seed is negative or is not an integer.
    """
    if type(seed) is not int or isinstance(seed, bool) or seed < 0:
        raise InvalidInputError("stack_request_invalid")
    return {
        "samplers": ["top_k", "top_p", "min_p", "temperature"],
        "temperature": 0.0,
        "top_k": 0,
        "top_p": 1.0,
        "min_p": 0.0,
        "repeat_penalty": 1.0,
        "dynatemp_range": 0.0,
        "n_probs": 0,
        "seed": seed,
    }


def tier_a_sampling_params_vllm(seed: int) -> dict[str, Any]:
    """Build the recorded deterministic vLLM Tier-A sampler settings.

    Parameters
    ----------
    seed : int
        Request seed recorded in the pinned vLLM sampling settings.

    Returns
    -------
    dict[str, Any]
        Pinned settings in their engine-normalized form, including the
        request seed, limits and special-token policy.
    """
    _checked_seed(seed)
    return {
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 0,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "seed": seed,
        "n": 1,
        "detokenize": True,
        "skip_special_tokens": True,
        "logprobs": None,
    }


def _sampler_for(stack: str, seed: int) -> dict[str, Any]:
    """The producing stack's Tier-A tuple at ``seed``.

    Records serialize the sampler expectation of the stack that
    produced them; the diff-reports mirror carries its own copy of
    each stack's tuple and compares per stack.
    """
    if stack == VLLM_STACK:
        return tier_a_sampling_params_vllm(seed)
    return tier_a_sampler_params(seed)


def config_fingerprint_for(config: Mapping[str, Any]) -> str:
    """SHA-256 over the canonical JSON of an identity config block.

    The block itself is recorded verbatim in the identity, so the
    diff-reports mirror recomputes this fingerprint from the stored
    block and compares — a fingerprint is never trusted as reported.

    Parameters
    ----------
    config
        Admitted identity configuration to serialize canonically.

    Returns
    -------
    str
        The hexadecimal SHA-256 of the canonical JSON configuration.
    """
    return sha256_hex(canonical_json(dict(config)).encode("utf-8"))


# ---------------------------------------------------------------------------
# GGUF declared-token reader (A11)
#
# A minimal stdlib reader for the GGUF metadata section: enough to
# extract the tokenizer's declared BOS/EOS token ids. The format is
# the ggml-org GGUF spec: magic, version, tensor count, metadata KV
# count, then typed key/value pairs. Reads are capped; a malformed
# or hostile file is a checkpoint problem, never a crash.
# ---------------------------------------------------------------------------

_GGUF_SCALAR_SIZES = {
    0: 1,  # UINT8
    1: 1,  # INT8
    2: 2,  # UINT16
    3: 2,  # INT16
    4: 4,  # UINT32
    5: 4,  # INT32
    6: 4,  # FLOAT32
    7: 1,  # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}
_GGUF_STRING = 8
_GGUF_ARRAY = 9


class _GgufReader:
    """Bounds-checked cursor over GGUF metadata bytes."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._pos = 0

    def take(self, count: int) -> bytes:
        if count < 0 or self._pos + count > len(self._data):
            raise StackUnavailableError("stack_checkpoint_unavailable")
        chunk = self._data[self._pos : self._pos + count]
        self._pos += count
        return chunk

    def u32(self) -> int:
        return int(struct.unpack("<I", self.take(4))[0])

    def u64(self) -> int:
        return int(struct.unpack("<Q", self.take(8))[0])

    def string(self) -> str:
        length = self.u64()
        if length > _GGUF_MAX_STRING_BYTES:
            raise StackUnavailableError("stack_checkpoint_unavailable")
        return self.take(length).decode("utf-8", errors="replace")

    def skip_value(self, value_type: int) -> None:
        if value_type in _GGUF_SCALAR_SIZES:
            self.take(_GGUF_SCALAR_SIZES[value_type])
        elif value_type == _GGUF_STRING:
            self.string()
        elif value_type == _GGUF_ARRAY:
            element_type = self.u32()
            count = self.u64()
            if count > _GGUF_MAX_STRING_BYTES:
                raise StackUnavailableError("stack_checkpoint_unavailable")
            if element_type in _GGUF_SCALAR_SIZES:
                self.take(_GGUF_SCALAR_SIZES[element_type] * count)
            elif element_type == _GGUF_STRING:
                for _ in range(count):
                    self.string()
            else:
                raise StackUnavailableError("stack_checkpoint_unavailable")
        else:
            raise StackUnavailableError("stack_checkpoint_unavailable")

    def value(self, value_type: int) -> Any:
        if value_type == 4:  # UINT32
            return self.u32()
        if value_type == 5:  # INT32
            raw = self.u32()
            return raw - 2**32 if raw >= 2**31 else raw
        if value_type == _GGUF_ARRAY:
            element_type = self.u32()
            count = self.u64()
            if count > 4096:
                raise StackUnavailableError("stack_checkpoint_unavailable")
            if element_type in (4, 5):
                return [self.value(element_type) for _ in range(count)]
            self._pos -= 12
            self.skip_value(value_type)
            return None
        self.skip_value(value_type)
        return None


def read_gguf_declared_tokens(path: Path) -> dict[str, Any]:
    """Read the token identity declared in a GGUF checkpoint.

    Parameters
    ----------
    path : Path
        Path to the local GGUF file whose declared token metadata will be
        read.

    Returns
    -------
    dict[str, Any]
        Declared EOS identifiers, optional BOS identifier, and optional
        encoded file type.

    Raises
    ------
    ValueError
        The path is absent, unreadable, or has invalid GGUF metadata.
    """
    try:
        with path.open("rb") as handle:
            header = handle.read(24)
            if len(header) < 24 or header[:4] != b"GGUF":
                raise StackUnavailableError("stack_checkpoint_unavailable")
            version, _tensors, kv_count = struct.unpack("<IQQ", header[4:24])
            if version not in (1, 2, 3):
                raise StackUnavailableError("stack_checkpoint_unavailable")
            if kv_count > _GGUF_MAX_METADATA_KEYS:
                raise StackUnavailableError("stack_checkpoint_unavailable")
            # Metadata for real checkpoints is small; cap the read so
            # a hostile header cannot make us slurp the tensor data.
            blob = handle.read(64 * 1024 * 1024)
    except OSError:
        raise StackUnavailableError("stack_checkpoint_unavailable") from None
    reader = _GgufReader(blob)
    found: dict[str, Any] = {}
    wanted = {
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.bos_token_id",
        "general.file_type",
    }
    for _ in range(kv_count):
        key = reader.string()
        value_type = reader.u32()
        if key in wanted:
            if key in found:
                raise StackUnavailableError("stack_checkpoint_unavailable")
            found[key] = reader.value(value_type)
        else:
            reader.skip_value(value_type)

    def _id_list(raw: Any) -> list[int]:
        # Declared ids live in the token-id space: a negative INT32
        # or an out-of-range magnitude is not a token id (E-L2).
        if type(raw) is int and not isinstance(raw, bool):
            return [raw] if 0 <= raw < MAX_TOKEN_ID else []
        if type(raw) is list:
            return [
                item
                for item in raw
                if type(item) is int and not isinstance(item, bool) and 0 <= item < MAX_TOKEN_ID
            ]
        return []

    eos_ids = _id_list(found.get("tokenizer.ggml.eos_token_id"))
    bos_list = _id_list(found.get("tokenizer.ggml.bos_token_id"))
    file_type = found.get("general.file_type")
    return {
        "eos_token_ids": eos_ids,
        "bos_token_id": bos_list[0] if bos_list else None,
        "file_type": file_type if type(file_type) is int and file_type >= 0 else None,
    }


# ---------------------------------------------------------------------------
# Request / capability / identity / observation records (§5, §6)
# ---------------------------------------------------------------------------


#: Token-id space bound: real vocabularies sit far below 2**31;
#: the bound refuses magnitudes no tokenizer can declare (the
#: wave-17 lead: eos_id=10**30 passed provisional validation).
MAX_TOKEN_ID = 2**31


def _checked_token_ids(value: Any, code: str) -> tuple[int, ...]:
    # A3: the two call provenances carry different families — stack
    # output failing the vocab bound is StackUnavailable, a caller
    # request failing shape checks is InvalidInput.
    if type(value) not in (list, tuple):
        if code == "token_vocab_mismatch":
            raise StackUnavailableError(code)
        raise InvalidInputError(code)
    out: list[int] = []
    for item in value:
        if type(item) is not int or isinstance(item, bool) or not 0 <= item < MAX_TOKEN_ID:
            if code == "token_vocab_mismatch":
                raise StackUnavailableError(code)
            raise InvalidInputError(code)
        out.append(item)
    return tuple(out)


def _checked_seed(value: Any) -> int:
    if type(value) is not int or isinstance(value, bool) or value < 0:
        raise InvalidInputError("stack_request_invalid")
    return value


@dataclass(frozen=True)
class StackRequest:
    """One execution request, carrying every pinned field (§5.2).

    The request carries the vLLM-shaped fields (``stop_token_ids``,
    ``min_tokens``, ``cache_salt``, ``include_stop_str_in_output``)
    even though the llama arm cannot honour them: exercising one
    produces a ``capability_absent`` cell, so the schema is frozen
    once and stack differences stay visible as data.

    ``seed`` has no default on purpose: request seeds derive from
    the run seed via ``core.request_seed_for`` at the driver, so two
    requests in one run never silently share a seed.
    """

    prompt_ids: tuple[int, ...]
    seed: int
    max_new_tokens: int = 64
    stop_texts: tuple[str, ...] = ()
    stop_token_ids: tuple[int, ...] = ()
    eos_id: int | None = None
    include_stop_str_in_output: bool = False
    ignore_eos: bool = False
    min_tokens: int = 0
    cache_salt: str | None = None
    cache_mode: str = "standalone"

    def __post_init__(self) -> None:
        prompt = _checked_token_ids(self.prompt_ids, "stack_request_invalid")
        if not prompt:
            raise InvalidInputError("stack_request_invalid")
        if len(prompt) > diffbackends.MAX_PROMPT_IDS:
            raise BudgetRefusalError("stack_request_invalid")
        object.__setattr__(self, "prompt_ids", prompt)
        _checked_seed(self.seed)
        if (
            type(self.max_new_tokens) is not int
            or isinstance(self.max_new_tokens, bool)
            or not 1 <= self.max_new_tokens <= 4096
        ):
            raise BudgetRefusalError("stack_request_invalid")
        stops = diffbackends._checked_stop_texts(self.stop_texts) if self.stop_texts else ()
        object.__setattr__(self, "stop_texts", stops)
        object.__setattr__(
            self,
            "stop_token_ids",
            _checked_token_ids(self.stop_token_ids, "stack_request_invalid"),
        )
        if self.eos_id is not None and (
            type(self.eos_id) is not int
            or isinstance(self.eos_id, bool)
            or not 0 <= self.eos_id < MAX_TOKEN_ID
        ):
            raise InvalidInputError("stack_request_invalid")
        for flag in (self.include_stop_str_in_output, self.ignore_eos):
            if type(flag) is not bool:
                raise InvalidInputError("stack_request_invalid")
        if (
            type(self.min_tokens) is not int
            or isinstance(self.min_tokens, bool)
            or self.min_tokens < 0
        ):
            raise InvalidInputError("stack_request_invalid")
        if self.cache_salt is not None and type(self.cache_salt) is not str:
            raise InvalidInputError("stack_request_invalid")
        if self.cache_mode not in CACHE_POSITIONS:
            raise InvalidInputError("stack_request_invalid")

    def request_config(self, sampler: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """The recorded request configuration (§6.3): verbatim fields.

        Stop texts appear as digests, never raw (the winner is a list
        index, so the texts themselves are never needed downstream).
        ``sampler`` is the producing stack's Tier-A tuple (the record
        builder passes :func:`_sampler_for` of the identity's stack);
        the default is the llama tuple, so a bare call serializes
        exactly as it always has.

        Parameters
        ----------
        sampler
            Measured stack sampler settings. Omit to use the llama.cpp settings.

        Returns
        -------
        dict[str, Any]
            The serialized request settings, including stop-text digests and cache settings.
        """
        return {
            "max_new_tokens": self.max_new_tokens,
            "stop_text_digests": [_text_digest(text) for text in self.stop_texts],
            "stop_token_ids": list(self.stop_token_ids),
            "eos_id": self.eos_id,
            "include_stop_str_in_output": self.include_stop_str_in_output,
            "ignore_eos": self.ignore_eos,
            "min_tokens": self.min_tokens,
            "cache_salt_present": self.cache_salt is not None,
            "cache_mode": self.cache_mode,
            "seed": self.seed,
            "sampler": dict(sampler) if sampler is not None else tier_a_sampler_params(self.seed),
        }


@dataclass(frozen=True)
class StackCapabilities:
    """What the probed stack offers, as data (§5.2/A2).

    ``False`` never degrades an execution; it routes the cells that
    exercise the capability to ``capability_absent`` records.
    """

    raw_token_ids: bool
    stop_token_ids: bool
    cached_token_reporting: bool
    token_id_echo: bool
    prompt_echo: bool
    min_tokens: bool
    include_stop_str_in_output: bool

    def as_dict(self) -> dict[str, bool]:
        """Project probed capability flags into the serving receipt schema.

        Returns
        -------
        dict[str, bool]
            Mapping of the receipt's capability names to their observed Boolean
            flags.
        """
        return {
            "raw_token_ids": self.raw_token_ids,
            "stop_token_ids": self.stop_token_ids,
            "cached_token_reporting": self.cached_token_reporting,
            "token_id_echo": self.token_id_echo,
            "prompt_echo": self.prompt_echo,
            "min_tokens": self.min_tokens,
            "include_stop_str_in_output": self.include_stop_str_in_output,
        }


@dataclass(frozen=True)
class StackIdentity:
    """The identity a run's verdicts are keyed by (§6.2).

    ``config`` is the exact fingerprint input block, recorded
    verbatim; ``config_fingerprint`` is its SHA-256 and is recomputed
    by the diff-reports mirror from the stored block.
    """

    stack: str
    stack_version: str
    checkpoint_digest: str
    checkpoint_bytes: int
    tokenizer_fingerprint: str
    hardware_class: str
    declared_eos_ids: tuple[int, ...]
    config: dict[str, Any]
    config_fingerprint: str

    def as_dict(self) -> dict[str, Any]:
        """Project the observed stack identity into its receipt fields.

        Returns
        -------
        dict[str, Any]
            A new outer mapping with EOS IDs converted to a list. The
            configuration is the original fingerprint input and is shared
            with the identity.
        """
        return {
            "stack": self.stack,
            "stack_version": self.stack_version,
            "checkpoint_digest": self.checkpoint_digest,
            "checkpoint_bytes": self.checkpoint_bytes,
            "tokenizer_fingerprint": self.tokenizer_fingerprint,
            "hardware_class": self.hardware_class,
            "declared_eos_ids": list(self.declared_eos_ids),
            "config": self.config,
            "config_fingerprint": self.config_fingerprint,
        }


@dataclass(frozen=True)
class StackObservation:
    """What one execution returned, classified into fixed vocabulary.

    ``detail`` is ``""`` for a clean observation; any other value is
    a code from the §8.1 vocabulary. ``returned_ids`` is ``None``
    when no stream exists to record (capability-absent,
    execution-failed, invalid and unclassified outcomes).
    """

    returned_ids: tuple[int, ...] | None
    finish_class: str
    stop_winner: dict[str, Any] | None
    cache_n_reported: int | None
    tokens_cached_reported: int | None
    tokens_evaluated_reported: int | None
    returned_text_digest: str | None
    server_detok_digest: str | None
    config_echo_digest: str | None
    detail: str = ""
    #: vLLM-shaped cache quantity (``num_cache_creation_tokens``):
    #: prompt tokens the engine computed and wrote to its prefix
    #: cache. Always None on the llama arm, whose server reports no
    #: such quantity.
    cache_creation_tokens_reported: int | None = None
    #: Digest of the paired arm's text (the same request run with
    #: ``skip_special_tokens=False`` on the vLLM arm). Always None
    #: on the llama arm, whose detokenization has no such pairing.
    returned_text_digest_no_special: str | None = None

    def as_dict(self) -> dict[str, Any]:
        """Project the measured observation into its receipt fields.

        Returns
        -------
        dict[str, Any]
            A new outer mapping with a list of returned IDs when a stream
            exists and None when it is unavailable. The stop winner remains
            the observation's mapping. Unreported cache and text evidence
            remains None.
        """
        return {
            "returned_ids": list(self.returned_ids) if self.returned_ids is not None else None,
            "finish_class": self.finish_class,
            "stop_winner": self.stop_winner,
            "cache_n_reported": self.cache_n_reported,
            "tokens_cached_reported": self.tokens_cached_reported,
            "tokens_evaluated_reported": self.tokens_evaluated_reported,
            "cache_creation_tokens_reported": self.cache_creation_tokens_reported,
            "returned_text_digest": self.returned_text_digest,
            "returned_text_digest_no_special": self.returned_text_digest_no_special,
            "server_detok_digest": self.server_detok_digest,
            "config_echo_digest": self.config_echo_digest,
            "detail": self.detail,
        }


class ExecutionBackend(Protocol):
    """The execution-backend protocol, beside ``core.Backend`` (C7).

    An implementation probes once (identity + gates G1–G5), then
    executes pinned requests. ``probe`` raises ``ValueError`` with a
    §8.1 detail code when a gate fails; ``execute`` never raises for
    a stack-side failure — it returns an observation whose ``detail``
    carries the fixed-vocabulary outcome — except
    :class:`ExecutionCancelled`, which produces no observation.
    """

    identity: StackIdentity | None

    @property
    def capabilities(self) -> StackCapabilities:
        """Expose the execution backend's current capability flags.

        Returns
        -------
        StackCapabilities
            Capability record for the probed serving backend, used to gate supported
            measurement paths.
        """
        ...

    def probe(self) -> StackIdentity:
        """Verify the serving stack and return the identity used to bind its observations.

        Returns
        -------
        StackIdentity
            The admitted stack identity that binds subsequent observations.

        Raises
        ------
        ValueError
            An admission check rejects the checkpoint, runtime, or configuration.
        """
        ...

    def execute(
        self, request: StackRequest, *, cancel: threading.Event | None = None
    ) -> StackObservation:
        """Run one request through an admitted serving backend.

        Parameters
        ----------
        request
            Prompt IDs and explicit stop, sampler, and cache settings.
        cancel
            Optional event used to prevent dispatch and to stop follow-up work.

        Returns
        -------
        StackObservation
            Returned tokens and counters, or a fixed detail code for an absent
            capability or failed request.

        Raises
        ------
        ValueError
            No stack identity is available for this execution.
        ExecutionCancelled
            The call stopped at a cancellation boundary.
        """
        ...

    def reset_cache(self) -> bool:
        """Return whether the stack completed a cache reset for the next measurement.

        Returns
        -------
        bool
            Whether the stack reported a successful reset.
        """
        ...

    def verify_identity(self) -> bool:
        """Return whether the stack still matches the admitted identity.

        Returns
        -------
        bool
            Whether the current stack matches the admitted identity.
        """
        ...


def _absent_observation() -> StackObservation:
    return StackObservation(
        returned_ids=None,
        finish_class="unclassified",
        stop_winner=None,
        cache_n_reported=None,
        tokens_cached_reported=None,
        tokens_evaluated_reported=None,
        returned_text_digest=None,
        server_detok_digest=None,
        config_echo_digest=None,
        detail=CAPABILITY_ABSENT,
    )


# ---------------------------------------------------------------------------
# llama.cpp HTTP backend (pinned window: tag b12182)
#
# The documented launch posture (design doc §4, adjudicated Q1):
# loopback bind, --parallel 1, --api-key, --no-webui,
# --slot-save-path <dedicated operator dir, created before launch>,
# --cache-ram 0. The backend never launches a server; it measures
# the operator's server *as found* and fingerprints the posture it
# can prove (an unauthenticated request is rejected; slot erase is
# available; the web UI reports disabled). --cache-ram 0 cannot be
# read back from the API at b12182, so the fingerprint binds the
# measured cache probe instead, and the cache *sequence* verifies
# coldness itself (C-3) rather than trusting the launch line.
# ---------------------------------------------------------------------------

_PROBE_SEED = 1234
_PROBE_MAX_NEW_TOKENS = 8
_G5_MAX_NEW_TOKENS = 4


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects: a redirect is a different endpoint."""

    def redirect_request(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> None:
        return None


def _opener() -> urllib.request.OpenerDirector:
    # Empty ProxyHandler: environment proxies must never see (or
    # reroute) loopback measurement traffic.
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


def _build_info_commit(build_info: Any) -> str | None:
    """The commit prefix in a ``b<N>-<hex>`` build_info, or None."""
    if type(build_info) is not str:
        return None
    head, sep, tail = build_info.partition("-")
    if not sep or not head.startswith("b") or not head[1:].isdigit():
        return None
    if len(tail) < 7 or len(tail) > 40:
        return None
    if any(char not in "0123456789abcdef" for char in tail):
        return None
    return tail


def _echo_matches(echo: Any, params: Mapping[str, Any]) -> bool:
    """Exact Tier-A echo comparison (G2): every carried field, verbatim."""
    if type(echo) is not dict:
        return False
    for key, expected in params.items():
        if key not in echo:
            return False
        seen = echo[key]
        if type(expected) is list:
            if type(seen) is not list or seen != expected:
                return False
        elif type(expected) is float:
            if type(seen) not in (int, float) or isinstance(seen, bool):
                return False
            # Exact comparison, never a float() conversion (S3-1):
            # Python compares int/float mathematically exactly, while
            # float(10**400) raised OverflowError on a hostile echo.
            if seen != expected:
                return False
        elif type(expected) is int:
            if type(seen) is not int or isinstance(seen, bool) or seen != expected:
                return False
        elif seen != expected:
            return False
    return True


def _int_field(payload: Mapping[str, Any], key: str) -> int | None:
    value = payload.get(key)
    if type(value) is int and not isinstance(value, bool):
        return value
    return None


class LlamacppHttpBackend:
    """An :class:`ExecutionBackend` driving llama.cpp's HTTP API.

    Construction validates the endpoint (loopback ``http`` only, no
    credentials/query/fragment in the URL, an API key is required —
    the ratified posture has no unguarded form) and binds the
    checkpoint: the GGUF file's SHA-256 and its declared BOS/EOS ids
    are read at construction, so an unreadable checkpoint fails
    before any server traffic.
    """

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str,
        gguf_path: Path,
        tokenizer: Any,
        tokenizer_fingerprint: str,
        hardware_class: str = "cpu",
        timeout_s: float = 120.0,
    ) -> None:
        import urllib.parse

        parts = urllib.parse.urlsplit(base_url)
        if (
            parts.scheme != "http"
            or parts.hostname not in ("127.0.0.1", "::1", "localhost")
            or parts.username is not None
            or parts.password is not None
            or parts.query
            or parts.fragment
            or type(api_key) is not str
            or not api_key
            or hardware_class not in HARDWARE_CLASSES
        ):
            raise InvalidInputError("stack_endpoint_refused")
        # The timeout reaches socket settimeout: nan/negative
        # raise ValueError and inf/huge raise OverflowError
        # outside the transport classification (wave 16,
        # BH16-2). Refuse with the fixed vocabulary.
        if (
            type(timeout_s) not in (int, float)
            or not math.isfinite(timeout_s)
            or not 0 < timeout_s <= 86400
        ):
            raise InvalidInputError("stack_timeout_invalid")
        self._base = base_url.rstrip("/")
        self._api_key = api_key
        self._gguf_path = Path(gguf_path)
        self._tokenizer = tokenizer
        self._tokenizer_fingerprint = tokenizer_fingerprint
        self._hardware_class = hardware_class
        self._timeout_s = timeout_s
        try:
            digest = hashlib.sha256()
            size = 0
            with self._gguf_path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
                    size += len(chunk)
        except OSError:
            raise StackUnavailableError("stack_checkpoint_unavailable") from None
        self._checkpoint_digest = digest.hexdigest()
        self._checkpoint_bytes = size
        declared = read_gguf_declared_tokens(self._gguf_path)
        if not declared["eos_token_ids"]:
            raise StackUnavailableError("stack_checkpoint_unavailable")
        self._declared_eos = tuple(sorted(set(declared["eos_token_ids"])))
        self._declared_bos = declared["bos_token_id"]
        self.identity: StackIdentity | None = None
        self._props_snapshot: dict[str, Any] | None = None
        self._slot_erase_available = False
        self._opener = _opener()

    # -- tokenizer plumbing (the tokenizer is injected; this module
    #    never imports transformers) --

    def _tok_encode(self, text: str) -> tuple[int, ...]:
        ids = self._tokenizer.encode(text, add_special_tokens=False)
        return _checked_token_ids(ids, "token_vocab_mismatch")

    def _tok_decode(self, ids: Iterable[int]) -> str:
        text = self._tokenizer.decode(list(ids), skip_special_tokens=False)
        if type(text) is not str:
            raise StackUnavailableError("token_vocab_mismatch")
        return text

    def decode_ids(self, ids: tuple[int, ...]) -> str:
        """Decode IDs using the verified serving tokenizer.

        Parameters
        ----------
        ids : tuple[int, ...]
            Token IDs in output order.

        Returns
        -------
        str
            Decoded text used by the independent stop predictor.
        """
        return self._tok_decode(ids)

    # -- HTTP plumbing --

    def _call(
        self,
        method: str,
        path: str,
        body: Mapping[str, Any] | None,
        *,
        authenticated: bool = True,
    ) -> tuple[int, Any]:
        data = None
        headers = {"Accept": "application/json"}
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if authenticated:
            headers["Authorization"] = f"Bearer {self._api_key}"
        # The base URL was validated at construction (plain HTTP,
        # loopback host, no userinfo/query/fragment) and the path
        # is an internal constant: opening it is the validated
        # endpoint, not a new exposure.
        request = urllib.request.Request(  # noqa: S310
            self._base + path, data=data, headers=headers, method=method
        )
        try:
            with self._opener.open(request, timeout=self._timeout_s) as response:
                raw = response.read(_MAX_RESPONSE_BYTES + 1)
                status = int(response.status)
        except urllib.error.HTTPError as exc:
            # A fault reading the error body is a transport failure
            # like any other (RTI-08): http.client.IncompleteRead is
            # an HTTPException, not an OSError, and must not escape
            # the _StackUnreachable classification every caller
            # handles.
            try:
                with contextlib.closing(exc):
                    raw = exc.read(_MAX_RESPONSE_BYTES + 1)
                    status = int(exc.code)
            except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException):
                raise _StackUnreachable from None
        except (
            urllib.error.URLError,
            TimeoutError,
            OSError,
            http.client.HTTPException,
            # settimeout's own refusals (wave 16, BH16-2
            # defense-in-depth; the ctor already bounds the
            # value, but a transport refusal must never escape
            # as a raw traceback or a CPython error string).
            ValueError,
            OverflowError,
        ):
            raise _StackUnreachable from None
        if len(raw) > _MAX_RESPONSE_BYTES:
            return status, None
        try:
            return status, json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return status, None

    def _wait_health(self) -> None:
        import time

        deadline = time.monotonic() + min(self._timeout_s, 60.0)
        while True:
            try:
                status, payload = self._call("GET", "/health", None, authenticated=False)
                if status == 200 and type(payload) is dict and payload.get("status") == "ok":
                    return
            except _StackUnreachable:
                pass
            if time.monotonic() >= deadline:
                raise StackUnavailableError("stack_unreachable")
            time.sleep(0.25)

    def reset_cache(self) -> bool:
        """The cache driver's name for the slot erase (Step 5 seam).

        Returns
        -------
        bool
            Whether the serving slot erase completed.
        """
        return self.erase_slot()

    def erase_slot(self) -> bool:
        """Erase slot 0 (A2 hygiene); availability is posture data.

        Returns
        -------
        bool
            Whether the server accepted the slot erase.
        """
        try:
            status, _payload = self._call("POST", "/slots/0?action=erase", {})
        except _StackUnreachable:
            return False
        return status == 200

    # -- probe: gates A3, G1–G5 in order --

    def probe(self) -> StackIdentity:
        """Verify the loopback server and return the admitted llama.cpp identity.

        The probe checks authentication, engine and model identity, request
        echo, and sentinel behavior. It attempts to clear the serving slot
        before the cold-cache sentinel.

        Returns
        -------
        StackIdentity
            The verified server identity and the inputs needed to bind its observations.

        Raises
        ------
        ValueError
            A server posture or measurement admission check failed.
        """
        self._wait_health()
        # A3 (auth posture): the slot/props surface must reject an
        # unauthenticated caller and accept the operator key. C-1(a)
        # was discharged by execution at b12182 (pre-routing 401s);
        # the probe re-verifies it against the server as found.
        try:
            unauth_status, _ = self._call("GET", "/props", None, authenticated=False)
            auth_status, props = self._call("GET", "/props", None, authenticated=True)
        except _StackUnreachable:
            raise StackUnavailableError("stack_unreachable") from None
        if unauth_status != 401 or auth_status != 200 or type(props) is not dict:
            raise StackUnavailableError("stack_endpoint_refused")
        # G1 (identity window): commit prefix + resolved model path
        # + the single-slot topology the protocol pins.
        build_info = props.get("build_info")
        commit = _build_info_commit(build_info)
        if commit is None or not LLAMACPP_COMMIT.startswith(commit):
            if commit is None and type(build_info) is str and build_info:
                raise StackUnavailableError("stack_identity_unavailable")
            raise StackUnavailableError("stack_version_unsupported")
        model_path = props.get("model_path")
        if type(model_path) is not str or Path(model_path).resolve() != self._gguf_path.resolve():
            raise StackUnavailableError("stack_identity_unavailable")
        if props.get("total_slots") != 1:
            raise StackUnavailableError("stack_topology_mismatch")
        self._props_snapshot = {
            "build_info": build_info,
            "model_path": model_path,
            "total_slots": 1,
        }
        # Slot-erase availability is posture data (the fallback
        # posture records capability-absent cache cells); the probe
        # erase also makes the G5 cold arm genuinely post-erase.
        self._slot_erase_available = self.erase_slot()
        # G2 (config echo) on the sentinel, Tier-A pinned.
        try:
            sentinel_ids = self._tok_encode(SENTINEL_TEXT)
        except ValueError:
            raise StackUnavailableError("token_vocab_mismatch") from None
        if len(sentinel_ids) < 2:
            raise StackUnavailableError("token_vocab_mismatch")
        probe_request = StackRequest(
            prompt_ids=sentinel_ids, seed=_PROBE_SEED, max_new_tokens=_PROBE_MAX_NEW_TOKENS
        )
        observation = self._raw_completion(probe_request, cache_prompt=False)
        if observation.detail == "stack_unreachable":
            raise StackUnavailableError("stack_unreachable")
        if observation.detail != "" or observation.returned_ids is None:
            detail = observation.detail or "stack_response_invalid"
            raise StackUnavailableError(detail)
        # G3 (prompt echo, text form): the response's prompt text
        # must equal the local detokenization AND the server's own
        # /detokenize of the sent ids (amendment R-5: text equality,
        # never an ids-valued prompt assertion).
        status, completion = self._call(
            "POST", "/completion", self._completion_body(probe_request, cache_prompt=False)
        )
        if status != 200 or type(completion) is not dict:
            raise StackUnavailableError("stack_execution_failed")
        prompt_text = completion.get("prompt")
        detok_text = self._server_detokenize(sentinel_ids)
        try:
            local_text = self._tok_decode(sentinel_ids)
        except ValueError:
            raise StackUnavailableError("token_vocab_mismatch") from None
        if (
            type(prompt_text) is not str
            or prompt_text != local_text
            or detok_text is None
            or detok_text != local_text
        ):
            raise ProtocolViolationError("prompt_echo_mismatch")
        # G4 (vocab roundtrip incl. EOT): detokenize the sentinel
        # plus the declared EOT, re-tokenize both ways.
        eot = self._declared_eos[0]
        extended = (*sentinel_ids, eot)
        extended_text = self._server_detokenize(extended)
        if extended_text is None:
            raise StackUnavailableError("token_vocab_mismatch")
        server_ids = self._server_tokenize(extended_text)
        try:
            local_ids = self._tok_encode(extended_text)
        except ValueError:
            raise StackUnavailableError("token_vocab_mismatch") from None
        if server_ids != extended or local_ids != extended:
            raise StackUnavailableError("token_vocab_mismatch")
        # G5 (cache quantity is cache_n, amendment R-2): a cold arm
        # and a warm repeat of the sentinel; discrimination is
        # warm > cold. Missing cache_n is capability data, not a
        # probe failure.
        g5_request = StackRequest(
            prompt_ids=sentinel_ids, seed=_PROBE_SEED, max_new_tokens=_G5_MAX_NEW_TOKENS
        )
        cold = self._raw_completion(g5_request, cache_prompt=True)
        warm = self._raw_completion(g5_request, cache_prompt=True)
        cached_reporting = (
            cold.cache_n_reported is not None
            and warm.cache_n_reported is not None
            and warm.cache_n_reported > cold.cache_n_reported
        )
        capabilities = StackCapabilities(
            raw_token_ids=True,
            stop_token_ids=False,  # U1: zero stop_token surface at b12182
            cached_token_reporting=cached_reporting,
            token_id_echo=True,
            prompt_echo=True,
            min_tokens=False,
            include_stop_str_in_output=False,
        )
        settings = props.get("default_generation_settings")
        tier_a = tier_a_sampler_params(_PROBE_SEED)
        tier_a.pop("seed")
        config: dict[str, Any] = {
            "protocol": PROTOCOL_VERSION,
            "stack": LLAMACPP_STACK,
            "build_info": build_info,
            "total_slots": 1,
            "model_path_digest": _text_digest(model_path),
            "checkpoint_sha256": self._checkpoint_digest,
            "declared_eos_ids": list(self._declared_eos),
            "generation_settings_digest": sha256_hex(canonical_json(settings).encode("utf-8"))
            if settings is not None
            else None,
            "posture": {
                "api_key_required": True,
                "slot_erase_available": self._slot_erase_available,
                "endpoint_slots": props.get("endpoint_slots") is True,
                "ui_enabled": props.get("ui") is True,
            },
            "cache_probe": {
                "cold_cache_n": cold.cache_n_reported,
                "warm_cache_n": warm.cache_n_reported,
            },
            "tier_a": tier_a,
        }
        identity = StackIdentity(
            stack=LLAMACPP_STACK,
            stack_version=str(build_info),
            checkpoint_digest=self._checkpoint_digest,
            checkpoint_bytes=self._checkpoint_bytes,
            tokenizer_fingerprint=self._tokenizer_fingerprint,
            hardware_class=self._hardware_class,
            declared_eos_ids=self._declared_eos,
            config=config,
            config_fingerprint=config_fingerprint_for(config),
        )
        self.identity = identity
        self._capabilities = capabilities
        return identity

    @property
    def capabilities(self) -> StackCapabilities:
        """Read the capability flags from the admitted server.

        Returns
        -------
        StackCapabilities
            Flags measured by the last successful probe.

        Raises
        ------
        ValueError
            A successful probe has yet to publish the capability flags.
        """
        caps: StackCapabilities | None = getattr(self, "_capabilities", None)
        if caps is None:
            raise StackUnavailableError("stack_identity_unavailable")
        return caps

    def verify_identity(self) -> bool:
        """Re-read /props and compare the identity-bearing fields (A8).

        Any change — or an unreachable server — returns False; the
        caller decides which cells the change invalidates.

        Returns
        -------
        bool
            Whether the identity fields still match the admission snapshot.
        """
        if self._props_snapshot is None:
            return False
        try:
            status, props = self._call("GET", "/props", None, authenticated=True)
        except _StackUnreachable:
            return False
        if status != 200 or type(props) is not dict:
            return False
        return all(props.get(key) == value for key, value in self._props_snapshot.items())

    # -- completion plumbing --

    def _completion_body(self, request: StackRequest, *, cache_prompt: bool) -> dict[str, Any]:
        body: dict[str, Any] = dict(tier_a_sampler_params(request.seed))
        body.update(
            {
                "prompt": list(request.prompt_ids),
                "n_predict": request.max_new_tokens,
                "stop": list(request.stop_texts),
                "ignore_eos": request.ignore_eos,
                "cache_prompt": cache_prompt,
                "id_slot": 0,
                "return_tokens": True,
                "stream": False,
            }
        )
        return body

    def _server_detokenize(self, ids: Iterable[int]) -> str | None:
        try:
            status, payload = self._call("POST", "/detokenize", {"tokens": list(ids)})
        except _StackUnreachable:
            return None
        if status != 200 or type(payload) is not dict:
            return None
        content = payload.get("content")
        return content if type(content) is str else None

    def _server_tokenize(self, text: str) -> tuple[int, ...] | None:
        try:
            status, payload = self._call("POST", "/tokenize", {"content": text})
        except _StackUnreachable:
            return None
        if status != 200 or type(payload) is not dict:
            return None
        try:
            return _checked_token_ids(payload.get("tokens"), "token_vocab_mismatch")
        except ValueError:
            return None

    def _raw_completion(self, request: StackRequest, *, cache_prompt: bool) -> StackObservation:
        """One /completion call, classified; never raises for stack faults."""
        try:
            status, payload = self._call(
                "POST", "/completion", self._completion_body(request, cache_prompt=cache_prompt)
            )
        except _StackUnreachable:
            return StackObservation(
                returned_ids=None,
                finish_class="unclassified",
                stop_winner=None,
                cache_n_reported=None,
                tokens_cached_reported=None,
                tokens_evaluated_reported=None,
                returned_text_digest=None,
                server_detok_digest=None,
                config_echo_digest=None,
                detail="stack_unreachable",
            )
        if status != 200 or type(payload) is not dict:
            return StackObservation(
                returned_ids=None,
                finish_class="unclassified",
                stop_winner=None,
                cache_n_reported=None,
                tokens_cached_reported=None,
                tokens_evaluated_reported=None,
                returned_text_digest=None,
                server_detok_digest=None,
                config_echo_digest=None,
                detail="stack_execution_failed",
            )
        return self._classify(request, payload)

    def _classify(self, request: StackRequest, payload: dict[str, Any]) -> StackObservation:
        tokens_raw = payload.get("tokens")
        content = payload.get("content")
        stop_type = payload.get("stop_type")
        settings = payload.get("generation_settings")
        echo_digest = (
            sha256_hex(canonical_json(settings).encode("utf-8")) if type(settings) is dict else None
        )
        timings = payload.get("timings")
        cache_n = _int_field(timings, "cache_n") if type(timings) is dict else None
        base: dict[str, Any] = {
            "cache_n_reported": cache_n,
            "tokens_cached_reported": _int_field(payload, "tokens_cached"),
            "tokens_evaluated_reported": _int_field(payload, "tokens_evaluated"),
            "config_echo_digest": echo_digest,
        }
        if (
            type(tokens_raw) is not list
            or any(type(t) is not int or isinstance(t, bool) for t in tokens_raw)
            or type(content) is not str
            or type(stop_type) is not str
        ):
            return StackObservation(
                returned_ids=None,
                finish_class="unclassified",
                stop_winner=None,
                returned_text_digest=None,
                server_detok_digest=None,
                detail="stack_response_invalid",
                **base,
            )
        tokens = tuple(tokens_raw)
        # The decode is inlined (not _tok_decode) because the two
        # failure classes must stay distinct: a decoder EXCEPTION on
        # these ids means the stack returned ids outside the local
        # vocabulary (S3-2) -- the response is invalid, and pre-fix
        # the ids were banked as a normal observation whose predictor
        # decode then raised a raw KeyError out of execute_cell. A
        # non-str decode RESULT is a tokenizer-health fault, which
        # keeps raising token_vocab_mismatch exactly as the probe
        # gates have always required.
        try:
            decoded_locally = self._tokenizer.decode(list(tokens), skip_special_tokens=False)
        except (KeyError, IndexError, ValueError, OverflowError):
            return StackObservation(
                returned_ids=None,
                finish_class="unclassified",
                stop_winner=None,
                returned_text_digest=None,
                server_detok_digest=None,
                detail="stack_response_invalid",
                **base,
            )
        if type(decoded_locally) is not str:
            raise StackUnavailableError("token_vocab_mismatch")
        detok = self._server_detokenize(tokens)
        common: dict[str, Any] = {
            "returned_ids": tokens,
            "returned_text_digest": _text_digest(content),
            "server_detok_digest": _text_digest(detok) if detok is not None else None,
            **base,
        }
        if not _echo_matches(settings, tier_a_sampler_params(request.seed)):
            # §7.2: the per-request echo is checked on the response
            # itself, every time — a sampler field the stack silently
            # re-pins invalidates the cell, not the run.
            return StackObservation(
                finish_class="unclassified",
                stop_winner=None,
                detail="config_echo_mismatch",
                **common,
            )
        if stop_type not in _LLAMA_STOP_TYPES:
            return StackObservation(
                finish_class="unclassified",
                stop_winner=None,
                detail="stack_response_unclassified",
                **common,
            )
        if len(tokens) > request.max_new_tokens + 1:
            # §8.5/A6: the returned length may exceed the cap by at
            # most one token (partial-multibyte overshoot).
            finish = {"eos": "eos", "word": "word", "limit": "length", "none": "none"}[stop_type]
            return StackObservation(
                finish_class=finish,
                stop_winner=None,
                detail="stack_response_invalid",
                **common,
            )
        if stop_type == "limit":
            return StackObservation(finish_class="length", stop_winner=None, detail="", **common)
        if stop_type == "none":
            return StackObservation(finish_class="none", stop_winner=None, detail="", **common)
        if stop_type == "eos":
            winner = {"kind": "eos", "id": tokens[-1]} if tokens else None
            if winner is None:
                return StackObservation(
                    finish_class="unclassified",
                    stop_winner=None,
                    detail="stack_response_invalid",
                    **common,
                )
            return StackObservation(finish_class="eos", stop_winner=winner, detail="", **common)
        # stop_type == "word"
        word = payload.get("stopping_word")
        if type(word) is not str or not word:
            return StackObservation(
                finish_class="unclassified",
                stop_winner=None,
                detail="stack_response_invalid",
                **common,
            )
        index = request.stop_texts.index(word) if word in request.stop_texts else None
        winner = {"kind": "stop_text", "index": index, "digest": _text_digest(word)}
        return StackObservation(finish_class="word", stop_winner=winner, detail="", **common)

    # -- execute (the ExecutionBackend surface) --

    def execute(
        self, request: StackRequest, *, cancel: threading.Event | None = None
    ) -> StackObservation:
        """Execute a raw-token request against the admitted llama.cpp server.

        Parameters
        ----------
        request
            Pinned request with stop and cache settings to exercise.
        cancel
            Optional event checked before the synchronous server request.

        Returns
        -------
        StackObservation
            Classified completion or an absent-capability or failure observation.

        Raises
        ------
        ValueError
            The stack identity is unavailable.
        ExecutionCancelled
            Cancellation was requested before dispatch.
        """
        if self.identity is None:
            raise StackUnavailableError("stack_identity_unavailable")
        if cancel is not None and cancel.is_set():
            raise ExecutionCancelled
        # Capability-as-data: each unsupported exercised capability
        # is an absent cell, never a degraded execution.
        if (
            request.stop_token_ids
            or request.min_tokens > 0
            or request.include_stop_str_in_output
            or request.cache_salt is not None
        ):
            return _absent_observation()
        observation = self._raw_completion(request, cache_prompt=request.cache_mode != "standalone")
        if observation.detail == "stack_unreachable":
            return StackObservation(
                returned_ids=None,
                finish_class="unclassified",
                stop_winner=None,
                cache_n_reported=None,
                tokens_cached_reported=None,
                tokens_evaluated_reported=None,
                returned_text_digest=None,
                server_detok_digest=None,
                config_echo_digest=None,
                detail="stack_execution_failed",
            )
        return observation


# ---------------------------------------------------------------------------
# vLLM offline backend (pinned window: vLLM 0.33.0, CPU, from-source)
#
# The engine runs in-process (the offline ``LLM`` surface), so there
# is no endpoint posture to fingerprint; identity instead binds the
# resolved library versions, a digest of the module's install path,
# the engine's own config read-backs, and the Tier-A environment
# pins — every value a digest or a small scalar, because the
# identity config passes verbatim into the default export (the
# closed key set is ruled in docs/SERVING_BACKENDS_DESIGN.md).
# Construction order is part of the contract: the nine environment
# pins are set into ``os.environ`` before ``vllm`` is imported (the
# library reads them at import/init time), the checkpoint is
# validated locally, and the A8(iii) one-configuration-per-process
# guard refuses a second construction whose effective environment
# digest differs from the first — an in-process engine cannot be
# re-pinned after the fact.
# ---------------------------------------------------------------------------

#: The Tier-A environment pins for the vLLM arm, set (never
#: ``setdefault``) into ``os.environ`` before the library is
#: imported: CPU target, no usage statistics or tracking, offline
#: hub, no telemetry, and the v1 engine in-process (multiprocessing
#: off — the abort surface and the read-backs are same-process).
_VLLM_ENV_PINS = {
    "VLLM_TARGET_DEVICE": "cpu",
    "VLLM_NO_USAGE_STATS": "1",
    "VLLM_DO_NOT_TRACK": "1",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",  # nosec B105 -- env flag, not a credential
    "DO_NOT_TRACK": "1",
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
}

#: Ambient names stripped before any hub/transformers/vLLM import in
#: this process (BH25-15): hub credentials (incl. the OIDC exchange
#: pair) and redirects that would move the endpoint/cache/token file.
_HUB_AMBIENT_STRIPPED = (
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HF_HUB_TOKEN",
    "HUGGINGFACE_HUB_TOKEN",
    "HF_OIDC_RESOURCE",
    "HF_OIDC_ID_TOKEN",
    "HF_TOKEN_PATH",
    "HF_ENDPOINT",
    "HUGGINGFACE_CO_STAGING",
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "HF_ASSETS_CACHE",
    "TRANSFORMERS_CACHE",
)


def _pin_vllm_environment() -> bool:
    """Strip hub credentials/redirects and set the Tier-A pins.

    BH25-15: this must run before transformers/huggingface_hub is
    imported -- hub constants freeze from the ambient env at import,
    so pins set afterwards cannot make an already-imported hub
    offline. If hub constants are already loaded and do not prove
    offline + telemetry-off + implicit-token-off + default endpoint,
    fail closed: the engine's hub behaviour in that state is
    unproven and the pin contract cannot be honoured retroactively.
    """
    # BH26-24 (vLLM lead): ambient VLLM_* (usage-stats server, API
    # key, disabling spellings) and provider namespaces never reach
    # the engine; only the Tier-A pins below are set, after the
    # strip. HF_HOME/HF_HUB_ENABLE_HF_TRANSFER ride the HF_ prefix.
    kvcache_present = "VLLM_CPU_KVCACHE_SPACE" in os.environ
    prefixes = (
        "ANTHROPIC_",
        "AZURE_",
        "GEMINI_",
        "HF_",
        "HUGGINGFACE_",
        "LITELLM_",
        "OPENAI_",
        "TRANSFORMERS_",
        "VLLM_",
    )
    for name in list(os.environ):
        upper = name.upper()
        if upper in _HUB_AMBIENT_STRIPPED or upper.startswith(prefixes):
            del os.environ[name]
    for key, value in _VLLM_ENV_PINS.items():
        os.environ[key] = value
    constants = sys.modules.get("huggingface_hub.constants")
    if constants is not None and not (
        getattr(constants, "HF_HUB_OFFLINE", None) is True
        and getattr(constants, "HF_HUB_DISABLE_TELEMETRY", None) is True
        and getattr(constants, "HF_HUB_DISABLE_IMPLICIT_TOKEN", None) is True
        and getattr(constants, "ENDPOINT", None) == "https://huggingface.co"
    ):
        raise StackUnavailableError("stack_config_unpinned")
    return kvcache_present


#: The admitted vLLM release (the from-source CPU window the R3
#: cycle-2 probes admitted). Compared on the release segment: the
#: installed distribution version carries a local suffix
#: (``0.33.0+cpu``) that ``vllm.__version__`` does not.
_VLLM_ADMITTED_RELEASE = "0.33.0"

#: SamplingParams fields the adapter reads back, in canonical
#: order: the Tier-A tuple's keys plus the request-carried fields.
_VLLM_SAMPLING_FIELDS = (
    "n",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repetition_penalty",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "detokenize",
    "skip_special_tokens",
    "logprobs",
    "max_tokens",
    "min_tokens",
    "stop",
    "stop_token_ids",
    "ignore_eos",
    "include_stop_str_in_output",
)

#: A8(iii) guard state: the effective-environment digest of the
#: first vLLM construction in this process, or None.
_VLLM_ENV_DIGEST: str | None = None


def _vllm_env_digest(kvcache_present: bool) -> str:
    """Digest of the effective vLLM environment: the nine pins as
    read back from ``os.environ``, plus the presence of the legacy
    ``VLLM_CPU_KVCACHE_SPACE`` variable (never a Tier-A input — the
    sizing kwarg is — but its presence changes engine behaviour, so
    it is part of the configuration identity)."""
    payload: dict[str, Any] = {key: os.environ.get(key) for key in _VLLM_ENV_PINS}
    payload["VLLM_CPU_KVCACHE_SPACE_present"] = kvcache_present
    return sha256_hex(canonical_json(payload).encode("utf-8"))


def _release_segment(version: str) -> str:
    return version.split("+", 1)[0]


def _read_declared_document(model_dir: Path, name: str) -> dict[str, Any] | None:
    """One declaration document as serving reads it, or None absent.

    BH26-16: serving (transformers ``GenerationConfig`` / config
    construction, and vLLM's engine) reads ``generation_config.json``
    and ``config.json`` last-duplicate-wins, so a strict-read
    failure must not silently drop the file from the EOS union or
    the context-window resolution -- the identity would omit an
    EOS the engine stops on. Strict first (bounded,
    duplicate-rejecting, finite-only, BH16-25); on failure fall
    back to a bounded tolerant plain-JSON reading, the loader's
    own. A present document neither reading can parse as an
    object fails closed: serving cannot construct from it either,
    and skipping it would shrink the declared identity silently.
    BH27-11 lead: the member discipline applies here too -- a
    symlinked config/generation_config is not followed, and a
    directory/FIFO/dangling form fails closed with the same
    fixed ``stack_checkpoint_unavailable`` instead of the
    manifest's ``missing_or_unsafe_asset`` taxonomy.
    """
    candidate = model_dir / name
    if not candidate.exists() and not candidate.is_symlink():
        return None
    from .backends import _member, _open_regular_read, _read_json

    try:
        member: Path | None = _member(model_dir, name)
    except StackUnavailableError:
        member = None
    payload: Any = None
    if member is not None:
        try:
            return _read_json(member)
        except (OSError, ValueError):
            pass
    if member is not None:
        try:
            fd = _open_regular_read(member)
            try:
                with os.fdopen(fd, "rb") as handle:
                    fd = -1  # ownership moved to the file object
                    content = handle.read(128 * 1024 * 1024 + 1)
            finally:
                if fd != -1:
                    os.close(fd)
            if len(content) > 128 * 1024 * 1024:
                raise StackUnavailableError("stack_checkpoint_unavailable")
            payload = json.loads(content.decode("utf-8"))
        except StackUnavailableError:
            raise
        except Exception:  # noqa: BLE001 -- fixed code, never raw parser text
            raise StackUnavailableError("stack_checkpoint_unavailable") from None
    if type(payload) is not dict:
        raise StackUnavailableError("stack_checkpoint_unavailable")
    return payload


def _read_declared_eos_ids(model_dir: Path) -> tuple[int, ...]:
    """The declared EOS union from ``generation_config.json`` and
    ``config.json`` (mirrors the llama rule: the union of what the
    checkpoint declares, from whichever file declares it)."""
    found: set[int] = set()
    for name in ("generation_config.json", "config.json"):
        payload = _read_declared_document(model_dir, name)
        if payload is None:
            continue
        raw = payload.get("eos_token_id")
        values = raw if type(raw) is list else [raw]
        for value in values:
            if type(value) is int and not isinstance(value, bool) and value >= 0:
                found.add(value)
    return tuple(sorted(found))


def _resolve_max_model_len(model_dir: Path, explicit: int | None) -> int:
    """Q-V3: the context window is the checkpoint's declared value
    (``max_position_embeddings`` / ``n_positions`` /
    ``model_max_length``), else the explicit caller value, else
    construction fails — never a silent default."""
    if explicit is not None:
        if type(explicit) is not int or isinstance(explicit, bool) or explicit <= 0:
            raise StackUnavailableError("stack_checkpoint_unavailable")
        return explicit
    # BH26-16: same last-wins reading as the EOS union -- a
    # duplicate ``max_position_embeddings`` resolves to the value
    # serving constructs, not to a silently dropped file.
    payload = _read_declared_document(model_dir, "config.json")
    if type(payload) is dict:
        for key in ("max_position_embeddings", "n_positions", "model_max_length"):
            value = payload.get(key)
            if type(value) is int and not isinstance(value, bool) and value > 0:
                return value
    raise StackUnavailableError("stack_checkpoint_unavailable")


def _reported_count(output: Any, name: str) -> int | None:
    """A non-negative int quantity the engine reported, or None
    (absent, mistyped, and negative reports are all unreported)."""
    value = getattr(output, name, None)
    if type(value) is int and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _failed_observation(detail: str) -> StackObservation:
    """A non-executed cell's observation in the failure vocabulary."""
    return StackObservation(
        returned_ids=None,
        finish_class="unclassified",
        stop_winner=None,
        cache_n_reported=None,
        tokens_cached_reported=None,
        tokens_evaluated_reported=None,
        returned_text_digest=None,
        server_detok_digest=None,
        config_echo_digest=None,
        detail=detail,
    )


class VllmOfflineBackend:
    """An :class:`ExecutionBackend` driving vLLM's offline engine.

    Construction validates the checkpoint directory locally (file
    manifest, declared EOS union, context-window resolution) and
    pins the Tier-A environment; :meth:`probe` imports the library,
    constructs the engine exactly once, and runs gates G1–G4 plus
    the abort conformance cell before freezing the identity.
    """

    def __init__(
        self,
        model_dir: Path,
        *,
        tokenizer: Any,
        max_model_len: int | None = None,
        kv_cache_memory_bytes: int,
        hardware_class: str = "cpu",
        abort_delay_s: float = 2.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        global _VLLM_ENV_DIGEST
        if hardware_class != "cpu":
            raise StackUnavailableError("stack_identity_unavailable")
        if (
            type(kv_cache_memory_bytes) is not int
            or isinstance(kv_cache_memory_bytes, bool)
            or kv_cache_memory_bytes <= 0
        ):
            raise StackUnavailableError("stack_checkpoint_unavailable")
        model_dir = Path(model_dir)
        if not model_dir.is_dir():
            raise StackUnavailableError("stack_checkpoint_unavailable")
        from .backends import _manifest

        # BH27-11 lead: a present tokenizer asset in directory/
        # FIFO/dangling-symlink form is not a regular file, so a
        # files-only census silently excluded it and construction
        # succeeded over a checkpoint the fingerprint (and the
        # engine) refuse. Census every present tokenizer asset
        # by name -- the fingerprint's own presence rule -- so
        # the manifest's member discipline refuses the unsafe
        # forms (wrapped as stack_checkpoint_unavailable below).
        # Absent assets stay absent: mocked-engine synthetic
        # directories without a tokenizer still construct.
        names = tuple(
            sorted(
                {entry.name for entry in model_dir.iterdir() if entry.is_file()}
                | {
                    name
                    for name in _TOKENIZER_ASSETS
                    if (model_dir / name).exists() or (model_dir / name).is_symlink()
                }
            )
        )
        if not names:
            raise StackUnavailableError("stack_checkpoint_unavailable")
        try:
            manifest = _manifest(model_dir, names)
        except (OSError, ValueError) as exc:
            raise StackUnavailableError("stack_checkpoint_unavailable") from exc
        # BH26 lead: the engine loads its own tokenizer from
        # ``model_dir``, so the backend itself re-guards dropout --
        # a library caller passing a clean tokenizer object with a
        # dropout checkpoint directory must not reach a stochastic
        # engine load just because it bypassed the CLI's
        # ``_load_hf_tokenizer``. Unservable document shapes stay
        # admission's refusal (``_load_hf_tokenizer``/doctor): the
        # backend also serves mocked-engine embeddings over
        # synthetic directories the engine never loads.
        from .doctor import (
            _refuse_empty_unk_role_combination,
            _refuse_oversize_declaration_documents,
            _refuse_stochastic_tokenizer,
        )

        _refuse_stochastic_tokenizer(model_dir)
        # BH29-11: the engine loads its own tokenizer, and the
        # empty-unk role combination recurses in that load; the
        # backend re-guards it like dropout above.
        _refuse_empty_unk_role_combination(model_dir)
        # BH28-4: the same re-guard covers oversize declaration
        # documents and chat templates, which constructed here
        # while the primary loader refused them.
        _refuse_oversize_declaration_documents(model_dir)
        declared_eos_ids = _read_declared_eos_ids(model_dir)
        if not declared_eos_ids:
            raise StackUnavailableError("stack_checkpoint_unavailable")
        resolved_max_model_len = _resolve_max_model_len(model_dir, max_model_len)
        # Pin the environment before anything can import vllm, then
        # apply the A8(iii) guard on the read-back digest.
        digest = _vllm_env_digest(_pin_vllm_environment())
        if _VLLM_ENV_DIGEST is not None and digest != _VLLM_ENV_DIGEST:
            raise StackUnavailableError("stack_config_unpinned")
        _VLLM_ENV_DIGEST = digest
        self._model_dir = model_dir
        self._tokenizer = tokenizer
        self._manifest = manifest
        self._checkpoint_digest = sha256_hex(canonical_json(manifest).encode("utf-8"))
        self._checkpoint_bytes = sum(int(entry["bytes"]) for entry in manifest)
        self._declared_eos_ids = declared_eos_ids
        self._max_model_len = resolved_max_model_len
        self._kv_cache_memory_bytes = kv_cache_memory_bytes
        self._abort_delay_s = abort_delay_s
        self._sleep = sleep
        self._llm: Any = None
        self._engine_tokenizer: Any = None
        self._identity: StackIdentity | None = None
        self._capabilities: StackCapabilities | None = None
        self.identity: StackIdentity | None = None
        self._probe_lock = threading.Lock()

    # -- probe (G1–G4 + the abort cell) ------------------------------------

    def probe(self) -> StackIdentity:
        """Construct the engine once and share its completed identity.

        Returns
        -------
        StackIdentity
            The identity retained for the constructed engine. Later successful probes use the
            same identity.

        Raises
        ------
        ValueError
            The engine cannot be constructed or an admission check fails.
        """
        with self._probe_lock:
            if self._identity is None:
                return self._probe_once()
            return self._identity

    def _probe_once(self) -> StackIdentity:
        try:
            import vllm
        except Exception as exc:
            raise StackUnavailableError("stack_unavailable") from exc
        import importlib.metadata

        try:
            meta_version = importlib.metadata.version("vllm")
            torch_version = importlib.metadata.version("torch")
            transformers_version = importlib.metadata.version("transformers")
        except Exception as exc:
            raise StackUnavailableError("stack_identity_unavailable") from exc
        lib_version = str(getattr(vllm, "__version__", ""))
        # G1: the admitted window, cross-checked between the
        # distribution metadata and the library's own version.
        if _release_segment(meta_version) != _VLLM_ADMITTED_RELEASE or _release_segment(
            lib_version
        ) != _release_segment(meta_version):
            raise StackUnavailableError("stack_identity_unavailable")
        try:
            from vllm.platforms import current_platform

            device_type = getattr(current_platform, "device_type", None)
            platform_class = type(current_platform).__name__
        except Exception as exc:
            raise StackUnavailableError("stack_identity_unavailable") from exc
        if type(device_type) is not str or device_type != "cpu" or platform_class != "CpuPlatform":
            raise StackUnavailableError("stack_identity_unavailable")
        try:
            llm = vllm.LLM(
                model=str(self._model_dir),
                enforce_eager=True,
                seed=0,
                max_num_seqs=1,
                max_model_len=self._max_model_len,
                enable_prefix_caching=True,
                tensor_parallel_size=1,
                kv_cache_memory_bytes=self._kv_cache_memory_bytes,
            )
        except Exception as exc:
            raise StackUnavailableError("stack_unavailable") from exc
        engine = self._read_engine_config(llm)
        env_readback = {key: os.environ.get(key) for key in _VLLM_ENV_PINS}
        if env_readback != dict(_VLLM_ENV_PINS):
            raise StackUnavailableError("stack_config_unpinned")
        default_params_digest = self._default_params_digest(llm)
        detokenizer_variant = self._detokenizer_variant(llm)
        sentinel_ids = self._encode_sentinel()
        self._gate_g3_exact_ids(llm, vllm, sentinel_ids)
        self._gate_g4_tokenizer(llm, sentinel_ids)
        abort_probe = self._run_abort_probe(llm, sentinel_ids)
        config: dict[str, Any] = {
            "protocol": PROTOCOL_VERSION,
            "stack": VLLM_STACK,
            "vllm_version": meta_version,
            "torch_version": torch_version,
            "transformers_version": transformers_version,
            "vllm_module_digest": sha256_hex(
                os.path.abspath(str(getattr(vllm, "__file__", ""))).encode("utf-8")
            ),
            "platform": {"device_type": device_type, "platform_class": platform_class},
            "env": env_readback,
            "engine": engine,
            "default_sampling_params_digest": default_params_digest,
            "detokenizer_variant": detokenizer_variant,
            "declared_eos_ids": list(self._declared_eos_ids),
            "tier_a_vllm": tier_a_sampling_params_vllm(_PROBE_SEED),
            "abort_probe": abort_probe,
        }
        identity = StackIdentity(
            stack=VLLM_STACK,
            stack_version=meta_version,
            checkpoint_digest=self._checkpoint_digest,
            checkpoint_bytes=self._checkpoint_bytes,
            tokenizer_fingerprint=_tokenizer_fingerprint(self._model_dir),
            hardware_class=device_type,
            declared_eos_ids=self._declared_eos_ids,
            config=config,
            config_fingerprint=config_fingerprint_for(config),
        )
        capabilities = StackCapabilities(
            raw_token_ids=True,
            stop_token_ids=True,
            cached_token_reporting=True,
            token_id_echo=True,
            prompt_echo=True,
            min_tokens=True,
            include_stop_str_in_output=True,
        )
        self._llm = llm
        self._capabilities = capabilities
        self.identity = identity
        self._identity = identity
        return identity

    def _read_engine_config(self, llm: Any) -> dict[str, Any]:
        """G2: the engine block, read back from the constructed
        engine's own config — never the constructor arguments."""
        try:
            vllm_config = llm.llm_engine.vllm_config
            model_config = vllm_config.model_config
            cache_config = vllm_config.cache_config
            max_model_len = model_config.max_model_len
            dtype_resolved = str(model_config.dtype).removeprefix("torch.")
            block_size = cache_config.block_size
            num_gpu_blocks = cache_config.num_gpu_blocks
            kv_bytes = cache_config.kv_cache_memory_bytes
        except Exception as exc:
            raise StackUnavailableError("stack_config_unpinned") from exc
        if (
            type(max_model_len) is not int
            or max_model_len != self._max_model_len
            or not dtype_resolved
            or type(block_size) is not int
            or block_size <= 0
            or type(num_gpu_blocks) is not int
            or num_gpu_blocks <= 0
            or type(kv_bytes) is not int
            or kv_bytes <= 0
        ):
            raise StackUnavailableError("stack_config_unpinned")
        return {
            "checkpoint_digest": self._checkpoint_digest,
            "seed": 0,
            "enforce_eager": True,
            "max_num_seqs": 1,
            "max_model_len": max_model_len,
            "enable_prefix_caching": True,
            "dtype_resolved": dtype_resolved,
            "kv_cache_memory_bytes": kv_bytes,
            "kv_cache_sizing_input": {"kwarg_bytes": self._kv_cache_memory_bytes},
            "block_size": block_size,
            "num_gpu_blocks": num_gpu_blocks,
        }

    def _default_params_digest(self, llm: Any) -> str:
        """G2: digest of the engine's default sampling params, read
        back field by field (the library defaults are the trap —
        temperature 1.0 and max_tokens 16 ride along unless every
        request pins its own tuple, which Tier-A does)."""
        try:
            defaults = llm.get_default_sampling_params()
            fields = {name: getattr(defaults, name) for name in _VLLM_SAMPLING_FIELDS}
            return sha256_hex(canonical_json(fields).encode("utf-8"))
        except Exception as exc:
            raise StackUnavailableError("stack_config_unpinned") from exc

    def _detokenizer_variant(self, llm: Any) -> str:
        """The engine's detokenizer class name, decided by the
        engine's own factory predicate on its own tokenizer."""
        try:
            from vllm.v1.engine.detokenizer import uses_fast_detokenizer

            tokenizer = llm.llm_engine.output_processor.tokenizer
            if uses_fast_detokenizer(tokenizer):
                return "FastIncrementalDetokenizer"
            return "SlowIncrementalDetokenizer"
        except Exception as exc:
            raise StackUnavailableError("stack_config_unpinned") from exc

    def _encode_sentinel(self) -> tuple[int, ...]:
        try:
            ids = tuple(int(token) for token in self._tokenizer.encode(SENTINEL_TEXT))
        except BaseException as exc:  # noqa: BLE001 -- BH25-18 panic boundary
            # A TemplateProcessing post-processor naming a special
            # token absent from its map loads fine but panics on
            # every default encode; PanicException is a
            # BaseException and escaped ``except Exception`` raw,
            # after the engine had started. Operator interrupts
            # pass through.
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            raise StackUnavailableError("stack_identity_unavailable") from (
                exc if isinstance(exc, Exception) else None
            )
        if len(ids) < 2:
            raise StackUnavailableError("stack_identity_unavailable")
        return ids

    def _gate_g3_exact_ids(self, llm: Any, vllm_module: Any, sentinel_ids: tuple[int, ...]) -> None:
        """G3 (exact-ids form): the engine echoes the prompt token
        ids verbatim on the sentinel — the inverse of the llama
        arm's text-form echo."""
        params = self._build_sampling_params(
            vllm_module=vllm_module,
            request=StackRequest(
                prompt_ids=sentinel_ids,
                max_new_tokens=_PROBE_MAX_NEW_TOKENS,
                seed=_PROBE_SEED,
            ),
        )
        if params is None:
            raise StackUnavailableError("stack_config_unpinned")
        try:
            outputs = llm.generate(
                [self._tokens_prompt(vllm_module, sentinel_ids, None)],
                params,
                use_tqdm=False,
            )
            echoed = list(outputs[0].prompt_token_ids)
        except Exception as exc:
            raise StackUnavailableError("stack_identity_unavailable") from exc
        if echoed != list(sentinel_ids):
            raise StackUnavailableError("stack_identity_unavailable")

    def _gate_g4_tokenizer(self, llm: Any, sentinel_ids: tuple[int, ...]) -> None:
        """G4: the engine tokenizer and the lab tokenizer agree on
        the sentinel, in both directions."""
        try:
            engine_tokenizer = llm.get_tokenizer()
            engine_ids = tuple(int(token) for token in engine_tokenizer.encode(SENTINEL_TEXT))
            engine_text = engine_tokenizer.decode(list(sentinel_ids))
            local_text = self._tokenizer.decode(list(sentinel_ids))
        except BaseException as exc:  # noqa: BLE001 -- BH25-18 panic boundary
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            raise StackUnavailableError("stack_identity_unavailable") from (
                exc if isinstance(exc, Exception) else None
            )
        if (
            engine_ids != sentinel_ids
            or engine_text != SENTINEL_TEXT
            or local_text != SENTINEL_TEXT
        ):
            raise StackUnavailableError("stack_identity_unavailable")
        self._engine_tokenizer = engine_tokenizer

    def _run_abort_probe(self, llm: Any, sentinel_ids: tuple[int, ...]) -> dict[str, Any]:
        """The abort conformance cell (Step 4): enqueue the sentinel
        at max_tokens=256, wait on the generate-family channel in a
        daemon thread, abort at the injected delay, and read the
        terminal from the returned outputs. The outcome degrades
        the claim, never the probe: any failure records
        ``terminal_observed: false``."""
        outcome: dict[str, Any] = {
            "surface": "llm_engine.abort_request",
            "terminal_channel": "generate_family",
            "terminal_observed": False,
            "finish_reason": None,
            "returned_tokens": None,
            "elapsed_s": 0.0,
        }
        started = time.monotonic()
        probe_error: list[Exception] = []
        try:
            import vllm

            params = vllm.SamplingParams(
                temperature=0.0,
                top_p=1.0,
                top_k=0,
                seed=_PROBE_SEED,
                max_tokens=256,
                n=1,
            )
            rids = llm.enqueue([vllm.TokensPrompt(prompt_token_ids=list(sentinel_ids))], params)
            holder: dict[str, Any] = {}

            def _wait() -> None:
                try:
                    holder["outs"] = llm.wait_for_completion(use_tqdm=False)
                except Exception:  # noqa: BLE001 -- a failed wait is a failed cell, recorded as no terminal
                    holder["outs"] = None

            thread = threading.Thread(target=_wait, daemon=True)
            thread.start()
            self._sleep(self._abort_delay_s)
            llm.llm_engine.abort_request(rids)
            thread.join(timeout=120)
            outs = holder.get("outs") or []
            match = next(
                (out for out in outs if getattr(out, "request_id", None) == rids[0]),
                None,
            )
            if match is not None and getattr(match, "finished", False) and match.outputs:
                completion = match.outputs[0]
                if completion.finish_reason == "abort":
                    # The three fields are set atomically, after
                    # the stream length is read: a terminal whose
                    # token ids cannot be sized was not observed
                    # in the record's sense, and the degrade-softly
                    # handler above must find the outcome still
                    # unobserved (BH14-5).
                    returned_tokens = len(completion.token_ids)
                    outcome["terminal_observed"] = True
                    outcome["finish_reason"] = "abort"
                    outcome["returned_tokens"] = returned_tokens
        except Exception as exc:  # noqa: BLE001 -- the cell degrades the claim, never the probe
            probe_error.append(exc)
        outcome["elapsed_s"] = round(time.monotonic() - started, 3)
        return outcome

    # -- execution ----------------------------------------------------------

    @property
    def capabilities(self) -> StackCapabilities:
        """Read the capability flags from the admitted engine.

        Returns
        -------
        StackCapabilities
            Flags measured by the last successful probe.

        Raises
        ------
        ValueError
            A successful probe has yet to publish the capability flags.
        """
        if self._capabilities is None:
            raise StackUnavailableError("stack_identity_unavailable")
        return self._capabilities

    def _tokens_prompt(
        self, vllm_module: Any, prompt_ids: Iterable[int], cache_salt: str | None
    ) -> Any:
        return vllm_module.TokensPrompt(prompt_token_ids=list(prompt_ids), cache_salt=cache_salt)

    def _build_sampling_params(
        self,
        *,
        vllm_module: Any,
        request: StackRequest,
        skip_special_tokens: bool = True,
    ) -> Any:
        """Construct the request's ``SamplingParams`` from the
        Tier-A tuple + request fields and verify the constructed
        object's post-normalization fields against the canonical
        expectation. Returns the params, or None when a field
        cannot be made canonical (the caller records
        ``stack_config_unpinned``)."""
        expected: dict[str, Any] = dict(tier_a_sampling_params_vllm(request.seed))
        expected.update(
            {
                "max_tokens": request.max_new_tokens,
                "min_tokens": request.min_tokens,
                "stop": list(request.stop_texts),
                "stop_token_ids": list(request.stop_token_ids),
                "ignore_eos": request.ignore_eos,
                "include_stop_str_in_output": request.include_stop_str_in_output,
                "skip_special_tokens": skip_special_tokens,
            }
        )
        try:
            params = vllm_module.SamplingParams(**expected)
            for name in _VLLM_SAMPLING_FIELDS:
                if getattr(params, name) != expected[name]:
                    return None
        except Exception:  # noqa: BLE001 -- an unverifiable params object is unpinned by definition
            return None
        return params

    def _params_echo_digest(self, request: StackRequest) -> str:
        """The record's config-echo substitute on this arm: the
        digest of the verified pre-submission expectation (G2 +
        per-request verification stand in for a per-response echo,
        which an in-process engine does not produce)."""
        expected: dict[str, Any] = dict(tier_a_sampling_params_vllm(request.seed))
        expected.update(
            {
                "max_tokens": request.max_new_tokens,
                "min_tokens": request.min_tokens,
                "stop": list(request.stop_texts),
                "stop_token_ids": list(request.stop_token_ids),
                "ignore_eos": request.ignore_eos,
                "include_stop_str_in_output": request.include_stop_str_in_output,
                "skip_special_tokens": True,
            }
        )
        return sha256_hex(canonical_json(expected).encode("utf-8"))

    def execute(
        self, request: StackRequest, *, cancel: threading.Event | None = None
    ) -> StackObservation:
        """Execute a raw-token request in the admitted offline vLLM engine.

        Parameters
        ----------
        request
            Pinned prompt, sampler, stop conditions, and cache settings.
        cancel
            Optional event checked at synchronous engine boundaries.

        Returns
        -------
        StackObservation
            Classified continuation or fixed failure detail. A special-token
            stream may add a paired detokenization digest.

        Raises
        ------
        ValueError
            The stack has no verified identity or initialized engine.
        ExecutionCancelled
            Cancellation interrupted the request or its paired measurement.
        """
        if self.identity is None or self._llm is None:
            raise StackUnavailableError("stack_identity_unavailable")
        if cancel is not None and cancel.is_set():
            raise ExecutionCancelled
        import vllm

        params = self._build_sampling_params(vllm_module=vllm, request=request)
        if params is None:
            return _failed_observation("stack_config_unpinned")
        echo_digest = self._params_echo_digest(request)
        prompt = self._tokens_prompt(vllm, request.prompt_ids, request.cache_salt)
        try:
            outputs = self._generate_offline(prompt, params, cancel=cancel)
        except ExecutionCancelled:
            raise
        except Exception:  # noqa: BLE001 -- engine failure is an observation, never a raw traceback in a record
            return _failed_observation("stack_execution_failed")
        observation = self._classify(request, outputs, echo_digest)
        if observation is None:
            return _failed_observation("stack_response_unclassified")
        if observation.returned_ids is not None and self._stream_has_special(
            observation.returned_ids
        ):
            paired = self._paired_no_special_digest(request, cancel=cancel)
            if paired is not None:
                observation = StackObservation(
                    returned_ids=observation.returned_ids,
                    finish_class=observation.finish_class,
                    stop_winner=observation.stop_winner,
                    cache_n_reported=observation.cache_n_reported,
                    tokens_cached_reported=observation.tokens_cached_reported,
                    tokens_evaluated_reported=observation.tokens_evaluated_reported,
                    returned_text_digest=observation.returned_text_digest,
                    server_detok_digest=observation.server_detok_digest,
                    config_echo_digest=observation.config_echo_digest,
                    detail=observation.detail,
                    cache_creation_tokens_reported=observation.cache_creation_tokens_reported,
                    returned_text_digest_no_special=paired,
                )
        return observation

    def _stream_has_special(self, ids: tuple[int, ...]) -> bool:
        """The paired-arm trigger: the stream holds a special token
        (the engine tokenizer's special set; the declared EOS ids
        when the set cannot be read). A member that is not an exact
        int makes the set unreadable as ids — a tokenizer that
        confuses ``all_special_tokens`` with ``all_special_ids``
        must degrade this auxiliary check to the declared-EOS
        fallback, never raise out of ``execute`` (BH14-1)."""
        special: Any = None
        if self._engine_tokenizer is not None:
            special = getattr(self._engine_tokenizer, "all_special_ids", None)
        special_ids = (
            set(special)
            if type(special) is list and special and all(type(token) is int for token in special)
            else set(self._declared_eos_ids)
        )
        return any(token in special_ids for token in ids)

    def _generate_offline(self, prompt: Any, params: Any, *, cancel: threading.Event | None) -> Any:
        """Honor the owner event at the synchronous engine boundary."""
        if cancel is not None and cancel.is_set():
            raise ExecutionCancelled
        try:
            outputs = self._llm.generate([prompt], params, use_tqdm=False)
        except Exception:
            if cancel is not None and cancel.is_set():
                raise ExecutionCancelled from None
            raise
        if cancel is not None and cancel.is_set():
            raise ExecutionCancelled
        return outputs

    def _paired_no_special_digest(
        self, request: StackRequest, *, cancel: threading.Event | None = None
    ) -> str | None:
        """The same request with ``skip_special_tokens=False``: the
        text the primary arm's pinned detokenization suppressed."""
        import vllm

        params = self._build_sampling_params(
            vllm_module=vllm, request=request, skip_special_tokens=False
        )
        if params is None:
            return None
        prompt = self._tokens_prompt(vllm, request.prompt_ids, request.cache_salt)
        try:
            outputs = self._generate_offline(prompt, params, cancel=cancel)
            text = outputs[0].outputs[0].text
        except ExecutionCancelled:
            raise
        except Exception:  # noqa: BLE001 -- the paired arm is auxiliary; its failure leaves the field unmeasured
            return None
        if type(text) is not str:
            return None
        return _text_digest(text)

    def _classify(
        self, request: StackRequest, outputs: Any, echo_digest: str
    ) -> StackObservation | None:
        """One generate-family output → an observation (Q-V5 winner
        rules; the frozen finish-class vocabulary; no overshoot
        allowance on this arm). None means unclassifiable."""
        try:
            output = outputs[0]
            completion = output.outputs[0]
            raw_ids = completion.token_ids
            finish_reason = completion.finish_reason
            finished = output.finished
        except Exception:  # noqa: BLE001 -- a malformed output object is unclassifiable, not a crash
            return None
        if not finished or finish_reason is None:
            return None
        if finish_reason not in FINISH_CLASSES:
            return None
        if finish_reason == "error":
            return _failed_observation("stack_execution_failed")
        if type(raw_ids) not in (list, tuple) or any(
            type(token) is not int or isinstance(token, bool) or token < 0 for token in raw_ids
        ):
            return _failed_observation("stack_response_invalid")
        ids = tuple(int(token) for token in raw_ids)
        if len(ids) > request.max_new_tokens:
            return _failed_observation("stack_response_invalid")
        text = completion.text
        if type(text) is not str:
            return _failed_observation("stack_response_invalid")
        winner: dict[str, Any] | None = None
        if finish_reason == "stop":
            stop_reason = completion.stop_reason
            if type(stop_reason) is str:
                if stop_reason not in request.stop_texts:
                    return _failed_observation("stack_response_invalid")
                winner = {
                    "kind": "stop_text",
                    "index": request.stop_texts.index(stop_reason),
                    "digest": _text_digest(stop_reason),
                }
            elif type(stop_reason) is int and not isinstance(stop_reason, bool):
                winner = {"kind": "stop_token", "id": stop_reason}
            elif stop_reason is None:
                if ids and ids[-1] in self._declared_eos_ids:
                    winner = {"kind": "eos", "id": ids[-1]}
            else:
                return _failed_observation("stack_response_invalid")
        server_detok_digest: str | None = None
        if self._engine_tokenizer is not None:
            try:
                server_detok_digest = _text_digest(
                    self._engine_tokenizer.decode(list(ids), skip_special_tokens=False)
                )
            except Exception:  # noqa: BLE001 -- an undecodable stream leaves the cross-check unobservable
                server_detok_digest = None
        return StackObservation(
            returned_ids=ids,
            finish_class=finish_reason,
            stop_winner=winner,
            cache_n_reported=None,
            tokens_cached_reported=_reported_count(output, "num_cached_tokens"),
            tokens_evaluated_reported=None,
            returned_text_digest=_text_digest(text),
            server_detok_digest=server_detok_digest,
            config_echo_digest=echo_digest,
            detail="",
            cache_creation_tokens_reported=_reported_count(output, "num_cache_creation_tokens"),
        )

    # -- Step 5 seams ---------------------------------------------------------

    def reset_cache(self) -> bool:
        """Erase the engine's prefix cache (P-2: the engine reports
        success with True; anything else is a failed reset).

        Returns
        -------
        bool
            Whether the engine explicitly acknowledged a successful reset.
        """
        if self._llm is None:
            return False
        try:
            return self._llm.reset_prefix_cache() is True
        except Exception:  # noqa: BLE001 -- a failed reset reports False; the cache driver decides the consequence
            return False

    def verify_identity(self) -> bool:
        """Re-read the engine config and compare the identity-bearing
        fields (there is no /props on this arm).

        Returns
        -------
        bool
            Whether an admitted engine is active and its configuration still matches.
        """
        if self._llm is None or self._identity is None:
            return False
        try:
            engine = self._read_engine_config(self._llm)
        except ValueError:
            return False
        return bool(engine == self._identity.config["engine"])


# ---------------------------------------------------------------------------
# The mirror predictor (§5.5) and the execution record (§6.3)
#
# The predictor derives, from the returned ids alone, the firing
# step and winner the stack *should* have reported under the
# producing stack's stop model (see predict_stop_outcome: the
# generic scan for llama-shaped stacks, the executed vLLM model
# for the vllm stack). The earliest completion wins. Two candidate
# kinds completing at the same step are a documented tie: the step
# is certain, the winner is the tied set.
# ---------------------------------------------------------------------------


def _vllm_stop_text_steps(
    *,
    decode: Callable[[tuple[int, ...]], str],
    returned_ids: tuple[int, ...],
    stop_texts: tuple[str, ...],
    min_tokens: int,
) -> dict[int, tuple[int, str | None]]:
    """Per-stop (firing step, stripped text) under vLLM's
    detokenizer stop model.

    The firing rule is the lab's own executed port of the engine's
    ``check_stop_strings`` (:func:`backends.emulate_vllm_holdback`):
    checks run only once the step exceeds ``min_tokens``, and the
    search window covers only the tail, so a stop fully completed
    during the gated period is never refound (R3 cycle-2 S52b/S52d;
    W6 PF-2 confirmed the rule at the exact gate-crossing step).
    Reusing the port — never a second model of it — is what makes a
    producer/predictor divergence a finding about the engine, not
    about two disagreeing reimplementations. The stripped text is
    the port's own truncation at the *firing* occurrence: a stop
    that completed during the gate and again at firing is stripped
    at the second occurrence, exactly as the engine returns it
    (BH14-2).
    """
    from .backends import emulate_vllm_holdback

    class _DecodeShim:
        """Adapt the predictor's decode callable to the port's
        ``core.Backend`` decode surface."""

        def decode(self, ids: tuple[int, ...]) -> str:
            return decode(tuple(ids))

    shim = _DecodeShim()
    steps: dict[int, tuple[int, str | None]] = {}
    for index, text in enumerate(stop_texts):
        outcome = emulate_vllm_holdback(
            shim,  # type: ignore[arg-type]
            returned_ids,
            text,
            min_tokens=min_tokens,
        )
        if outcome.available and outcome.fired:
            steps[index] = (len(outcome.truncated_ids), outcome.returned_text)
    return steps


def predict_stop_outcome(
    *,
    decode: Callable[[tuple[int, ...]], str],
    returned_ids: tuple[int, ...],
    stop_texts: tuple[str, ...],
    eos_id: int | None,
    ignore_eos: bool = False,
    min_tokens: int = 0,
    stop_token_ids: tuple[int, ...] = (),
    stop_model: str = "generic",
) -> dict[str, Any]:
    """Predict the stop disposition from a recorded output stream.

    Parameters
    ----------
    decode : Callable[[tuple[int, ...]], str]
        Tokenizer callback decoding output prefixes with the producing
        backend’s token semantics.
    returned_ids : tuple[int, ...]
        Raw output IDs recorded by the producing stack.
    stop_texts : tuple[str, ...]
        Ordered nonempty stop strings configured for the request.
    eos_id : int | None
        Declared end-of-sequence ID when one is available.
    ignore_eos : bool
        Whether the request ignores the configured end-of-sequence token.
    min_tokens : int
        Minimum generated-token threshold of the vLLM policy.
    stop_token_ids : tuple[int, ...]
        Additional explicit token-ID stops of the vLLM policy.
    stop_model : str
        Producing policy, ``generic`` for the llama.cpp model or ``vllm``
        for the vLLM replay.

    Returns
    -------
    dict[str, Any]
        First predicted stop, firing step and associated text or token
        attribution when available. Policy-specific gating and priority
        determine which stop wins.
    """
    # Stop texts are strings (S4-2): the same invalid_stop_texts code
    # the CLI validator (diffbackends._checked_stop_texts) raises. A
    # bytes/int member previously died as a raw TypeError inside the
    # containment scan, after the caller's decode work had run.
    if any(type(text) is not str for text in stop_texts):
        raise InvalidInputError("invalid_stop_texts")
    if stop_model not in ("generic", "vllm"):
        raise InvalidInputError("invalid_stop_model")
    if stop_model == "vllm":
        if type(min_tokens) is not int or isinstance(min_tokens, bool) or min_tokens < 0:
            raise InvalidInputError("stack_request_invalid")
        stop_token_ids = _checked_token_ids(stop_token_ids, "stack_request_invalid")
    prefixes: list[str] = []
    for step in range(1, len(returned_ids) + 1):
        prefixes.append(decode(returned_ids[:step]))
    full_text = prefixes[-1] if prefixes else decode(())
    token_winner: dict[str, Any] | None = None
    token_step: int | None = None
    stripped_text_by_index: dict[int, str | None] = {}
    if stop_model == "vllm":
        outcomes = _vllm_stop_text_steps(
            decode=decode,
            returned_ids=returned_ids,
            stop_texts=stop_texts,
            min_tokens=min_tokens,
        )
        stop_steps = {index: step for index, (step, _text) in outcomes.items()}
        stripped_text_by_index = {index: text for index, (_step, text) in outcomes.items()}
        for position, token in enumerate(returned_ids):
            step = position + 1
            if step > min_tokens and token in stop_token_ids:
                token_step = step
                token_winner = {"kind": "stop_token", "id": token}
                break
        eos_step = None
        if eos_id is not None and not ignore_eos:
            for position, token in enumerate(returned_ids):
                if token == eos_id and position + 1 > min_tokens:
                    eos_step = position + 1
                    break
    else:
        stop_steps = {}
        for index, text in enumerate(stop_texts):
            for step, prefix in enumerate(prefixes, start=1):
                if text in prefix:
                    stop_steps[index] = step
                    break
        eos_step = None
        if eos_id is not None and not ignore_eos:
            for position, token in enumerate(returned_ids):
                if token == eos_id:
                    eos_step = position + 1
                    break
    candidates: list[tuple[int, int, dict[str, Any]]] = []
    for index, step in stop_steps.items():
        candidates.append((step, 0, {"kind": "stop_text", "index": index}))
    if token_winner is not None and token_step is not None:
        candidates.append((token_step, 1, token_winner))
    if eos_step is not None:
        candidates.append((eos_step, 2, {"kind": "eos", "id": eos_id}))
    firing_step: int | None = None
    winner: dict[str, Any] | None = None
    tie = False
    if candidates:
        candidates.sort(key=lambda item: (item[0], item[1]))
        firing_step = candidates[0][0]
        winner = candidates[0][2]
        tie = len(candidates) > 1 and candidates[1][0] == firing_step
    stripped_digest: str | None = None
    predicted_disposition: str | None = None
    if winner is not None and winner["kind"] == "stop_text":
        winner_index = int(winner["index"])
        stop_text = stop_texts[winner_index]
        if stop_model == "vllm":
            # The engine truncates at the firing occurrence, which
            # the port already computed; the first occurrence in
            # the text is a different, shorter prefix whenever the
            # stop also completed during the min_tokens gate.
            stripped_text = stripped_text_by_index.get(winner_index)
            if stripped_text is not None:
                stripped_digest = _text_digest(stripped_text)
        else:
            start = full_text.find(stop_text)
            if start >= 0:
                stripped_digest = _text_digest(full_text[:start])
        predicted_disposition = "stripped"
    return {
        "predicted_firing_step": firing_step,
        "predicted_winner": winner,
        "stop_steps": {str(index): step for index, step in stop_steps.items()},
        "precedence_tie": tie,
        "local_text_digest": _text_digest(full_text),
        "stripped_text_digest": stripped_digest,
        "predicted_disposition": predicted_disposition,
    }


def _observed_disposition(
    *,
    observation: StackObservation,
    prediction: Mapping[str, Any],
) -> str | None:
    """Disposition from the digest triple (§5.1): kept / stripped /
    unobservable, computed without ever holding raw text."""
    if observation.stop_winner is None or observation.stop_winner.get("kind") != "stop_text":
        return None
    stack_digest = observation.returned_text_digest
    if stack_digest is None:
        return "unobservable"
    if stack_digest == prediction["local_text_digest"]:
        return "kept"
    stripped = prediction["stripped_text_digest"]
    if stripped is not None and stack_digest == stripped:
        return "stripped"
    return "unobservable"


def _fidelity_verdict(
    *,
    request: StackRequest,
    observation: StackObservation,
    prediction: Mapping[str, Any],
    declared_eos_ids: tuple[int, ...],
) -> tuple[str, str | None, str, str | None]:
    """(verdict, divergence_class, divergence_detail, cell_detail).

    The comparison of one measured cell against the predictor, in
    the divergence-class vocabulary the lab already ships
    (:mod:`model_protocol_lab.diffbackends`).
    """
    if observation.detail == CAPABILITY_ABSENT:
        return "capability_absent", None, "", CAPABILITY_ABSENT
    if observation.detail in (
        "stack_response_invalid",
        "stack_response_unclassified",
        "config_echo_mismatch",
        "stack_execution_failed",
    ):
        return "unobservable", None, observation.detail, observation.detail
    if (
        observation.server_detok_digest is not None
        and observation.server_detok_digest != prediction["local_text_digest"]
    ):
        # A7: the stack's own detokenizer disagrees with the
        # predictor's — an instrument-side finding, aggregated in
        # its own row, never as a vendor divergence.
        return (
            "predictor_detokenization_mismatch",
            None,
            "predictor_detokenization_mismatch",
            "predictor_detokenization_mismatch",
        )
    winner = observation.stop_winner
    if (
        winner is not None
        and winner.get("kind") == "eos"
        and winner.get("id") not in declared_eos_ids
    ):
        # A11: EOS attribution binds the GGUF-declared ids.
        return "diverge", None, "eos_attribution_mismatch", "eos_attribution_mismatch"
    predicted_winner = prediction["predicted_winner"]
    predicted_step = prediction["predicted_firing_step"]
    observed_fired = winner is not None
    observed_step = len(observation.returned_ids or ())
    if observation.finish_class == "none":
        return "unobservable", None, "stack_response_unfinished", ""
    if not observed_fired and predicted_winner is not None:
        return "diverge", "MISSING_STOP_AT_CAP", "predicted firing never observed", ""
    if observed_fired and predicted_winner is None:
        return "diverge", "SPURIOUS_STOP", "stack fired with no predicted completion", ""
    if predicted_winner is not None and winner is not None:
        if predicted_step is None:
            return "unobservable", None, "predictor_step_missing", ""
        if predicted_step != observed_step:
            return (
                "diverge",
                "FIRING_STEP_DIFFERS",
                f"predicted step {predicted_step}, observed step {observed_step}",
                "",
            )
        predicted_kind = predicted_winner["kind"]
        observed_kind = winner["kind"]
        if predicted_kind != observed_kind:
            if prediction["precedence_tie"]:
                tied = {"stop_text", "stop_token", "eos"}
                if observed_kind in tied:
                    return "agree", None, "", ""
            if observed_kind == "eos":
                return "diverge", "EOS_OVER_STR_PRECEDENCE", "eos won over a stop text", ""
            return "diverge", "STR_OVER_EOS_PRECEDENCE", "stop text won over eos", ""
        if observed_kind == "stop_token":
            if winner.get("id") != predicted_winner.get("id"):
                # The stream at the firing step holds exactly one
                # token; a different winning id is a different
                # firing event, not a tie resolution.
                return (
                    "diverge",
                    "FIRING_STEP_DIFFERS",
                    "stack's stop token differs from the stream at the firing step",
                    "",
                )
            return "agree", None, "", ""
        if observed_kind == "stop_text":
            stack_index = winner.get("index")
            if stack_index is not None and stack_index != predicted_winner["index"]:
                stack_step = prediction["stop_steps"].get(str(stack_index))
                if stack_step is not None and int(stack_step) != observed_step:
                    return (
                        "diverge",
                        "FIRING_STEP_DIFFERS",
                        "stack's stop completes at a different step",
                        "",
                    )
                # Same step, different list order: a tie the stack
                # resolved the other way — the firing event agrees.
                return "agree", None, "", ""
            disposition = _observed_disposition(observation=observation, prediction=prediction)
            if disposition == "kept":
                return "diverge", "KEPT_VS_STRIPPED", "stack kept the stop text", ""
            if disposition == "unobservable":
                return "unobservable", None, "disposition_unobservable", ""
    return "agree", None, "", ""


def build_execution_record(
    *,
    request: StackRequest,
    observation: StackObservation,
    prediction: Mapping[str, Any],
    identity: StackIdentity,
    candidate: str,
    fixture: str,
    cache_position: str,
) -> dict[str, Any]:
    """Bind the serving request, observation and predicted stop into one record.

    Parameters
    ----------
    request : StackRequest
        Exact planned prompt IDs, sampling configuration and stop policy.
    observation : StackObservation
        Recorded status, raw output IDs, response text and available
        counters.
    prediction : Mapping[str, Any]
        Stop outcome independently derived from the recorded IDs.
    identity : StackIdentity
        Verified stack, checkpoint and request-policy identity.
    candidate : str
        Candidate or probe identifier attached to the record.
    fixture : str
        Fixture identifier attached to the record.
    cache_position : str
        Standalone or named cache-sequence position.

    Returns
    -------
    dict[str, Any]
        Ground record carrying prompt and output IDs where available, text
        digests, verified backend identity, counters and stop attribution.
    """
    verdict, divergence_class, divergence_detail, cell_detail = _fidelity_verdict(
        request=request,
        observation=observation,
        prediction=prediction,
        declared_eos_ids=identity.declared_eos_ids,
    )
    if not cell_detail and observation.detail:
        cell_detail = observation.detail
    prompt_digest = _ids_digest(request.prompt_ids)
    request_config = request.request_config(_sampler_for(identity.stack, request.seed))
    request_digest = sha256_hex(
        canonical_json({"config": request_config, "prompt_id_digest": prompt_digest}).encode(
            "utf-8"
        )
    )
    observed_disposition = _observed_disposition(observation=observation, prediction=prediction)
    mirror: dict[str, Any] = {
        "predicted_firing_step": prediction["predicted_firing_step"],
        "predicted_winner": prediction["predicted_winner"],
        "precedence_tie": bool(prediction["precedence_tie"]),
        "local_text_digest": prediction["local_text_digest"],
        "stripped_text_digest": prediction["stripped_text_digest"],
        "server_detok_digest": observation.server_detok_digest,
        "predicted_disposition": prediction["predicted_disposition"],
        "observed_disposition": observed_disposition,
        "fidelity_verdict": verdict,
        "divergence_class": divergence_class,
        "divergence_detail": divergence_detail,
        "hf_stream": None,
    }
    return {
        "request_digest": request_digest,
        "prompt_ids": list(request.prompt_ids),
        "prompt_id_digest": prompt_digest,
        "candidate": candidate,
        "fixture": fixture,
        "cache_position": cache_position,
        "request_config": request_config,
        "returned_ids": list(observation.returned_ids)
        if observation.returned_ids is not None
        else None,
        "returned_id_digest": _ids_digest(observation.returned_ids)
        if observation.returned_ids is not None
        else None,
        "returned_text_digest": observation.returned_text_digest,
        "returned_text_digest_no_special": observation.returned_text_digest_no_special,
        "finish_class": observation.finish_class,
        "stop_winner": observation.stop_winner,
        "cache_n_reported": observation.cache_n_reported,
        "tokens_cached_reported": observation.tokens_cached_reported,
        "tokens_evaluated_reported": observation.tokens_evaluated_reported,
        "cache_creation_tokens_reported": observation.cache_creation_tokens_reported,
        "mirror": mirror,
        "cell_detail": cell_detail,
    }


def _absent_record(
    *,
    request: StackRequest,
    identity: StackIdentity,
    candidate: str,
    fixture: str,
    cache_position: str,
    detail: str = CAPABILITY_ABSENT,
) -> dict[str, Any]:
    """A record for a cell that was never executed, with its cause."""
    observation = StackObservation(
        returned_ids=None,
        finish_class="unclassified",
        stop_winner=None,
        cache_n_reported=None,
        tokens_cached_reported=None,
        tokens_evaluated_reported=None,
        returned_text_digest=None,
        server_detok_digest=None,
        config_echo_digest=None,
        detail=detail,
    )
    prediction: dict[str, Any] = {
        "predicted_firing_step": None,
        "predicted_winner": None,
        "stop_steps": {},
        "precedence_tie": False,
        "local_text_digest": _text_digest(""),
        "stripped_text_digest": None,
        "predicted_disposition": None,
    }
    record = build_execution_record(
        request=request,
        observation=observation,
        prediction=prediction,
        identity=identity,
        candidate=candidate,
        fixture=fixture,
        cache_position=cache_position,
    )
    record["mirror"]["fidelity_verdict"] = (
        "capability_absent" if detail == CAPABILITY_ABSENT else "unobservable"
    )
    record["cell_detail"] = detail
    return record


def aggregate_fidelity(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """The §9.3 section verdict over a set of execution records.

    Any divergence makes the section ``fidelity_diverge``; otherwise
    any unobservable / unavailable / predictor-mismatch row makes it
    ``fidelity_unavailable`` (partial coverage resolves toward
    unavailable-flavoured honesty); only a fully observed, fully
    agreeing set is ``fidelity_agree``. The predictor-mismatch count
    is its own row, never folded into the divergence count (A7).

    Parameters
    ----------
    records
        Execution records containing their mirror verdicts.

    Returns
    -------
    dict[str, Any]
        The section verdict, record count, verdict counts, and divergence classes. An
        empty input is unavailable.
    """
    counts = {
        "agree": 0,
        "diverge": 0,
        "unobservable": 0,
        "capability_absent": 0,
        "predictor_detokenization_mismatch": 0,
    }
    classes: dict[str, int] = {}
    total = 0
    for record in records:
        total += 1
        mirror = record.get("mirror") if type(record) is dict else None
        verdict = mirror.get("fidelity_verdict") if type(mirror) is dict else None
        # Only a verdict string can key the counts (S4-1): an
        # unhashable verdict (list/dict) raised TypeError here; it is
        # simply not a verdict and counts as unobservable, like None.
        if type(verdict) is str and verdict in counts:
            counts[verdict] += 1
        else:
            counts["unobservable"] += 1
        if verdict == "diverge":
            divergence_class = mirror.get("divergence_class") if type(mirror) is dict else None
            if type(divergence_class) is str and divergence_class:
                classes[divergence_class] = classes.get(divergence_class, 0) + 1
    if total == 0:
        section_verdict = "fidelity_unavailable"
    elif counts["diverge"]:
        section_verdict = "fidelity_diverge"
    elif (
        counts["unobservable"]
        or counts["capability_absent"]
        or counts["predictor_detokenization_mismatch"]
    ):
        section_verdict = "fidelity_unavailable"
    else:
        section_verdict = "fidelity_agree"
    return {
        "available": total > 0,
        "verdict": section_verdict,
        "counts": counts,
        "divergence_classes": classes,
        "n_records": total,
    }


# ---------------------------------------------------------------------------
# Drivers: single cells, the §5.4 cache sequence, the stage
# ---------------------------------------------------------------------------


def _empty_prediction() -> dict[str, Any]:
    return {
        "predicted_firing_step": None,
        "predicted_winner": None,
        "stop_steps": {},
        "precedence_tie": False,
        "local_text_digest": _text_digest(""),
        "stripped_text_digest": None,
        "predicted_disposition": None,
    }


def execute_cell(
    backend: ExecutionBackend,
    *,
    request: StackRequest,
    decode: Callable[[tuple[int, ...]], str],
    candidate: str,
    fixture: str,
    cache_position: str = "standalone",
    cancel: threading.Event | None = None,
    _reserve_execution: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Admit one serving request and assemble its ground record.

    Parameters
    ----------
    backend : ExecutionBackend
        Initialized serving adapter with its observed identity.
    request : StackRequest
        Exact planned prompt IDs, sampling configuration and stop policy.
    decode : Callable[[tuple[int, ...]], str]
        Tokenizer callback decoding output prefixes with the producing
        backend’s token semantics.
    candidate : str
        Candidate or probe identifier attached to the record.
    fixture : str
        Fixture identifier attached to the record.
    cache_position : str
        Standalone or named cache-sequence position.
    cancel : threading.Event | None
        Shared event checked before and after a synchronous execution.
    _reserve_execution : Callable[[], None] | None
        Optional admission callback that reserves one unit of the execution
        budget.

    Returns
    -------
    dict[str, Any]
        Measured request, recorded outcome and stop prediction derived from
        its returned IDs when available.

    Raises
    ------
    ExecutionCancelled
        Cancellation was observed before admission or after execution.
    """
    identity = backend.identity
    if identity is None:
        raise StackUnavailableError("stack_identity_unavailable")
    if cancel is not None and cancel.is_set():
        raise ExecutionCancelled
    if _reserve_execution is not None:
        _reserve_execution()
    if cancel is None:
        observation = backend.execute(request)
    else:
        observation = backend.execute(request, cancel=cancel)
        if cancel.is_set():
            raise ExecutionCancelled
    if observation.returned_ids is not None:
        prediction = predict_stop_outcome(
            decode=decode,
            returned_ids=observation.returned_ids,
            stop_texts=request.stop_texts,
            eos_id=request.eos_id,
            ignore_eos=request.ignore_eos,
            min_tokens=request.min_tokens,
            stop_token_ids=request.stop_token_ids,
            stop_model="vllm" if identity.stack == VLLM_STACK else "generic",
        )
    else:
        prediction = _empty_prediction()
    return build_execution_record(
        request=request,
        observation=observation,
        prediction=prediction,
        identity=identity,
        candidate=candidate,
        fixture=fixture,
        cache_position=cache_position,
    )


def _cache_reset_available(identity: StackIdentity) -> bool:
    """Per-stack cache-reset availability (Step 5): the llama arm's
    reset is posture-gated (slot erase is a server launch option,
    read from the probed identity); the vLLM arm's reset is part of
    the probed engine surface (``reset_prefix_cache``, P-2), so a
    probed vLLM identity always offers it — a reset that then fails
    is handled by the sequence's failed-reset path, not here."""
    if identity.stack == VLLM_STACK:
        return True
    posture = identity.config.get("posture")
    return type(posture) is dict and posture.get("slot_erase_available") is True


def run_cache_sequence(
    backend: ExecutionBackend,
    *,
    cold_ids: tuple[int, ...],
    shared_ids: tuple[int, ...],
    divergent_ids: tuple[int, ...],
    seed: int,
    decode: Callable[[tuple[int, ...]], str],
    candidate: str = "cache-probe",
    on_record: Callable[[dict[str, Any]], None] | None = None,
    cancel: threading.Event | None = None,
    _reserve_execution: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Measure the ordered cold, repeat, shared-prefix and divergent cache arms.

    Parameters
    ----------
    backend : ExecutionBackend
        Initialized serving adapter with its observed identity.
    cold_ids : tuple[int, ...]
        Exact prompt IDs used for the cold arm and warm repeat.
    shared_ids : tuple[int, ...]
        Exact prompt IDs for the shared-prefix arm.
    divergent_ids : tuple[int, ...]
        Exact prompt IDs for the divergent control.
    seed : int
        Deterministic run seed or the derived seed for one request.
    decode : Callable[[tuple[int, ...]], str]
        Tokenizer callback decoding output prefixes with the producing
        backend’s token semantics.
    candidate : str
        Candidate or probe identifier attached to the record.
    on_record : Callable[[dict[str, Any]], None] | None
        Optional callback receiving each cache record as soon as it is
        available.
    cancel : threading.Event | None
        Shared event checked before and after a synchronous execution.
    _reserve_execution : Callable[[], None] | None
        Optional admission callback that reserves one unit of the execution
        budget.

    Returns
    -------
    dict[str, Any]
        Ground records, cache-reset and stack-identity observations, and the
        stack-specific isolation result. Teardown attempts a final reset and
        identity read after the arm loop, including aborts.

    Raises
    ------
    ValueError
        The stack identity is unavailable.
    """
    from .core import request_seed_for

    identity = backend.identity
    if identity is None:
        raise StackUnavailableError("stack_identity_unavailable")
    prompts = {
        "cold": cold_ids,
        "warm_repeat": cold_ids,
        "shared_prefix": shared_ids,
        "divergent_control": divergent_ids,
    }
    records: list[dict[str, Any]] = []

    def emit(record: dict[str, Any]) -> None:
        records.append(record)
        if on_record is not None:
            on_record(record)

    def request_for(position: str, ids: tuple[int, ...]) -> StackRequest:
        return StackRequest(
            prompt_ids=ids,
            seed=request_seed_for(seed, f"cache:{position}"),
            max_new_tokens=16,
            eos_id=identity.declared_eos_ids[0],
            cache_mode=position,
        )

    if not _cache_reset_available(identity):
        for position, ids in prompts.items():
            emit(
                _absent_record(
                    request=request_for(position, ids),
                    identity=identity,
                    candidate=candidate,
                    fixture=f"cache-{position}",
                    cache_position=position,
                )
            )
        return {
            "attempted": True,
            "available": False,
            "detail": CAPABILITY_ABSENT,
            "records": records,
            "positions": {},
        }
    if not backend.verify_identity():
        return {
            "attempted": True,
            "available": False,
            "detail": "stack_identity_changed_during_run",
            "records": [],
            "positions": {},
        }
    if not backend.reset_cache():
        for position, ids in prompts.items():
            emit(
                _absent_record(
                    request=request_for(position, ids),
                    identity=identity,
                    candidate=candidate,
                    fixture=f"cache-{position}",
                    cache_position=position,
                )
            )
        return {
            "attempted": True,
            "available": False,
            "detail": CAPABILITY_ABSENT,
            "records": records,
            "positions": {},
        }
    identity_changed = False
    try:
        for position, ids in prompts.items():
            if cancel is not None and cancel.is_set():
                raise ExecutionCancelled
            emit(
                execute_cell(
                    backend,
                    request=request_for(position, ids),
                    decode=decode,
                    candidate=candidate,
                    fixture=f"cache-{position}",
                    cache_position=position,
                    cancel=cancel,
                    _reserve_execution=_reserve_execution,
                )
            )
    finally:
        # RTI-05: the end teardown (final erase + identity re-read)
        # runs on EVERY exit from the arm loop -- normal completion,
        # a raised arm, cancellation, or a failing on_record
        # persistence callback -- so an aborted sequence never
        # leaves the probed slot holding cached prompt state and
        # never skips the end identity recheck. The shipped
        # backend's teardown calls are total (they report failure
        # as False, never raise on a transport fault), but the
        # sequence does not rely on that (BH12-5): each step is
        # guarded independently -- a raising erase is suppressed
        # (its False return is likewise ignored by design) and a
        # raising identity re-read is recorded as an identity
        # change -- so the recheck always runs and the aborting
        # exception, when there is one, still propagates unchanged
        # after teardown.
        with contextlib.suppress(Exception):
            backend.reset_cache()
        identity_kept = False
        with contextlib.suppress(Exception):
            identity_kept = backend.verify_identity()
        if not identity_kept:
            identity_changed = True
    detail = ""
    if identity_changed:
        detail = "stack_identity_changed_during_run"
    by_position = {record["cache_position"]: record for record in records}
    if identity.stack == VLLM_STACK:
        engine = identity.config.get("engine")
        block_size = engine.get("block_size") if type(engine) is dict else None
        cold_cached = by_position["cold"]["tokens_cached_reported"]
        divergent_cached = by_position["divergent_control"]["tokens_cached_reported"]
        if (
            cold_cached is None
            or divergent_cached is None
            or type(block_size) is not int
            or block_size <= 0
        ):
            detail = detail or CAPABILITY_ABSENT
        elif cold_cached >= block_size or divergent_cached >= block_size:
            detail = "cache_protocol_contaminated"
        positions = {
            position: {
                "tokens_cached": record["tokens_cached_reported"],
                "cache_creation_tokens": record["cache_creation_tokens_reported"],
            }
            for position, record in by_position.items()
        }
    else:
        cold_n = by_position["cold"]["cache_n_reported"]
        divergent_n = by_position["divergent_control"]["cache_n_reported"]
        if cold_n is None or divergent_n is None:
            detail = detail or CAPABILITY_ABSENT
        elif cold_n > LLAMA_CACHE_QUANTUM or divergent_n > LLAMA_CACHE_QUANTUM:
            detail = "cache_protocol_contaminated"
        positions = {
            position: {
                "cache_n": record["cache_n_reported"],
                "tokens_cached": record["tokens_cached_reported"],
                "tokens_evaluated": record["tokens_evaluated_reported"],
            }
            for position, record in by_position.items()
        }
    return {
        "attempted": True,
        "available": True,
        "detail": detail,
        "records": records,
        "positions": positions,
    }


# ---------------------------------------------------------------------------
# Incremental record persistence (A8(iv))
#
# While a run executes, the artifact is JSON Lines: a header (with
# the full plan), one line per record as its execution completes
# (flushed and fsynced per record), and a footer on completion. A
# run that dies leaves a valid prefix; the reader reconstructs the
# planned-but-absent cells as cell_not_executed rows. On completion
# the CLI replaces the artifact with the finalized section document;
# readers accept both forms.
# ---------------------------------------------------------------------------


class RecordSink:
    """Append-only JSONL writer for execution records."""

    def __init__(self, path: Path, *, header: Mapping[str, Any]) -> None:
        """Create a serving journal and persist its plan header.

        Parameters
        ----------
        path
            New artifact path. The parent directory must already exist.
        header
            JSON-serializable run metadata, including the planned cells.

        Raises
        ------
        FileExistsError
            The destination already exists.
        OSError
            Creating or persisting the journal failed.
        """
        self._path = Path(path)
        self._handle = self._path.open("xb")
        self._bytes = 0
        self._records_written = 0
        self._budget_tripped = False
        self._closed = False
        self._write_line((canonical_json({"header": dict(header)}) + "\n").encode("utf-8"))

    def _write_line(self, line: bytes) -> None:
        self._handle.write(line)
        self._handle.flush()
        import os

        os.fsync(self._handle.fileno())
        self._bytes += len(line)

    def append(self, record: Mapping[str, Any]) -> bool:
        """Write one record; False once the byte budget is spent.

        The first over-budget record is replaced by a single
        budget-exceeded marker; later records are dropped (the
        driver records them as budget-exceeded cells instead).

        Parameters
        ----------
        record
            Serialization-ready serving evidence for one measured cell.

        Returns
        -------
        bool
            True after the record is written, flushed, and synced. False when the byte budget
            withholds it.

        Raises
        ------
        ValueError
            The sink is closed.
        OSError
            Writing or syncing the evidence failed.
        """
        if self._closed:
            raise InternalInvariantError("serving_backends_artifact_closed")
        if self._budget_tripped:
            return False
        line = (canonical_json({"record": dict(record)}) + "\n").encode("utf-8")
        if self._bytes + len(line) > MAX_RECORD_BYTES:
            self._write_line(b'{"budget_exceeded":true}\n')
            self._budget_tripped = True
            return False
        self._write_line(line)
        self._records_written += 1
        return True

    @property
    def records_written(self) -> int:
        """Count the measured records persisted in the journal.

        Returns
        -------
        int
            The number of synced record rows. The header, budget marker,
            and footer do not count.
        """
        return self._records_written

    @property
    def budget_tripped(self) -> bool:
        """Check whether the serving record sink has exhausted its byte allowance.

        Returns
        -------
        bool
            Whether the sink has stopped admitting records because the byte limit
            was reached.
        """
        return self._budget_tripped

    def finalize(self, summary: Mapping[str, Any]) -> None:
        """Persist the completion footer and close an open sink.

        Parameters
        ----------
        summary
            Footer metadata. The sink sets the reserved ``complete`` field.

        Raises
        ------
        OSError
            Persisting the footer or closing the journal failed.
        """
        if not self._closed:
            footer = {"footer": {**dict(summary), "complete": True}}
            self._write_line((canonical_json(footer) + "\n").encode("utf-8"))
            self._handle.close()
            self._closed = True

    def close(self) -> None:
        """Close the sink, preserving the records written so far."""
        if not self._closed:
            self._handle.close()
            self._closed = True


def _reject_artifact_constant(value: str) -> Any:
    """``parse_constant`` hook: NaN/Infinity are not strict JSON.

    The ValueError is mapped to the reader's fixed code by both call
    sites in :func:`load_records_artifact`.
    """
    raise AdmissionError(f"non-finite JSON constant in records artifact: {value!r}")


def _unique_artifact_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """``object_pairs_hook``: duplicate JSON keys are not strict JSON.

    Last-wins parsing would let a duplicated key silently rewrite
    a record's identity fields; the sibling readers
    (``backends._read_json``, ``runprogress``) reject duplicates.
    """
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise AdmissionError(f"duplicate JSON key in records artifact: {key!r}")
        result[key] = value
    return result


def load_records_artifact(path: Path) -> dict[str, Any]:
    """Load a finalized or interrupted serving execution artifact.

    Parameters
    ----------
    path : Path
        Path to the bounded serving execution artifact.

    Returns
    -------
    dict[str, Any]
        Finalization and completeness flags, header, available records, and
        planned cells omitted from the run. A journal containing only its
        header returns every planned cell as unexecuted.

    Raises
    ------
    ValueError
        The file is unreadable, exceeds the byte limit, or has invalid
        encoding, JSON, or envelope fields.
    """
    # Bounded, strict reading (RTI-04): the read is capped at the
    # sink's own budget plus its envelope allowance, the bytes must
    # be UTF-8, and both JSON parses reject the non-finite constants
    # Python's decoder otherwise accepts. Every failure is the one
    # fixed code -- pre-fix an unbounded read_text leaked
    # UnicodeDecodeError verbatim and accepted NaN literals.
    try:
        with Path(path).open("rb") as handle:
            raw = handle.read(_MAX_RECORD_ARTIFACT_BYTES + 1)
    except OSError:
        raise InvalidInputError("serving_backends_artifact_invalid") from None
    if len(raw) > _MAX_RECORD_ARTIFACT_BYTES:
        raise BudgetRefusalError("serving_backends_artifact_invalid")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise AdmissionError("serving_backends_artifact_invalid") from None
    stripped = text.strip()
    if stripped.startswith("{") and "\n" not in stripped:
        try:
            doc = json.loads(
                stripped,
                parse_constant=_reject_artifact_constant,
                object_pairs_hook=_unique_artifact_object,
            )
        except ValueError:
            raise AdmissionError("serving_backends_artifact_invalid") from None
        if type(doc) is dict and type(doc.get("serving_backends")) is dict:
            section = doc["serving_backends"]
            stored_records = section.get("records")
            return {
                "finalized": True,
                "complete": True,
                "header": None,
                "records": stored_records if type(stored_records) is list else [],
                "missing": [],
                "torn_lines": 0,
            }
        # A run can stop after its header and before the first record.
        # The journal reader below handles that single-line prefix.
    # Torn tail (movement review 2026-12-16): the sink emits each
    # line plus its LF in one flushed, synced write, so a final
    # segment without the LF terminator was torn by a kill or
    # power loss mid-append. Like the sibling progress journal,
    # drop exactly that tail and count it; the cell it belonged
    # to reads back as unexecuted. Corruption in any terminated
    # line stays fatal.
    torn_lines = 0
    segments = text.split("\n")
    if text and not text.endswith("\n"):
        segments.pop()
        torn_lines = 1
    header: dict[str, Any] | None = None
    records: list[dict[str, Any]] = []
    complete = False
    budget_exceeded = False
    footer_seen = False
    for line in segments:
        if not line.strip():
            continue
        if footer_seen:
            raise AdmissionError("serving_backends_artifact_invalid")
        try:
            payload = json.loads(
                line,
                parse_constant=_reject_artifact_constant,
                object_pairs_hook=_unique_artifact_object,
            )
        except ValueError:
            raise AdmissionError("serving_backends_artifact_invalid") from None
        if type(payload) is not dict or len(payload) != 1:
            raise AdmissionError("serving_backends_artifact_invalid")
        if "header" in payload:
            if header is not None or type(payload["header"]) is not dict:
                raise AdmissionError("serving_backends_artifact_invalid")
            header = payload["header"]
        elif "record" in payload:
            if header is None or budget_exceeded or type(payload["record"]) is not dict:
                raise AdmissionError("serving_backends_artifact_invalid")
            records.append(payload["record"])
        elif "budget_exceeded" in payload:
            if header is None or budget_exceeded or payload["budget_exceeded"] is not True:
                raise AdmissionError("serving_backends_artifact_invalid")
            budget_exceeded = True
        elif "footer" in payload:
            footer = payload["footer"]
            if header is None or type(footer) is not dict or footer.get("complete") is not True:
                raise AdmissionError("serving_backends_artifact_invalid")
            complete = True
            footer_seen = True
        else:
            raise AdmissionError("serving_backends_artifact_invalid")
    if header is None:
        raise AdmissionError("serving_backends_artifact_invalid")
    plan = header.get("plan")
    if type(plan) is not list:
        raise AdmissionError("serving_backends_artifact_invalid")
    # Dedup/matching keys are built only from validated string fields
    # (RTI-04 / wave-9 A8): an unhashable key field (a list candidate)
    # raised TypeError here. Such a record can never key a plan cell
    # -- it stays in the records list and its cell, if any, is
    # accounted missing like any other unexecuted cell; a descriptor
    # with non-string key fields is likewise unmatchable by
    # construction and reports missing.
    plan_keys: set[tuple[str, str, str]] = set()
    for descriptor in plan:
        if type(descriptor) is not dict:
            continue
        cand = descriptor.get("candidate")
        fix = descriptor.get("fixture")
        pos = descriptor.get("cache_position")
        if type(cand) is str and type(fix) is str and type(pos) is str:
            key = (cand, fix, pos)
            if key in plan_keys:
                raise AdmissionError("serving_backends_artifact_invalid")
            plan_keys.add(key)
    seen: set[tuple[str, str, str]] = set()
    for record in records:
        cand = record.get("candidate")
        fix = record.get("fixture")
        pos = record.get("cache_position")
        if type(cand) is not str or type(fix) is not str or type(pos) is not str:
            continue
        key = (cand, fix, pos)
        # A keyed record the plan never declared, or the same cell
        # journaled twice, is structurally impossible: the driver
        # executes each planned cell at most once.
        if key in seen or key not in plan_keys:
            raise AdmissionError("serving_backends_artifact_invalid")
        seen.add(key)
    missing: list[dict[str, Any]] = []
    for descriptor in plan:
        if type(descriptor) is not dict:
            continue
        cand = descriptor.get("candidate")
        fix = descriptor.get("fixture")
        pos = descriptor.get("cache_position")
        descriptor_key: tuple[str, str, str] | None = (
            (cand, fix, pos)
            if type(cand) is str and type(fix) is str and type(pos) is str
            else None
        )
        if descriptor_key is None or descriptor_key not in seen:
            detail = EXECUTION_BUDGET_DETAIL if budget_exceeded else "cell_not_executed"
            missing.append({**descriptor, "cell_detail": detail})
    return {
        "finalized": False,
        "complete": complete,
        "header": header,
        "records": records,
        "missing": missing,
        "torn_lines": torn_lines,
    }


def _cache_positions_from_records(
    identity: StackIdentity, records: list[dict[str, Any]]
) -> dict[str, Any]:
    """The cache companion's positions over a (possibly partial)
    record set, in the per-stack shape the section builder and the
    diff mirror derive from the same records: executed arms only —
    capability-absent and budget-omitted records carry no
    measurement and contribute no position."""
    positions: dict[str, Any] = {}
    for record in records:
        position = record["cache_position"]
        if position == "standalone":
            continue
        if record["cell_detail"] in (CAPABILITY_ABSENT, EXECUTION_BUDGET_DETAIL):
            continue
        if identity.stack == VLLM_STACK:
            positions[position] = {
                "tokens_cached": record["tokens_cached_reported"],
                "cache_creation_tokens": record["cache_creation_tokens_reported"],
            }
        else:
            positions[position] = {
                "cache_n": record["cache_n_reported"],
                "tokens_cached": record["tokens_cached_reported"],
                "tokens_evaluated": record["tokens_evaluated_reported"],
            }
    return positions


def _cache_contamination_over(identity: StackIdentity, records: list[dict[str, Any]]) -> bool:
    """The contamination judgement over a (possibly partial)
    record set, on the mirror's rule: the cold or divergent arm
    reported reuse at or above the stack's quantum (vLLM: one
    full block; llama: above one quantum)."""
    by_position = {
        record["cache_position"]: record
        for record in records
        if record["cache_position"] != "standalone"
    }
    cold = by_position.get("cold")
    divergent = by_position.get("divergent_control")
    if identity.stack == VLLM_STACK:
        engine = identity.config.get("engine")
        block_size = engine.get("block_size") if type(engine) is dict else None
        if type(block_size) is not int or block_size <= 0:
            return False
        return any(
            record is not None
            and type(record["tokens_cached_reported"]) is int
            and record["tokens_cached_reported"] >= block_size
            for record in (cold, divergent)
        )
    return any(
        record is not None
        and type(record["cache_n_reported"]) is int
        and record["cache_n_reported"] > LLAMA_CACHE_QUANTUM
        for record in (cold, divergent)
    )


class _BudgetSpent(Exception):
    """The execution limit or records-artifact byte budget is spent."""


def run_stage(
    backend: ExecutionBackend,
    *,
    plan_cells: list[dict[str, Any]],
    fidelity_input: dict[str, Any] | None,
    cache_prompts: dict[str, tuple[int, ...]] | None,
    seed: int,
    decode: Callable[[tuple[int, ...]], str],
    capabilities: StackCapabilities,
    on_record: Callable[[dict[str, Any]], bool] | None = None,
    cancel: threading.Event | None = None,
) -> dict[str, Any]:
    """Execute standalone, fidelity and cache cells under the serving budgets.

    Parameters
    ----------
    backend : ExecutionBackend
        Initialized serving adapter with its observed identity.
    plan_cells : list[dict[str, Any]]
        Ordered standalone requests and their candidate and fixture
        identities.
    fidelity_input : dict[str, Any] | None
        Optional recorded baseline and evidence for the fidelity comparison.
    cache_prompts : dict[str, tuple[int, ...]] | None
        Optional prompt IDs for the cold, shared-prefix and divergent cache
        arms.
    seed : int
        Deterministic run seed or the derived seed for one request.
    decode : Callable[[tuple[int, ...]], str]
        Tokenizer callback decoding output prefixes with the producing
        backend’s token semantics.
    capabilities : StackCapabilities
        Observed execution modes and stack capability decisions for this
        run.
    on_record : Callable[[dict[str, Any]], bool] | None
        Optional sink that returns false when its artifact byte budget is
        spent. Remaining requests are marked as omitted.
    cancel : threading.Event | None
        Shared event checked before and after a synchronous execution.

    Returns
    -------
    dict[str, Any]
        Per-cell observations, fidelity and cache summaries, and omission
        reasons for work the budgets or cancellation left unavailable.

    Raises
    ------
    ValueError
        The backend lacks the observed identity needed to bind the records.
    """
    identity = backend.identity
    if identity is None:
        raise StackUnavailableError("stack_identity_unavailable")
    records: list[dict[str, Any]] = []
    budget_spent = False

    def emit(record: dict[str, Any]) -> None:
        records.append(record)
        if on_record is not None and not on_record(record):
            raise _BudgetSpent

    def budget_record(cell: Mapping[str, Any]) -> dict[str, Any]:
        return _absent_record(
            request=cell["request"],
            identity=identity,
            candidate=str(cell["candidate"]),
            fixture=str(cell["fixture"]),
            cache_position=str(cell.get("cache_position", "standalone")),
            detail=EXECUTION_BUDGET_DETAIL,
        )

    n_executions = 0
    index = 0
    try:
        for index, cell in enumerate(plan_cells):
            if cancel is not None and cancel.is_set():
                raise ExecutionCancelled
            if n_executions >= MAX_EXECUTIONS_PER_RUN:
                for remaining in plan_cells[index:]:
                    records.append(budget_record(remaining))
                budget_spent = True
                index = len(plan_cells)
                break
            n_executions += 1
            emit(
                execute_cell(
                    backend,
                    request=cell["request"],
                    decode=decode,
                    candidate=str(cell["candidate"]),
                    fixture=str(cell["fixture"]),
                    cache_position=str(cell.get("cache_position", "standalone")),
                    cancel=cancel,
                )
            )
        else:
            index = len(plan_cells)
    except _BudgetSpent:
        budget_spent = True
        for remaining in plan_cells[index + 1 :]:
            records.append(budget_record(remaining))

    # Keep the audit's standalone execution count and share the remaining
    # run-wide quota across the fidelity and cache requests.
    remaining_executions = MAX_EXECUTIONS_PER_RUN - n_executions

    def reserve_execution() -> None:
        nonlocal remaining_executions
        if remaining_executions <= 0:
            raise _BudgetSpent
        remaining_executions -= 1

    fidelity_result: dict[str, Any] | None = None
    if fidelity_input is not None and not budget_spent:
        try:
            fidelity_result = fidelity_section_data(
                observations=fidelity_input["observations"],
                stop_texts=fidelity_input["stop_texts"],
                eos_id=fidelity_input["eos_id"],
                min_tokens=fidelity_input["min_tokens"],
                backend=backend,
                decode=decode,
                cancel=cancel,
                on_record=emit,
                _reserve_execution=reserve_execution,
            )
        except _BudgetSpent:
            budget_spent = True
    cache_result: dict[str, Any] | None = None
    if cache_prompts is not None:
        if budget_spent:
            for position in ("cold", "warm_repeat", "shared_prefix", "divergent_control"):
                ids_key = "cold_ids" if position in ("cold", "warm_repeat") else f"{position}_ids"
                records.append(
                    _absent_record(
                        request=StackRequest(
                            prompt_ids=cache_prompts[ids_key],
                            seed=seed,
                            max_new_tokens=16,
                            eos_id=identity.declared_eos_ids[0],
                            cache_mode=position,
                        ),
                        identity=identity,
                        candidate="cache-probe",
                        fixture=f"cache-{position}",
                        cache_position=position,
                        detail=EXECUTION_BUDGET_DETAIL,
                    )
                )
            cache_result = {
                "attempted": True,
                "available": False,
                "detail": EXECUTION_BUDGET_DETAIL,
                "positions": {},
            }
        else:
            try:
                sequence = run_cache_sequence(
                    backend,
                    cold_ids=cache_prompts["cold_ids"],
                    shared_ids=cache_prompts["shared_prefix_ids"],
                    divergent_ids=cache_prompts["divergent_control_ids"],
                    seed=seed,
                    decode=decode,
                    on_record=emit,
                    cancel=cancel,
                    _reserve_execution=reserve_execution,
                )
            except _BudgetSpent:
                budget_spent = True
                sequence = None
            if sequence is not None:
                cache_result = {
                    "attempted": True,
                    "available": bool(sequence["available"]),
                    "detail": str(sequence["detail"]),
                    "positions": sequence["positions"],
                }
            else:
                # The budget tripped inside the sequence: the arms
                # that already executed are real measurements in
                # the records, so the cache block reports their
                # partial positions with the budget detail —
                # degrading coherently, like the plan-cell trip —
                # instead of disowning them (BH14-7). A partial
                # cold/divergent arm that already breached the
                # quantum keeps the contamination detail, the
                # completed sequence's own precedence.
                positions = _cache_positions_from_records(identity, records)
                cache_result = {
                    "attempted": True,
                    "available": bool(positions),
                    "detail": (
                        "cache_protocol_contaminated"
                        if _cache_contamination_over(identity, records)
                        else EXECUTION_BUDGET_DETAIL
                    ),
                    "positions": positions,
                }
    return {
        "available": True,
        "detail": EXECUTION_BUDGET_DETAIL if budget_spent else "",
        "identity": identity.as_dict(),
        "capabilities": capabilities.as_dict(),
        "records": records,
        "cache_sequence": cache_result,
        "fidelity": fidelity_result,
        "audit": {
            "n_records": len(records),
            "n_planned_cells": len(plan_cells),
            "n_executions": n_executions,
            "budget_spent": budget_spent,
        },
    }


# ---------------------------------------------------------------------------
# The exec-backends CLI handler (wired in cli.py like diff-backends)
# ---------------------------------------------------------------------------

_TOKENIZER_ASSETS = (
    "added_tokens.json",
    # A standalone chat template changes what serving renders, so
    # the tokenizer fingerprint must cover it (BH17-31).
    "chat_template.jinja",
    # BH23-21: config.json determines the effective tokenizer
    # class (BH22-1), generation_config.json carries the declared
    # EOS union, and tekken.json is the Mistral-common tokenizer
    # where that stack is installed; differing only there must
    # not collide.
    "config.json",
    "generation_config.json",
    "merges.txt",
    "special_tokens_map.json",
    "tekken.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "vocab.json",
    "vocab.txt",
)


def _additional_chat_template_records(model_dir: Path) -> list[dict[str, Any]]:
    """Manifest records for ``additional_chat_templates/*.jinja``.

    Delegates to backends._additional_chat_template_entries so the
    execution identity and the generation backend bind the same
    declaration assets the same way (BH21-22).
    """
    from .backends import _additional_chat_template_entries

    return [record for record, _ in _additional_chat_template_entries(model_dir)]


def _tokenizer_fingerprint(model_dir: Path) -> str:
    """SHA-256 over the manifest of tokenizer assets present.

    Uses the same manifest machinery as the HF backend, so the
    execution identity's tokenizer fingerprint and the generation
    backend's agree on what "the tokenizer" is. Named templates
    under ``additional_chat_templates/`` are bound as additional
    manifest records (BH19-35).
    """
    from .backends import _manifest

    # BH23-21: presence is exists-or-symlink, matching the HF
    # declaration census -- a directory-form asset is included
    # and refused by the manifest machinery instead of silently
    # excluded from the fingerprint.
    present = tuple(
        name
        for name in _TOKENIZER_ASSETS
        if (model_dir / name).exists() or (model_dir / name).is_symlink()
    )
    manifest = _manifest(model_dir, present) if present else []
    manifest = [*manifest, *_additional_chat_template_records(model_dir)]
    return "sha256:" + sha256_hex(canonical_json(manifest).encode("utf-8"))


def _parse_id_list(text: str) -> tuple[int, ...] | None:
    # ASCII digits only, capped below 2**31 (wave 16, BH16-40):
    # bare int() coerces Unicode digits and signs, which the
    # sibling boundary parsers reject by explicit design.
    out: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part or not all("0" <= ch <= "9" for ch in part):
            return None
        value = int(part)
        if value >= 2**31:
            return None
        out.append(value)
    return tuple(out)


def _extract_observations(doc: Any) -> list[dict[str, Any]]:
    """Every recorded observation in a run-results document."""
    observations: list[dict[str, Any]] = []
    if type(doc) is not dict:
        return observations
    search = doc.get("search")
    if type(search) is list:
        for entry in search:
            if type(entry) is dict and type(entry.get("observations")) is list:
                observations.extend(obs for obs in entry["observations"] if type(obs) is dict)
    held = doc.get("held_out")
    if type(held) is dict and type(held.get("observations")) is list:
        observations.extend(obs for obs in held["observations"] if type(obs) is dict)
    return observations


def _load_hf_tokenizer(model_dir: Path) -> Any:
    """Load the checkpoint directory's HF tokenizer (the vLLM arm's
    lab tokenizer). Lazy: transformers arrives with the hf/serve
    extras, never with the base install. Local files only — the lab
    never reaches the network for a checkpoint the operator named
    on disk. BH25-15: pin/strip first -- this import pulls in
    huggingface_hub, whose constants freeze from ambient env."""
    _pin_vllm_environment()
    from transformers import AutoTokenizer

    from .doctor import (
        _refuse_empty_unk_role_combination,
        _refuse_oversize_declaration_documents,
        _refuse_stochastic_tokenizer,
        _refuse_unservable_tokenizer_document,
    )

    # BH24-14: the vLLM arm's lab tokenizer must refuse BPE
    # dropout like every other measurement load. BH25-19/21: the
    # same for document shapes serving cannot reproduce.
    # BH27-11: the guards also refuse a present-but-oversize or
    # non-regular tokenizer.json (clean oversize included), so
    # this arm cannot load past the primary loader's cap/member
    # discipline through AutoTokenizer.
    _refuse_stochastic_tokenizer(model_dir)
    _refuse_unservable_tokenizer_document(model_dir)
    # BH28-4: declaration documents and chat templates get the
    # same cap parity -- oversize forms refuse here with the
    # primary codes instead of loading past the primary cap.
    _refuse_oversize_declaration_documents(model_dir)
    # BH29-11: the empty-unk role combination recurses in the
    # serving load itself; refuse it with the admission code
    # instead of surfacing a raw RecursionError.
    _refuse_empty_unk_role_combination(model_dir)
    # trust_remote_code=False is explicit: without it, a checkpoint
    # declaring auto_map/tokenizer_class makes transformers prompt
    # to run checkpoint code (BH18 lead) -- the lab never executes
    # checkpoint code, and the prompt is a hang surface in
    # automation. token=None keeps ambient credentials out.
    try:
        return AutoTokenizer.from_pretrained(  # nosec B615 -- local only, no remote code
            str(model_dir), local_files_only=True, trust_remote_code=False, token=None
        )
    except BaseException as exc:  # noqa: BLE001 -- BH24-7 panic boundary
        # Ordinary failures keep their type for the caller's
        # fixed-vocabulary mapping; only the Rust loader's
        # PanicException (a BaseException) is converted, and
        # operator interrupts always pass through.
        if isinstance(exc, (Exception, KeyboardInterrupt, SystemExit)):
            raise
        raise StackUnavailableError("tokenizer_load_failed") from None


def _validate_stack_args(args: Any, parser: argparse.ArgumentParser) -> str:
    """Per-stack CLI requirements, enforced by hand (argparse cannot
    express them): each stack's options are required on their own
    arm and rejected, never silently ignored, on the other. Runs
    before any expensive setup (RTI-03); every refusal is
    parser.error (exit 2). Returns the stack name."""
    # BH17-19: wrong-typed arguments are usage errors (exit 2),
    # never coerced (str(stack)) or truncated (int(2.5)).
    stack = getattr(args, "stack", LLAMACPP_STACK)
    if type(stack) is not str:
        parser.error("exec-backends: --stack must be a string")
    gguf = getattr(args, "gguf", None)
    base_url = getattr(args, "base_url", None)
    api_key = getattr(args, "api_key", None)
    timeout = getattr(args, "timeout", None)
    kv_cache_mib = getattr(args, "kv_cache_mib", None)
    max_model_len = getattr(args, "max_model_len", None)
    if stack == VLLM_STACK:
        if type(getattr(args, "hardware_class", "cpu")) is not str:
            parser.error("exec-backends: --hardware-class must be a string")
        if getattr(args, "hardware_class", "cpu") != "cpu":
            parser.error("exec-backends: --stack vllm requires --hardware-class cpu")
        if gguf is not None or base_url is not None or api_key is not None:
            parser.error(
                "exec-backends: --gguf, --base-url and --api-key belong to the "
                "llamacpp stack and are rejected with --stack vllm"
            )
        if timeout is not None:
            parser.error("exec-backends: --timeout is HTTP-only and is rejected with --stack vllm")
        if kv_cache_mib is None:
            parser.error(
                "exec-backends: --kv-cache-mib is required with --stack vllm "
                "(explicit CPU KV-cache sizing is mandatory)"
            )
        if type(kv_cache_mib) is not int or kv_cache_mib <= 0:
            parser.error("exec-backends: --kv-cache-mib must be a positive number of mebibytes")
        if max_model_len is not None and (type(max_model_len) is not int or max_model_len <= 0):
            parser.error("exec-backends: --max-model-len must be positive")
    elif stack == LLAMACPP_STACK:
        if base_url is not None and type(base_url) is not str:
            parser.error("exec-backends: --base-url must be a string")
        if api_key is not None and type(api_key) is not str:
            parser.error("exec-backends: --api-key must be a string")
        if gguf is not None and not isinstance(gguf, (str, Path)):
            parser.error("exec-backends: --gguf must be a path")
        if type(getattr(args, "hardware_class", "cpu")) is not str:
            parser.error("exec-backends: --hardware-class must be a string")
        if base_url is None or api_key is None or gguf is None:
            parser.error(
                "exec-backends: --base-url, --api-key and --gguf are required with --stack llamacpp"
            )
        if kv_cache_mib is not None or max_model_len is not None:
            parser.error(
                "exec-backends: --kv-cache-mib and --max-model-len belong to "
                "the vllm stack and are rejected with --stack llamacpp"
            )
        # The timeout reaches socket settimeout, which raises
        # ValueError/OverflowError outside the transport
        # classification for nan/negative/inf/huge values
        # (wave 16, BH16-2): validate up front, exit 2.
        if timeout is not None and (
            type(timeout) not in (int, float)
            or not math.isfinite(timeout)
            or not 0 < timeout <= 86400
        ):
            parser.error(
                "exec-backends: --timeout must be a finite positive "
                "number of seconds (at most 86400)"
            )
    else:
        parser.error(f"exec-backends: unknown --stack {stack!r}")
    return stack


def serving_backends_analysis(stage: dict[str, Any]) -> dict[str, Any]:
    """Summarize an independent serving measurement for storage.

    Parameters
    ----------
    stage
        Output from :func:`model_protocol_lab.servingbackends.run_stage`,
        or a probe-gate result with ``available`` false and a detail code.

    Returns
    -------
    dict[str, Any]
        Stack identity, capabilities, execution records, stop matrix,
        cache positions, and fidelity summary. A refused probe yields
        the unavailable section with no records.
    """
    protocol = {"version": PROTOCOL_VERSION}
    if not stage.get("available"):
        return {
            "available": False,
            "detail": str(stage.get("detail", "serving_backends_unavailable")),
            "protocol": protocol,
            "identity": None,
            "capabilities": None,
            "records": [],
            "stop_matrix": {"available": False, "rows": []},
            "cache": {"available": False, "detail": "not_attempted", "positions": {}},
            "fidelity": {
                "available": False,
                "detail": "not_attempted",
                "verdict": "fidelity_unavailable",
                "counts": {},
                "divergence_classes": {},
                "per_fixture": [],
            },
            "audit": stage.get("audit"),
        }
    records: list[dict[str, Any]] = stage["records"]
    rows: list[dict[str, Any]] = []
    for record in records:
        if record.get("cache_position") != "standalone":
            continue
        mirror = record["mirror"]
        winner = record.get("stop_winner")
        available = record.get("cell_detail") != "capability_absent"
        # An unavailable cell observed nothing (the stack does not
        # offer the capability): its fired state is unobservable
        # (None), never a measured negative (ORCH-04).
        fired = (winner is not None) if available else None
        returned = record.get("returned_ids")
        config = record.get("request_config") or {}
        if config.get("include_stop_str_in_output"):
            arm = "keep"
        elif mirror.get("hf_stream") is not None:
            arm = "strip"
        else:
            arm = "plain"
        cell = {
            "available": available,
            "fired": fired,
            "firing_step": len(returned) if fired and type(returned) is list else None,
            "disposition": mirror.get("observed_disposition"),
            "finish_class": record.get("finish_class"),
            "verdict": mirror.get("fidelity_verdict"),
            "detail": record.get("cell_detail", ""),
        }
        flips = (
            [mirror["divergence_class"]]
            if mirror.get("fidelity_verdict") == "diverge" and mirror.get("divergence_class")
            else []
        )
        # The cells key is the stage identity's stack. A stage
        # without an identity predates stack-keying (run_stage
        # cannot produce one — it raises without an identity), so
        # the historical llamacpp key is the only honest fallback.
        stage_identity = stage.get("identity")
        stack_key = stage_identity.get("stack") if type(stage_identity) is dict else None
        rows.append(
            {
                "fixture": record.get("fixture"),
                "candidate": record.get("candidate"),
                "arm": arm,
                "cells": {stack_key if type(stack_key) is str and stack_key else "llamacpp": cell},
                "flips": flips,
            }
        )
    sequence = stage.get("cache_sequence")
    if sequence is None:
        cache: dict[str, Any] = {
            "available": False,
            "detail": "not_attempted",
            "positions": {},
        }
    else:
        cache = {
            "available": bool(sequence.get("available")),
            "detail": str(sequence.get("detail", "")),
            "positions": sequence.get("positions") or {},
        }
    aggregate = aggregate_fidelity(records)
    fidelity_result = stage.get("fidelity")
    fidelity: dict[str, Any] = {
        "available": bool(aggregate["available"]),
        "detail": "" if aggregate["available"] else "not_attempted",
        "verdict": aggregate["verdict"],
        "counts": aggregate["counts"],
        "divergence_classes": aggregate["divergence_classes"],
        "per_fixture": fidelity_result["per_fixture"] if type(fidelity_result) is dict else [],
    }
    audit = dict(stage.get("audit") or {})
    audit.setdefault("n_records", len(records))
    return {
        "available": True,
        "detail": str(stage.get("detail", "")),
        "protocol": protocol,
        "identity": stage.get("identity"),
        "capabilities": stage.get("capabilities"),
        "records": records,
        "stop_matrix": {"available": bool(rows), "rows": rows},
        "cache": cache,
        "fidelity": fidelity,
        "audit": audit,
    }


def fidelity_section_data(
    *,
    observations: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    stop_texts: tuple[str, ...] | list[str],
    eos_id: int | None,
    min_tokens: int,
    backend: Any,
    decode: Any,
    seed: int = 0,
    cancel: Any = None,
    on_record: Callable[[dict[str, Any]], None] | None = None,
    _reserve_execution: Callable[[], None] | None = None,
) -> dict[str, Any] | None:
    """Build the fidelity-mode section data (§9.3 of the serving design).

    The one place emulation and measurement meet: for each recorded
    HF observation, the prompt is executed on the measured stack
    (a :mod:`model_protocol_lab.servingbackends` execution backend)
    under the Tier-A configuration mirroring the shipped emulation
    cells — the same stop texts, the same ``min_tokens``, both
    disposition arms where the stack has them (the keep arm is a
    ``capability_absent`` record on stacks without it) — and the
    measured record is compared against the lab's predictor.

    Per fixture the verdicts are stream-conditioned: the returned
    stream is compared against the recorded HF stream
    (:func:`model_protocol_lab.determinism.compare_token_ids`); a
    diverged stream is reported beside the verdicts
    (``GENERATION_STREAM_DIVERGED`` with the first-divergence index),
    never instead of them — two stacks may stop identically over
    different text, and the report says both things.

    Returns the section dict (``verdict`` in the
    ``fidelity_agree`` / ``fidelity_diverge`` /
    ``fidelity_unavailable`` vocabulary, ``counts``,
    ``divergence_classes``, ``per_fixture``, ``records``, and the
    observation accounting in the divergence entry's shape), or None
    when no observation is usable. Observations are truncated at
    ``MAX_DIVERGENCE_OBSERVATIONS`` like the divergence entry.
    ``on_record`` receives each completed arm before the next dispatch.

    Parameters
    ----------
    observations
        Search observations recorded by the reference backend.
    stop_texts
        Stop texts shared by emulation and serving.
    eos_id
        Observed EOS token ID, when available.
    min_tokens
        Generation floor for applicable stop handling.
    backend
        Serving adapter used to repeat the observed requests.
    decode
        Reference token decoding callback.
    seed
        Seed used when repeating the serving requests.
    cancel
        Optional cooperative cancellation event.
    on_record
        Optional callback for each completed fidelity record.
    _reserve_execution
        Optional reservation callback used before executing serving work.

    Returns
    -------
    dict[str, Any] | None
        Fidelity evidence for usable observations, or ``None`` when no records are
        available.
    """
    if type(observations) is tuple:
        candidates: list[Any] = list(observations)
    elif type(observations) is list:
        candidates = list(observations)
    else:
        raise InvalidInputError("invalid_observations")
    observations_total = len(candidates)
    truncated = observations_total > MAX_DIVERGENCE_OBSERVATIONS
    if truncated:
        candidates = candidates[:MAX_DIVERGENCE_OBSERVATIONS]
    stops = _checked_stop_texts(stop_texts)
    if eos_id is not None and (type(eos_id) is not int or eos_id < 0):
        raise InvalidInputError("invalid_eos_id")
    if type(min_tokens) is not int or min_tokens < 0:
        raise InvalidInputError("invalid_min_tokens")
    if getattr(backend, "identity", None) is None or not callable(
        getattr(backend, "execute", None)
    ):
        raise StackUnavailableError("stack_identity_unavailable")
    if not callable(decode):
        raise InvalidInputError("invalid_backend")

    records: list[dict[str, Any]] = []
    per_fixture: list[dict[str, Any]] = []
    for index, observation in enumerate(candidates):
        if cancel is not None and cancel.is_set():
            raise ExecutionCancelled
        if type(observation) is not dict:
            continue
        prompt_ids = _observation_ids(observation, "input_ids")
        output_ids = _observation_ids(observation, "output_ids")
        if prompt_ids is None or output_ids is None or not output_ids:
            continue
        name = observation.get("fixture")
        fixture = name if type(name) is str and name else f"fixture_{index}"
        fixture_records: list[dict[str, Any]] = []
        stream: dict[str, Any] | None = None
        for arm, include_stop in (("strip", False), ("keep", True)):
            request = StackRequest(
                prompt_ids=prompt_ids,
                seed=request_seed_for(seed, f"fidelity:{index}:{arm}"),
                max_new_tokens=len(output_ids),
                stop_texts=stops,
                eos_id=eos_id,
                include_stop_str_in_output=include_stop,
                min_tokens=min_tokens,
            )
            record = execute_cell(
                backend,
                request=request,
                decode=decode,
                candidate="hf",
                fixture=fixture,
                cache_position="standalone",
                cancel=cancel,
                _reserve_execution=_reserve_execution,
            )
            if arm == "strip":
                returned = record["returned_ids"]
                if type(returned) is list:
                    comparison = compare_token_ids(output_ids, tuple(returned))
                    stream = {
                        "match": bool(comparison["match"]),
                        "first_divergence": comparison["first_divergence"],
                        "shared_prefix": comparison["shared_prefix"],
                        "recorded_length": comparison["recorded_length"],
                        "replayed_length": comparison["replayed_length"],
                        "class": None if comparison["match"] else "GENERATION_STREAM_DIVERGED",
                    }
                    record["mirror"]["hf_stream"] = stream
            fixture_records.append(record)
            records.append(record)
            if on_record is not None:
                on_record(record)
        base = fixture_records[0]
        mirror = base["mirror"]
        findings: list[dict[str, Any]] = []
        if mirror["fidelity_verdict"] == "diverge":
            findings.append(
                {
                    "class": mirror["divergence_class"],
                    "detail": mirror["divergence_detail"],
                    "severity": DIVERGENCE_SEVERITY.get(mirror["divergence_class"], "medium"),
                }
            )
        per_fixture.append(
            {
                "fixture": fixture,
                "verdict": mirror["fidelity_verdict"],
                "divergences": findings,
                "stream": stream,
                "arms": [record["mirror"]["fidelity_verdict"] for record in fixture_records],
            }
        )
    if not per_fixture:
        return None
    aggregate = aggregate_fidelity(records)
    return {
        "available": True,
        "verdict": aggregate["verdict"],
        "counts": aggregate["counts"],
        "divergence_classes": aggregate["divergence_classes"],
        "severities": {
            kind: DIVERGENCE_SEVERITY[kind]
            for kind in aggregate["divergence_classes"]
            if kind in DIVERGENCE_SEVERITY
        },
        "per_fixture": per_fixture,
        "records": records,
        "stop_texts": list(stops),
        "eos_id": eos_id,
        "min_tokens": min_tokens,
        "observations_truncated": truncated,
        "observations_total": observations_total,
        "observations_processed": len(per_fixture),
    }


def run_exec_backends(args: Any, parser: argparse.ArgumentParser) -> int:
    """Run the serving measurement command and emit a local artifact.

    Parameters
    ----------
    args : Any
        Parsed exec-backends arguments selecting stack, model, input and
        output.
    parser : argparse.ArgumentParser
        Argparse parser used to report invalid input and usage.

    Returns
    -------
    int
        Zero when the report is produced, two for invalid input, or one when
        execution or artifact writing prevents a report.
    """
    import sys

    from .core import request_seed_for

    # BH17-19: entry types are validated before any coercion;
    # Path(123) / int(2.5) must never escape or silently truncate.
    raw_out = getattr(args, "out", None)
    if not isinstance(raw_out, (str, Path)):
        parser.error("exec-backends: --out must be a path")
    raw_model = getattr(args, "model", None)
    if not isinstance(raw_model, (str, Path)):
        parser.error("exec-backends: --model must be a path")
    raw_results = getattr(args, "results", None)
    if raw_results is not None and not isinstance(raw_results, (str, Path)):
        parser.error("exec-backends: --results must be a path")
    for flag in (
        "stops",
        "prompt_ids",
        "cache_cold_ids",
        "cache_shared_ids",
        "cache_divergent_ids",
    ):
        value = getattr(args, flag, None)
        if value is not None and type(value) is not str:
            parser.error(f"exec-backends: --{flag.replace('_', '-')} must be a string")
    for flag in ("max_new_tokens", "min_tokens"):
        if type(getattr(args, flag, None)) is not int:
            parser.error(f"exec-backends: --{flag.replace('_', '-')} must be an integer")
    raw_eos = getattr(args, "eos_id", None)
    if raw_eos is not None and (type(raw_eos) is not int or not 0 <= raw_eos < MAX_TOKEN_ID):
        parser.error("exec-backends: --eos-id must be a token id")
    out = Path(raw_out)
    if out.exists():
        parser.error(f"exec-backends: output artifact already exists: {out}")
    stack = _validate_stack_args(args, parser)
    # Every CLI-local validation runs before any expensive setup
    # (RTI-03): the tokenizer load, the checkpoint-bound backend
    # construction and the probe. Pre-fix an invalid invocation paid
    # for all three first -- and a probe failure answered
    # finish_unavailable (exit 0) before an invalid --stops, an
    # unusable --results file or an out-of-range cap was ever looked
    # at, so the invalid input was silently masked by the stage
    # outcome. Each failure below keeps its established exit code.
    stops: tuple[str, ...] = ()
    if args.stops is not None:
        parts = tuple(args.stops.split(","))
        if any(not part for part in parts):
            parser.error("--stops must be comma-separated non-empty stop texts")
        try:
            stops = diffbackends._checked_stop_texts(parts)
        except ValueError as exc:
            print(f"exec-backends: {exc}", file=sys.stderr)
            return 2
    # Scalar validation is unconditional (wave 16, BH16-23):
    # eos/min/max_new/seed previously validated only when
    # --prompt-ids was present, so invalid scalars in probe or
    # results mode reached the backend or diffed late as rc1.
    # The run seed is an unsigned 64-bit value, as on `run`.
    if type(args.seed) is not int or not 0 <= args.seed < 2**64:
        parser.error("exec-backends: --seed must be an unsigned 64-bit integer")
    prompt_ids: tuple[int, ...] | None = None
    if args.prompt_ids is not None:
        prompt_ids = _parse_id_list(args.prompt_ids)
        if not prompt_ids:
            parser.error("exec-backends: --prompt-ids must be a comma-separated list of token ids")
    try:
        # Provisional construction validates the request's scalar
        # fields now; the binding construction after the probe
        # resolves the eos default from the probed identity.
        StackRequest(
            prompt_ids=prompt_ids if prompt_ids is not None else (0,),
            seed=request_seed_for(args.seed, "exec:standalone"),
            max_new_tokens=args.max_new_tokens,
            stop_texts=stops,
            eos_id=args.eos_id if args.eos_id is not None else 0,
            min_tokens=args.min_tokens,
        )
    except ValueError as exc:
        print(f"exec-backends: {exc}", file=sys.stderr)
        return 2
    observations: list[dict[str, Any]] | None = None
    if args.results is not None:
        if not stops:
            parser.error("exec-backends: --results requires at least one stop text in --stops")
        try:
            with Path(args.results).open("rb") as handle:
                content = handle.read(MAX_RESULTS_BYTES + 1)
            if len(content) > MAX_RESULTS_BYTES:
                raise BudgetRefusalError("results file exceeds the size budget")
            # Wave-17 lead: read through the results loader so
            # duplicate keys, nonfinite literals, and over-deep
            # nesting meet the same discipline as every other
            # results consumer (plain json.loads accepted all three).
            doc = parse_results_bytes(content)
        except (OSError, ValueError):
            print("exec-backends: cannot read the results file", file=sys.stderr)
            return 2
        observations = _extract_observations(doc)
        if not observations:
            parser.error("exec-backends: the results file carries no observations")
    cache_prompts: dict[str, tuple[int, ...]] | None = None
    cache_args = (args.cache_cold_ids, args.cache_shared_ids, args.cache_divergent_ids)
    if any(value is not None for value in cache_args):
        if any(value is None for value in cache_args):
            parser.error(
                "exec-backends: the cache protocol needs --cache-cold-ids, "
                "--cache-shared-ids and --cache-divergent-ids together"
            )
        parsed: dict[str, tuple[int, ...]] = {}
        for key, raw in zip(
            ("cold_ids", "shared_prefix_ids", "divergent_control_ids"),
            cache_args,
            strict=True,
        ):
            ids = _parse_id_list(raw)
            if not ids:
                parser.error("exec-backends: --cache-*-ids must be comma-separated token ids")
            parsed[key] = ids
        cache_prompts = parsed
    from .doctor import _build_primary_tokenizer, _loader_failure_code

    model_dir = Path(args.model)
    try:
        if stack == VLLM_STACK:
            tokenizer = _load_hf_tokenizer(model_dir)
        else:
            tokenizer = _build_primary_tokenizer(model_dir)
        fingerprint = _tokenizer_fingerprint(model_dir)
    except Exception as exc:  # noqa: BLE001 -- loader failures map to exit 1
        print(
            f"exec-backends: tokenizer load failed: {_loader_failure_code(exc)}",
            file=sys.stderr,
        )
        return 1
    backend: ExecutionBackend
    try:
        if stack == VLLM_STACK:
            backend = VllmOfflineBackend(
                model_dir,
                tokenizer=tokenizer,
                max_model_len=getattr(args, "max_model_len", None),
                kv_cache_memory_bytes=args.kv_cache_mib * 1024 * 1024,
                hardware_class=args.hardware_class,
            )
        else:
            backend = LlamacppHttpBackend(
                args.base_url,
                api_key=args.api_key,
                gguf_path=Path(args.gguf),
                tokenizer=tokenizer,
                tokenizer_fingerprint=fingerprint,
                hardware_class=args.hardware_class,
                timeout_s=float(args.timeout)
                if getattr(args, "timeout", None) is not None
                else 120.0,
            )
    except ValueError as exc:
        print(f"exec-backends: {exc}", file=sys.stderr)
        return 2 if str(exc) == "stack_endpoint_refused" else 1

    def finish_unavailable(detail: str) -> int:
        section = serving_backends_analysis({"available": False, "detail": detail})
        doc = {"schema_version": 1, "serving_backends": section}
        try:
            # newline="" — a canonical-JSON artifact must be the
            # same bytes on every platform (RR-18 follow-up).
            out.write_text(canonical_json(doc) + "\n", encoding="utf-8", newline="")
        except OSError:
            print("exec-backends: cannot write the output artifact", file=sys.stderr)
            return 1
        print(canonical_json({"available": False, "detail": detail, "artifact": str(out)}))
        return 0

    try:
        identity = backend.probe()
    except ValueError as exc:
        return finish_unavailable(str(exc))
    plan_cells: list[dict[str, Any]] = []
    if prompt_ids is not None:
        try:
            request = StackRequest(
                prompt_ids=prompt_ids,
                seed=request_seed_for(args.seed, "exec:standalone"),
                max_new_tokens=args.max_new_tokens,
                stop_texts=stops,
                eos_id=args.eos_id if args.eos_id is not None else identity.declared_eos_ids[0],
                min_tokens=args.min_tokens,
            )
        except ValueError as exc:
            print(f"exec-backends: {exc}", file=sys.stderr)
            return 2
        plan_cells.append(
            {
                "candidate": "cli",
                "fixture": "cli",
                "request": request,
                "cache_position": "standalone",
            }
        )
    fidelity_input: dict[str, Any] | None = None
    if observations is not None:
        fidelity_input = {
            "observations": observations,
            "stop_texts": stops,
            "eos_id": args.eos_id if args.eos_id is not None else identity.declared_eos_ids[0],
            "min_tokens": args.min_tokens,
        }
    plan_descriptors = [
        {
            "candidate": cell["candidate"],
            "fixture": cell["fixture"],
            "cache_position": cell["cache_position"],
        }
        for cell in plan_cells
    ]
    if cache_prompts is not None:
        plan_descriptors.extend(
            {
                "candidate": "cache-probe",
                "fixture": f"cache-{position}",
                "cache_position": position,
            }
            for position in ("cold", "warm_repeat", "shared_prefix", "divergent_control")
        )
    try:
        sink = RecordSink(
            out,
            header={
                "kind": "exec-backends-records",
                "schema_version": 1,
                "identity": identity.as_dict(),
                "capabilities": backend.capabilities.as_dict(),
                "plan": plan_descriptors,
            },
        )
    except OSError:
        print("exec-backends: cannot write the output artifact", file=sys.stderr)
        return 1
    # The stage's decode callable is per-stack: the llama arm asks
    # the server's detokenizer (decode_ids); the vLLM arm decodes
    # through the loaded HF tokenizer, the in-process equivalent.
    if stack == VLLM_STACK:

        def decode(ids: tuple[int, ...]) -> str:
            return str(tokenizer.decode(list(ids), skip_special_tokens=False))

    else:
        decode = cast("LlamacppHttpBackend", backend).decode_ids
    try:
        stage = run_stage(
            backend,
            plan_cells=plan_cells,
            fidelity_input=fidelity_input,
            cache_prompts=cache_prompts,
            seed=args.seed,
            decode=decode,
            capabilities=backend.capabilities,
            on_record=sink.append,
        )
    except (ExecutionCancelled, ValueError) as exc:
        sink.close()
        print(f"exec-backends: run interrupted: {exc}", file=sys.stderr)
        return 1
    except OSError:
        # A journal write failure (disk full, sync error) mid-stage:
        # every record already appended was fsynced, so the journal
        # on disk stays consistent. Close the sink and refuse
        # cleanly instead of escaping as a traceback.
        sink.close()
        print("exec-backends: cannot write the output artifact", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        sink.close()
        raise

    try:
        sink.finalize({"n_records": sink.records_written})
        section: dict[str, Any] | None = None
        final_bytes = b""
        if not sink.budget_tripped:
            section = serving_backends_analysis(stage)
            doc = {"schema_version": 1, "serving_backends": section}
            final_bytes = (canonical_json(doc) + "\n").encode("utf-8")
        if section is not None and len(final_bytes) <= _MAX_RECORD_ARTIFACT_BYTES:
            tmp = out.with_name(out.name + ".tmp")
            tmp.write_bytes(final_bytes)
            tmp.replace(out)
            n_records = len(stage["records"])
            fidelity = section["fidelity"]
        else:
            # Keep the completed, bounded JSONL artifact if the section
            # projection cannot be reloaded, or if the sink declined a row.
            n_records = sink.records_written
            fidelity = aggregate_fidelity(stage["records"][:n_records])
    except OSError:
        sink.close()
        print("exec-backends: cannot write the output artifact", file=sys.stderr)
        return 1
    summary = {
        "available": stage["available"],
        "detail": stage["detail"],
        "fidelity_verdict": fidelity["verdict"],
        "n_records": n_records,
        "artifact": str(out),
    }
    print(canonical_json(summary))
    return 0
