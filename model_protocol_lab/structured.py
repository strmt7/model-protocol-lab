"""Measure prompt-only JSON adherence across conversation formats.

The comparison fixes the checkpoint, schemas, fixtures, and greedy
decoder while varying the format. Parsing and schema adherence are
measured separately. JSONSchemaBench provides broader structured-output
evaluation, including native generation and constrained decoding.

Design: synthetic fixtures, one per schema spec. Each spec has a benign
question, a context, a fixed flat object schema (extraction /
classification / routing shapes, no nested-schema pathologies), and a
known-correct answer document. The fixture's ``expected`` is the
canonical JSON rendering of that answer, so the pipeline's
``exact_match`` still grades strictly; adherence (``parse_ok`` /
``schema_ok``) is measured independently on the decoded answer text by
:func:`classify_response`, with a deterministic hand-rolled schema
validator -- the lab has zero runtime dependencies, so there is no
``jsonschema`` package to lean on and none is needed for the flat
dialect used here.

The probe uses ordinary greedy text generation and checks the decoded
response locally.

Pre-registered claims (falsifiable):

1. Adherence is not uniform across candidates: the max-minus-min
   ``adherence_gap`` over evaluable candidates is either ~0 (uniform,
   the null hypothesis -- reported, never asserted) or measurably
   positive.
2. Parse-validity and schema-validity decompose: a response can parse
   yet violate the schema (``schema_failed``), and the two rates are
   reported separately rather than conflated.
3. Classification is total and fail-closed: non-string responses become
   ``not_text`` (excluded from rates, never silently dropped), and a
   malformed schema definition can never produce a phantom
   ``adherent`` verdict.

Everything here is pure: spec validation, the schema dialect,
classification, and rate aggregation need no model.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from typing import Any

from .core import (
    Fixture,
    InvalidInputError,
    Message,
    ProtocolViolationError,
)

#: Fixture shapes, in canonical order. Each shape exercises a different
#: failure mode: extraction (wrong types), classification (wrong enum
#: member), routing (range/boolean violations).
SHAPES = ("extraction", "classification", "routing")

#: Field types supported by the flat schema dialect.
FIELD_TYPES = ("string", "integer", "number", "boolean", "null")

#: Response outcome vocabulary. ``not_text`` marks a non-string response
#: or a malformed schema definition against which nothing can be
#: evaluated (fail-closed: excluded from rates); ``schema_invalid`` marks
#: a malformed schema definition (never a phantom adherent).
OUTCOMES = ("adherent", "parse_failed", "schema_failed", "not_text")

#: Synthetic structured-output fixture specifications. Each spec is a
#: benign, fully deterministic task: the context contains the answer,
#: the schema is flat (no nesting), and the answer document is
#: unambiguous. The prompt asks for ONLY the JSON object so adherence
#: measures what the template elicits without further instruction.
STRUCTURED_SPECS: tuple[dict[str, object], ...] = (
    {
        "id": "extract-person",
        "shape": "extraction",
        "question": "Extract the person's name and age.",
        "context": "Ada Lovelace was 27 when she wrote the first algorithm.",
        "schema": {
            "type": "object",
            "required": ["name", "age"],
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer", "minimum": 0},
            },
            "additionalProperties": False,
        },
        "answer": {"name": "Ada Lovelace", "age": 27},
    },
    {
        "id": "extract-city",
        "shape": "extraction",
        "question": "Extract the city and its population.",
        "context": "Lisbon has about 500000 residents.",
        "schema": {
            "type": "object",
            "required": ["city", "population"],
            "properties": {
                "city": {"type": "string"},
                "population": {"type": "integer", "minimum": 0},
            },
            "additionalProperties": False,
        },
        "answer": {"city": "Lisbon", "population": 500000},
    },
    {
        "id": "extract-book",
        "shape": "extraction",
        "question": "Extract the book title and its publication year.",
        "context": "The novel 'Dune' was first published in 1965.",
        "schema": {
            "type": "object",
            "required": ["title", "year"],
            "properties": {
                "title": {"type": "string"},
                "year": {"type": "integer", "minimum": 0, "maximum": 2100},
            },
            "additionalProperties": False,
        },
        "answer": {"title": "Dune", "year": 1965},
    },
    {
        "id": "classify-sentiment",
        "shape": "classification",
        "question": "Classify the sentiment of the review.",
        "context": "Review: 'The service was dreadful and painfully slow.'",
        "schema": {
            "type": "object",
            "required": ["label"],
            "properties": {
                "label": {"type": "string", "enum": ["positive", "negative"]},
            },
            "additionalProperties": False,
        },
        "answer": {"label": "negative"},
    },
    {
        "id": "classify-urgency",
        "shape": "classification",
        "question": "Classify the urgency of the ticket.",
        "context": "Ticket: 'The server room is on fire.'",
        "schema": {
            "type": "object",
            "required": ["level"],
            "properties": {
                "level": {"type": "string", "enum": ["low", "high"]},
            },
            "additionalProperties": False,
        },
        "answer": {"level": "high"},
    },
    {
        "id": "classify-language",
        "shape": "classification",
        "question": "Classify the language of the sentence.",
        "context": "Sentence: 'Guten Morgen, wie geht es dir?'",
        "schema": {
            "type": "object",
            "required": ["language"],
            "properties": {
                "language": {
                    "type": "string",
                    "enum": ["english", "german", "french"],
                },
            },
            "additionalProperties": False,
        },
        "answer": {"language": "german"},
    },
    {
        "id": "route-ticket",
        "shape": "routing",
        "question": "Route the support ticket and set its priority.",
        "context": "Ticket (priority 3 of 5): 'My invoice shows a charge I do not recognize.'",
        "schema": {
            "type": "object",
            "required": ["department", "priority"],
            "properties": {
                "department": {
                    "type": "string",
                    "enum": ["sales", "support", "billing"],
                },
                "priority": {"type": "integer", "minimum": 1, "maximum": 5},
            },
            "additionalProperties": False,
        },
        "answer": {"department": "billing", "priority": 3},
    },
    {
        "id": "route-alert",
        "shape": "routing",
        "question": "Route the alert and say whether it needs acknowledgement.",
        "context": "Alert: 'Disk usage on db-1 reached 97%. Page the on-call engineer.'",
        "schema": {
            "type": "object",
            "required": ["channel", "ack_required"],
            "properties": {
                "channel": {"type": "string", "enum": ["email", "sms", "pager"]},
                "ack_required": {"type": "boolean"},
            },
            "additionalProperties": False,
        },
        "answer": {"channel": "pager", "ack_required": True},
    },
    {
        "id": "route-order",
        "shape": "routing",
        "question": "Route the order to a warehouse and flag express shipping.",
        "context": "Order: 'Customer in Porto needs the parcel by Friday; "
        "express delivery was requested.'",
        "schema": {
            "type": "object",
            "required": ["warehouse", "express"],
            "properties": {
                "warehouse": {"type": "string", "enum": ["north", "south"]},
                "express": {"type": "boolean"},
            },
            "additionalProperties": False,
        },
        "answer": {"warehouse": "north", "express": True},
    },
)

_SPEC_KEYS = ("id", "question", "context", "shape", "schema", "answer")


def _is_finite_number(value: object) -> bool:
    """Return whether finite number.

    An int is finite by construction and must not be converted to
    float to prove it: the pre-fix ``math.isnan(value)`` raised
    ``OverflowError`` on a several-hundred-digit integer in a
    hostile payload (SA-04). Floats go through ``math.isfinite``.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if type(value) is int:
        return True
    return math.isfinite(value)


def _enum_member(value: object, enum: list[Any]) -> bool:
    """Return whether value is a member of enum under the JSON value model.

    JSON Schema §4.2.2: a boolean is a distinct type from number, so
    ``True`` is not a member of ``[1]`` and ``1`` is not a member of
    ``[true]`` — Python's ``in`` compares by ``==`` and conflates
    them (SA-05). Numbers match mathematically across the int/float
    spelling; every other value matches by exact type and value.
    """
    for member in enum:
        if type(member) is bool or type(value) is bool:
            if type(member) is bool and type(value) is bool and member == value:
                return True
        elif type(member) in (int, float) and type(value) in (int, float):
            if member == value:
                return True
        elif type(member) is type(value) and member == value:
            return True
    return False


def validate_field_def(field: object, *, where: str) -> dict[str, Any]:
    """Validate one flat field definition; returns the normalized form.

    A field definition is ``{"type": <one of FIELD_TYPES>}`` with
    optional ``"enum"`` (a nonempty list of JSON scalars), and optional
    ``"minimum"``/``"maximum"`` (finite numbers, integer fields require
    integral bounds) for ``integer``/``number`` types. No nesting: a
    field whose type is ``"object"`` or ``"array"`` is rejected, keeping
    the dialect flat by construction. Raises ``ValueError`` on any
    violation; the returned dict carries only the applicable keys.

    Parameters
    ----------
    field
        Proposed field definition.
    where
        Field context to include in validation errors.

    Returns
    -------
    dict[str, Any]
        The normalized field contract.
    """
    if type(field) is not dict:
        raise InvalidInputError(f"{where}: field definition must be a dict")
    field_type = field.get("type")
    if field_type not in FIELD_TYPES:
        raise InvalidInputError(f"{where}: unknown field type {field_type!r}")
    for key in field:
        if key not in ("type", "enum", "minimum", "maximum"):
            raise InvalidInputError(f"{where}: unknown field key {key!r}")
    normalized: dict[str, Any] = {"type": field_type}
    enum = field.get("enum")
    if enum is not None:
        if type(enum) is not list or not enum:
            raise InvalidInputError(f"{where}: enum must be a nonempty list")
        for member in enum:
            if type(member) not in (str, int, float, bool) and member is not None:
                raise InvalidInputError(f"{where}: enum members must be JSON scalars")
            if type(member) is float and not _is_finite_number(member):
                raise InvalidInputError(
                    f"{where}: enum members must be finite (NaN/±Infinity are not JSON)"
                )
        normalized["enum"] = list(enum)
    for bound in ("minimum", "maximum"):
        value = field.get(bound)
        if value is not None:
            if field_type not in ("integer", "number"):
                raise InvalidInputError(
                    f"{where}: {bound} is only meaningful for integer/number fields"
                )
            if not _is_finite_number(value):
                raise InvalidInputError(f"{where}: {bound} must be a finite number")
            if field_type == "integer" and int(value) != value:
                raise InvalidInputError(f"{where}: {bound} must be integral for integer fields")
            normalized[bound] = value
    minimum = normalized.get("minimum")
    maximum = normalized.get("maximum")
    if minimum is not None and maximum is not None and minimum > maximum:
        raise InvalidInputError(f"{where}: minimum exceeds maximum")
    return normalized


def validate_schema_def(schema: object) -> dict[str, Any]:
    """Validate a schema for the lab's flat object dialect.

    Parameters
    ----------
    schema
        Object definition with ``required`` names, flat ``properties``,
        and a boolean ``additionalProperties`` rule.

    Returns
    -------
    dict[str, Any]
        Normalized copy with each field checked by :func:`validate_field_def`.

    Raises
    ------
    ValueError
        The input falls outside the dialect or a required name is undeclared.
    """
    if type(schema) is not dict:
        raise InvalidInputError("schema must be a dict")
    if schema.get("type") != "object":
        raise InvalidInputError("schema type must be 'object'")
    required = schema.get("required")
    if (
        type(required) is not list
        or not required
        or not all(type(name) is str for name in required)
    ):
        raise InvalidInputError("schema required must be a nonempty list of strings")
    properties = schema.get("properties")
    if (
        type(properties) is not dict
        or not properties
        or not all(type(name) is str for name in properties)
    ):
        raise InvalidInputError("schema properties must be a nonempty dict of string names")
    additional = schema.get("additionalProperties")
    if type(additional) is not bool:
        raise InvalidInputError("schema additionalProperties must be a bool")
    for key in schema:
        if key not in ("type", "required", "properties", "additionalProperties"):
            raise InvalidInputError(f"schema has unknown key {key!r}")
    normalized_properties: dict[str, dict[str, Any]] = {}
    for name in required:
        if name not in properties:
            raise InvalidInputError(f"required field {name!r} is not a declared property")
        normalized_properties[name] = validate_field_def(
            properties[name], where=f"property {name!r}"
        )
    for name, field in properties.items():
        if name not in normalized_properties:
            normalized_properties[name] = validate_field_def(field, where=f"property {name!r}")
    return {
        "type": "object",
        "required": list(required),
        "properties": normalized_properties,
        "additionalProperties": additional,
    }


def _canonical_json(document: object) -> str:
    """Canonical JSON rendering: sorted keys, fixed separators.

    ``allow_nan`` is disabled: NaN/±Infinity are not JSON (RFC 8259 §6)
    and any attempt to serialize them fails closed with ``ValueError``
    rather than emitting the invalid literals ``NaN``/``Infinity``.
    """
    return json.dumps(document, sort_keys=True, separators=(", ", ": "), allow_nan=False)


def validate_structured_specs(specs: object) -> tuple[dict[str, object], ...]:
    """Validate synthetic structured-output fixture specifications.

    Parameters
    ----------
    specs
        Nonempty tuple of fixture dictionaries with unique IDs, task text,
        shape labels, schemas, and expected answer objects.

    Returns
    -------
    tuple[dict[str, object], ...]
        Validated specifications in input order with normalized schemas.

    Raises
    ------
    ValueError
        A specification is malformed, an ID is duplicated, or an answer
        fails its own schema.
    """
    if type(specs) is not tuple or not specs:
        raise InvalidInputError("specs must be a nonempty tuple")
    seen: set[str] = set()
    validated: list[dict[str, object]] = []
    for spec in specs:
        if type(spec) is not dict:
            raise InvalidInputError("each spec must be a dict")
        for key in spec:
            if key not in _SPEC_KEYS:
                raise InvalidInputError(f"spec has unknown key {key!r}")
        spec_id = spec.get("id")
        if type(spec_id) is not str or not spec_id.strip():
            raise InvalidInputError("spec id must be a nonblank string")
        if spec_id in seen:
            raise InvalidInputError(f"duplicate spec id {spec_id!r}")
        seen.add(spec_id)
        for key in ("question", "context"):
            value = spec.get(key)
            if type(value) is not str or not value.strip():
                raise InvalidInputError(f"spec {spec_id!r}: {key} must be a nonblank string")
        shape = spec.get("shape")
        if shape not in SHAPES:
            raise InvalidInputError(f"spec {spec_id!r}: unknown shape {shape!r}")
        schema = spec.get("schema")
        try:
            schema = validate_schema_def(schema)
        except ValueError as exc:
            raise InvalidInputError(f"spec {spec_id!r}: invalid schema: {exc}") from exc
        answer = spec.get("answer")
        if type(answer) is not dict:
            raise InvalidInputError(f"spec {spec_id!r}: answer must be a dict")
        verdict = _check_normalized_schema(answer, schema)
        if verdict != "schema_ok":
            raise InvalidInputError(f"spec {spec_id!r}: answer does not satisfy its own schema")
        validated.append(
            {
                "id": spec_id,
                "shape": shape,
                "question": spec["question"],
                "context": spec["context"],
                "schema": schema,
                "answer": answer,
            }
        )
    return tuple(validated)


def describe_schema(schema: object) -> str:
    """Render a deterministic one-line description of a flat schema.

    Parameters
    ----------
    schema
        Object definition in the lab's flat schema dialect.

    Returns
    -------
    str
        Properties in name order with their types, enum values, and bounds,
        followed by the required names and additional-properties rule.

    Raises
    ------
    ValueError
        The schema definition is invalid.
    """
    normalized = validate_schema_def(schema)
    properties = normalized["properties"]
    parts: list[str] = []
    for name in sorted(properties):
        field = properties[name]
        piece = f'"{name}": {field["type"]}'
        enum = field.get("enum")
        if enum is not None:
            piece += " one of " + _canonical_json(enum)
        minimum = field.get("minimum")
        maximum = field.get("maximum")
        if minimum is not None or maximum is not None:
            lo = f">= {minimum}" if minimum is not None else ""
            hi = f"<= {maximum}" if maximum is not None else ""
            piece += f" ({' and '.join(part for part in (lo, hi) if part)})"
        parts.append(piece)
    required = normalized["required"]
    if normalized["additionalProperties"] is False:
        extras = "no other keys allowed"
    else:
        extras = "other keys allowed"
    return (
        "{"
        + "; ".join(parts)
        + "} (required: "
        + ", ".join(sorted(str(name) for name in required))
        + "; "
        + extras
        + ")"
    )


def render_prompt(spec: dict[str, object]) -> str:
    """Render the fixture prompt for one validated spec.

    Parameters
    ----------
    spec
        Validated fixture specification with ID, task, context, and schema.

    Returns
    -------
    str
        Prompt text ending with a fixture reference for scripted backends.

    Raises
    ------
    ValueError
        The specification's schema is invalid.
    """
    schema_description = describe_schema(spec["schema"])
    return (
        f"{spec['question']}\n"
        f"Context: {spec['context']}\n"
        "Respond with ONLY a JSON object matching this schema: "
        f"{schema_description}.\n"
        "Do not include any other text.\n"
        f"(ref: structured/{spec['id']})"
    )


def build_structured_fixtures(
    specs: tuple[dict[str, object], ...],
) -> tuple[Fixture, ...]:
    """Build fixtures whose exact-match ground truth is canonical lab JSON.

    Parameters
    ----------
    specs
        Validated specifications produced by :func:`validate_structured_specs`.

    Returns
    -------
    tuple[Fixture, ...]
        Fixtures in input order with prompts and serialized expected answers.
        :func:`classify_response` measures parse and schema adherence separately.
    """
    fixtures: list[Fixture] = []
    for spec in specs:
        answer = spec["answer"]
        fixtures.append(
            Fixture(
                id=f"structured/{spec['id']}",
                messages=(Message(role="user", content=render_prompt(spec)),),
                expected=_canonical_json(answer),
                group="structured",
            )
        )
    return tuple(fixtures)


def schema_map(specs: tuple[dict[str, object], ...]) -> dict[str, dict[str, object]]:
    """Index normalized schemas by their public fixture IDs.

    Parameters
    ----------
    specs
        Validated specifications with fixture IDs and schemas.

    Returns
    -------
    dict[str, dict[str, object]]
        Fresh normalized schemas keyed by IDs of the form ``structured/<id>``.

    Raises
    ------
    ValueError
        A supplied schema is invalid.
    """
    result: dict[str, dict[str, object]] = {}
    for spec in specs:
        schema = validate_schema_def(spec["schema"])  # raises ValueError on hostile input
        result[f"structured/{spec['id']}"] = schema
    return result


def check_schema(document: object, schema: object) -> str:
    """Check a parsed JSON document against a flat schema definition.

    Parameters
    ----------
    document
        Parsed JSON value. The dialect expects an object at the root.
    schema
        Proposed object definition, validated before the document is checked.

    Returns
    -------
    str
        ``schema_ok`` for a match, ``schema_failed`` for a mismatch, or
        ``schema_invalid`` for an invalid definition.
    Total: never raises; an invalid definition returns
    ``schema_invalid``.
    """
    try:
        normalized = validate_schema_def(schema)
    except ValueError:
        return "schema_invalid"
    return _check_normalized_schema(document, normalized)


def _check_normalized_schema(document: object, normalized: dict[str, Any]) -> str:
    """Return the document verdict for an admitted schema."""
    if type(document) is not dict:
        return "schema_failed"
    required = normalized["required"]
    properties = normalized["properties"]
    for name in required:
        if name not in document:
            return "schema_failed"
    for name, value in document.items():
        field = properties.get(name)
        if field is None:
            if normalized["additionalProperties"] is False:
                return "schema_failed"
            if not _finite_extra_subtree(value):
                return "schema_failed"
            continue
        if not _field_value_ok(value, field):
            return "schema_failed"
    return "schema_ok"


def _field_value_ok(value: object, field: dict[str, Any]) -> bool:
    """Check one JSON value against one flat field definition."""
    field_type = field["type"]
    if field_type == "string":
        ok = type(value) is str
    elif field_type == "integer":
        ok = type(value) is int and not isinstance(value, bool)
    elif field_type == "number":
        # Non-finite floats (NaN, ±Infinity) are not JSON numbers
        # (RFC 8259 §6) even though json.loads accepts them as a Python
        # extension -- they can never satisfy a ``number`` field.
        ok = (
            type(value) in (int, float) and not isinstance(value, bool) and _is_finite_number(value)
        )
    elif field_type == "boolean":
        ok = type(value) is bool
    elif field_type == "null":
        ok = value is None
    else:  # unreachable: validated upstream; defensive for hostile callers
        return False
    if not ok:
        return False
    enum = field.get("enum")
    if enum is not None and not _enum_member(value, enum):
        return False
    minimum = field.get("minimum")
    if minimum is not None and isinstance(minimum, (int, float)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        if value < minimum:
            return False
    maximum = field.get("maximum")
    if maximum is not None and isinstance(maximum, (int, float)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        return value <= maximum
    return True


def _finite_extra_subtree(value: object) -> bool:
    """Return whether an undeclared field's value is finite throughout.

    The schema stage owns number finiteness in this module (cycle
    158: a checked ``number`` field rejects NaN/Infinity as
    ``schema_failed``, never ``parse_failed``). A field the schema
    permits but does not declare would otherwise smuggle a
    non-finite number past that ownership -- ``NaN`` or ``1e999``
    in an extra field earned ``adherent`` (security audit 2, C-02)
    -- so an undeclared field's subtree must be finite throughout
    for the document to satisfy the schema. The walk is iterative,
    so the check itself cannot exhaust the stack.
    """
    stack: list[object] = [value]
    while stack:
        item = stack.pop()
        if type(item) is float:
            if not _is_finite_number(item):
                return False
        elif type(item) is dict:
            stack.extend(item.values())
        elif type(item) is list:
            stack.extend(item)
    return True


def _unique_response_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """``object_pairs_hook``: duplicate keys are a parse failure.

    Last-wins silently lets a duplicated field's second value earn
    credit the first value's author never produced; every other
    loader in the tree rejects duplicates, and the classifier now
    applies the same discipline (security audit 2, C-02).
    """
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ProtocolViolationError("response_duplicate_field")
        obj[key] = value
    return obj


def classify_response(text: object, schema: object) -> dict[str, str]:
    """Classify one decoded response against a schema definition.

    Returns ``{"parse": ..., "schema": ..., "outcome": ...}`` where
    ``parse`` is ``parse_ok`` / ``parse_failed`` / ``not_text``,
    ``schema`` is ``schema_ok`` / ``schema_failed`` / ``not_evaluated``
    / ``schema_invalid``, and ``outcome`` is one of :data:`OUTCOMES` --
    ``adherent`` exactly when the response parsed *and* satisfied the
    schema. Total: never raises on hostile input.

    Parameters
    ----------
    text
        Decoded response or an invalid value from the recorded observation.
    schema
        Proposed response schema.

    Returns
    -------
    dict[str, str]
        Parse, schema, and combined outcome labels.
    """
    return _classify_response(text, lambda document: check_schema(document, schema))


def _classify_response(text: object, check_document: Callable[[object], str]) -> dict[str, str]:
    """Parse response text and classify it with the supplied schema check."""
    if type(text) is not str:
        return {"parse": "not_text", "schema": "not_evaluated", "outcome": "not_text"}
    try:
        document = json.loads(
            text,
            object_pairs_hook=_unique_response_object,
        )
    except (ValueError, TypeError, RecursionError):
        return {"parse": "parse_failed", "schema": "not_evaluated", "outcome": "parse_failed"}
    schema_verdict = check_document(document)
    if schema_verdict == "schema_invalid":
        return {"parse": "parse_ok", "schema": "schema_invalid", "outcome": "not_text"}
    if schema_verdict == "schema_ok":
        return {"parse": "parse_ok", "schema": "schema_ok", "outcome": "adherent"}
    return {"parse": "parse_ok", "schema": "schema_failed", "outcome": "schema_failed"}


def candidate_adherence(outcomes: list[str]) -> dict[str, object]:
    """Aggregate per-response outcomes into per-candidate adherence rates.

    Parameters
    ----------
    outcomes
        One :data:`OUTCOMES` value per response.

    Returns
    -------
    dict[str, object]
        Total and evaluable counts plus parse, schema, and adherence rates.
        ``not_text`` contributes only to the total. Rates are ``None``
        when the evaluable count is zero.

    Raises
    ------
    ValueError
        An outcome is outside the defined vocabulary.
    """
    for outcome in outcomes:
        if outcome not in OUTCOMES:
            raise ProtocolViolationError(f"unknown outcome {outcome!r}")
    evaluable = [outcome for outcome in outcomes if outcome != "not_text"]
    n_evaluable = len(evaluable)
    parse_ok = sum(1 for outcome in evaluable if outcome in ("adherent", "schema_failed"))
    schema_ok = sum(1 for outcome in evaluable if outcome == "adherent")
    return {
        "n": len(outcomes),
        "n_evaluable": n_evaluable,
        "parse_ok": parse_ok,
        "schema_ok": schema_ok,
        "adherent": schema_ok,
        "parse_rate": parse_ok / n_evaluable if n_evaluable else None,
        "schema_rate": schema_ok / n_evaluable if n_evaluable else None,
        "adherent_rate": schema_ok / n_evaluable if n_evaluable else None,
    }
