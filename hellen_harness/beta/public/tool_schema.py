"""Preflight JSON Schema validation для ToolSpec.input_schema."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any


class ToolValidationError(ValueError):
    """Аргументы tool call не прошли JSON Schema validation."""


def _path(parent: str, key: str) -> str:
    return f"{parent}.{key}" if parent else key


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    return bool(left == right)


def _type_matches(value: Any, expected: str) -> bool | None:
    if expected == "object":
        return isinstance(value, Mapping)
    if expected == "string":
        return isinstance(value, str)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list | tuple)
    if expected == "null":
        return value is None
    return None


def _validate_type(schema: Mapping[str, Any], value: Any, path: str) -> None:
    raw_type = schema.get("type")
    if raw_type is None:
        return
    expected_types: list[str]
    if isinstance(raw_type, str):
        expected_types = [raw_type]
    elif isinstance(raw_type, list | tuple):
        expected_types = [item for item in raw_type if isinstance(item, str)]
    else:
        return
    recognized = [item for item in expected_types if _type_matches(None, item) is not None]
    if not recognized:
        return
    if not any(_type_matches(value, item) is True for item in recognized):
        expected = "|".join(recognized)
        raise ToolValidationError(
            f"arguments.{path}: expected {expected} (type)"
            if path
            else f"arguments: expected {expected} (type)"
        )


def _validate_enum(schema: Mapping[str, Any], value: Any, path: str) -> None:
    raw_enum = schema.get("enum")
    if not isinstance(raw_enum, list | tuple):
        return
    if not any(_json_equal(value, item) for item in raw_enum):
        raise ToolValidationError(
            f"arguments.{path}: value must be one of {list(raw_enum)!r} (enum)"
            if path
            else f"arguments: value must be one of {list(raw_enum)!r} (enum)"
        )


def _validate_number(schema: Mapping[str, Any], value: Any, path: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return
    minimum = schema.get("minimum")
    if isinstance(minimum, (int, float)) and not isinstance(minimum, bool) and value < minimum:
        raise ToolValidationError(f"arguments.{path}: must be >= {minimum} (minimum)")
    maximum = schema.get("maximum")
    if isinstance(maximum, (int, float)) and not isinstance(maximum, bool) and value > maximum:
        raise ToolValidationError(f"arguments.{path}: must be <= {maximum} (maximum)")


def _validate_string(schema: Mapping[str, Any], value: Any, path: str) -> None:
    if not isinstance(value, str):
        return
    min_length = schema.get("minLength")
    if isinstance(min_length, int) and not isinstance(min_length, bool) and len(value) < min_length:
        raise ToolValidationError(f"arguments.{path}: length must be >= {min_length} (minLength)")
    max_length = schema.get("maxLength")
    if isinstance(max_length, int) and not isinstance(max_length, bool) and len(value) > max_length:
        raise ToolValidationError(f"arguments.{path}: length must be <= {max_length} (maxLength)")
    pattern = schema.get("pattern")
    if isinstance(pattern, str):
        try:
            compiled = re.compile(pattern)
        except re.error:
            return
        if compiled.search(value) is None:
            raise ToolValidationError(
                f"arguments.{path}: does not match pattern {pattern!r} (pattern)"
            )


def _validate_object(
    schema: Mapping[str, Any],
    value: Mapping[str, Any],
    path: str,
    *,
    allow_reserved_description: bool,
) -> None:
    raw_required = schema.get("required")
    if isinstance(raw_required, list | tuple):
        for key in raw_required:
            if isinstance(key, str) and key not in value:
                missing_path = _path(path, key)
                raise ToolValidationError(
                    f"arguments.{missing_path}: required property is missing (required)"
                )
    raw_properties = schema.get("properties")
    properties: Mapping[str, Any] = raw_properties if isinstance(raw_properties, Mapping) else {}
    if schema.get("additionalProperties") is False:
        for key in value:
            if key not in properties:
                if allow_reserved_description and key == "description":
                    continue
                extra_path = _path(path, str(key))
                raise ToolValidationError(
                    f"arguments.{extra_path}: additional property not allowed "
                    "(additionalProperties=false)"
                )
    if (
        allow_reserved_description
        and "description" in value
        and "description" not in properties
        and not isinstance(value["description"], str)
    ):
        raise ToolValidationError("arguments.description: expected string (type)")
    for key, subschema in properties.items():
        if not isinstance(subschema, Mapping) or key not in value:
            continue
        _validate_schema(
            subschema,
            value[key],
            _path(path, str(key)),
            allow_reserved_description=allow_reserved_description,
        )


def _validate_array(
    schema: Mapping[str, Any],
    value: list[Any] | tuple[Any, ...],
    path: str,
    *,
    allow_reserved_description: bool,
) -> None:
    items = schema.get("items")
    if not isinstance(items, Mapping):
        return
    for index, item in enumerate(value):
        _validate_schema(
            items,
            item,
            f"{path}[{index}]" if path else f"[{index}]",
            allow_reserved_description=allow_reserved_description,
        )


def _validate_schema(
    schema: Mapping[str, Any],
    value: Any,
    path: str,
    *,
    allow_reserved_description: bool = True,
) -> None:
    _validate_type(schema, value, path)
    _validate_enum(schema, value, path)
    if isinstance(value, Mapping):
        _validate_object(
            schema,
            value,
            path,
            allow_reserved_description=allow_reserved_description,
        )
    elif isinstance(value, (list, tuple)):
        _validate_array(
            schema,
            value,
            path,
            allow_reserved_description=allow_reserved_description,
        )
    elif isinstance(value, str):
        _validate_string(schema, value, path)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        _validate_number(schema, value, path)


def validate_tool_arguments(
    schema: Mapping[str, Any] | None,
    arguments: Any,
    *,
    allow_reserved_description: bool = True,
) -> None:
    """Проверить arguments по поддерживаемому subset JSON Schema.

    Неизвестные keywords и malformed constraints игнорируются, чтобы schema
    не могла уронить dispatcher.
    """
    if not isinstance(schema, Mapping):
        return
    _validate_schema(
        schema,
        arguments,
        "",
        allow_reserved_description=allow_reserved_description,
    )


__all__ = ["ToolValidationError", "validate_tool_arguments"]
