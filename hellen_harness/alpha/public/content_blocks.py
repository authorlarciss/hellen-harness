"""Multimodal ContentBlocks: text, blob-ref, tool call/result."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from hellen_storage.psi.contracts.alpha import BlobRef

from hellen_harness.alpha.public.tools import ToolCall, ToolResult


@dataclass(frozen=True, slots=True)
class TextBlock:
    """Текстовый блок."""

    text: str

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("text block requires non-empty text")


@dataclass(frozen=True, slots=True, init=False)
class BlobRefBlock:
    """Ссылка на BlobRef из storage; bytes/base64 не хранятся."""

    blob_ref: BlobRef

    def __init__(
        self,
        blob_ref: BlobRef | None = None,
        *,
        sha256: str | None = None,
        media_type: str | None = None,
        size: int | None = None,
    ) -> None:
        if blob_ref is None:
            if sha256 is None or media_type is None or size is None:
                raise ValueError("blob_ref block requires blob_ref or sha256/media_type/size")
            blob_ref = BlobRef(sha256=sha256, media_type=media_type, size=size)
        elif sha256 is not None or media_type is not None or size is not None:
            raise ValueError("blob_ref block accepts either blob_ref or fields")
        if not isinstance(blob_ref, BlobRef):
            raise ValueError("blob_ref block requires BlobRef")
        object.__setattr__(self, "blob_ref", blob_ref)

    @property
    def sha256(self) -> str:
        return self.blob_ref.sha256

    @property
    def content_hash(self) -> str:
        return self.blob_ref.content_hash

    @property
    def media_type(self) -> str:
        return self.blob_ref.media_type

    @property
    def size(self) -> int:
        return self.blob_ref.size

    @property
    def uri(self) -> str:
        return f"blob://{self.blob_ref.sha256}"


@dataclass(frozen=True, slots=True, init=False)
class ToolCallBlock:
    """Блок tool call в контенте."""

    tool_call: ToolCall

    def __init__(
        self,
        tool_call: ToolCall | None = None,
        *,
        call: ToolCall | None = None,
    ) -> None:
        value = tool_call if tool_call is not None else call
        if value is None or (tool_call is not None and call is not None):
            raise ValueError("tool call block requires exactly one ToolCall")
        if not isinstance(value, ToolCall):
            raise ValueError("tool call block requires ToolCall")
        object.__setattr__(self, "tool_call", value)

    @property
    def call(self) -> ToolCall:
        return self.tool_call


@dataclass(frozen=True, slots=True, init=False)
class ToolResultBlock:
    """Блок tool result в контенте."""

    tool_result: ToolResult

    def __init__(
        self,
        tool_result: ToolResult | None = None,
        *,
        result: ToolResult | None = None,
    ) -> None:
        value = tool_result if tool_result is not None else result
        if value is None or (tool_result is not None and result is not None):
            raise ValueError("tool result block requires exactly one ToolResult")
        if not isinstance(value, ToolResult):
            raise ValueError("tool result block requires ToolResult")
        object.__setattr__(self, "tool_result", value)

    @property
    def result(self) -> ToolResult:
        return self.tool_result


type ContentBlock = TextBlock | BlobRefBlock | ToolCallBlock | ToolResultBlock


def _tool_call_to_data(call: ToolCall) -> dict[str, Any]:
    return {
        "id": call.id,
        "name": call.name,
        "arguments": dict(call.arguments),
        "description": call.description,
    }


def _tool_call_from_data(data: Mapping[str, Any]) -> ToolCall:
    description = data.get("description")
    if description is not None and not isinstance(description, str):
        raise ValueError("tool_call description must be a string or None")
    return ToolCall(
        id=str(data["id"]),
        name=str(data["name"]),
        arguments=dict(data.get("arguments", {})),
        description=description,
    )


def _tool_result_to_data(result: ToolResult) -> dict[str, Any]:
    return {
        "call_id": result.call_id,
        "name": result.name,
        "ok": result.ok,
        "output": result.output,
        "error": result.error,
        "status": result.status.value,
        "error_code": result.error_code,
    }


def _tool_result_from_data(data: Mapping[str, Any]) -> ToolResult:
    return ToolResult(
        call_id=str(data.get("call_id", "")),
        name=str(data.get("name", "")),
        ok=bool(data.get("ok", True)),
        output=data.get("output"),
        error=None if data.get("error") is None else str(data["error"]),
        status=data.get("status", "ok"),
        error_code=(None if data.get("error_code") is None else str(data["error_code"])),
    )


def block_to_data(block: ContentBlock) -> dict[str, Any]:
    """Сериализовать ContentBlock в JSON-совместимый dict."""
    if isinstance(block, TextBlock):
        return {"type": "text", "text": block.text}
    if isinstance(block, BlobRefBlock):
        return {
            "type": "blob_ref",
            "sha256": block.sha256,
            "media_type": block.media_type,
            "size": block.size,
        }
    if isinstance(block, ToolCallBlock):
        return {"type": "tool_call", "tool_call": _tool_call_to_data(block.tool_call)}
    if isinstance(block, ToolResultBlock):
        return {
            "type": "tool_result",
            "tool_result": _tool_result_to_data(block.tool_result),
        }
    raise ValueError(f"unsupported content block {block!r}")


def block_from_data(data: Mapping[str, Any]) -> ContentBlock:
    """Восстановить ContentBlock из dict, отвергая неизвестные/битые данные."""
    if not isinstance(data, Mapping):
        raise ValueError("content block data must be an object")
    kind = data.get("type")
    if kind == "text":
        return TextBlock(text=str(data.get("text", "")))
    if kind in {"blob_ref", "blob", "image_ref"}:
        nested = data.get("blob_ref")
        if isinstance(nested, Mapping):
            return BlobRefBlock(
                sha256=str(nested["sha256"]),
                media_type=str(nested["media_type"]),
                size=int(nested["size"]),
            )
        if "data" in data or "base64" in data:
            raise ValueError("blob_ref block must not carry bytes/base64")
        return BlobRefBlock(
            sha256=str(data["sha256"]),
            media_type=str(data["media_type"]),
            size=int(data["size"]),
        )
    if kind == "tool_call":
        raw = data.get("tool_call", data.get("call"))
        if not isinstance(raw, Mapping):
            raise ValueError("tool_call block requires tool_call object")
        return ToolCallBlock(_tool_call_from_data(raw))
    if kind == "tool_result":
        raw = data.get("tool_result", data.get("result"))
        if not isinstance(raw, Mapping):
            raise ValueError("tool_result block requires tool_result object")
        return ToolResultBlock(_tool_result_from_data(raw))
    raise ValueError(f"unknown content block type {kind!r}")


def blocks_to_data(blocks: Iterable[ContentBlock]) -> list[dict[str, Any]]:
    return [block_to_data(block) for block in blocks]


def blocks_from_data(data: Iterable[Mapping[str, Any]]) -> tuple[ContentBlock, ...]:
    return tuple(block_from_data(item) for item in data)


def blocks_from_prompt(prompt: str) -> tuple[ContentBlock, ...]:
    """Собрать blocks из legacy prompt (пустой prompt → пустой tuple)."""
    if not prompt.strip():
        return ()
    return (TextBlock(text=prompt),)


def blocks_from_tool_results(results: Iterable[ToolResult]) -> tuple[ContentBlock, ...]:
    return tuple(ToolResultBlock(tool_result=result) for result in results)


def build_blocks(
    prompt: str = "",
    *,
    tool_results: Iterable[ToolResult] = (),
) -> tuple[ContentBlock, ...]:
    """Собрать content blocks из prompt + tool results."""
    return blocks_from_prompt(prompt) + blocks_from_tool_results(tool_results)


# Алиасы для внешнего кода.
serialize_blocks = blocks_to_data
deserialize_blocks = blocks_from_data

__all__ = [
    "BlobRefBlock",
    "ContentBlock",
    "TextBlock",
    "ToolCallBlock",
    "ToolResultBlock",
    "block_from_data",
    "block_to_data",
    "blocks_from_data",
    "blocks_from_prompt",
    "blocks_from_tool_results",
    "blocks_to_data",
    "build_blocks",
    "deserialize_blocks",
    "serialize_blocks",
]
