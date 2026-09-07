"""Tests for read_image (agentmeshai.tools.image).

No real API call anywhere — these test the tool's own file-reading/
encoding/validation logic in isolation. Coverage for how its result gets
turned into a real `image` content block the model sees lives in
tests/test_agent.py (`_render_tool_result_content`, `_is_image_result`,
and an end-to-end `Agent.run()` case going through the real request
validator every test in this suite already runs against).
"""

from __future__ import annotations

import base64

import pytest

from agentmeshai.registry import ToolRegistry
from agentmeshai.tools.filesystem import PathTraversalError
from agentmeshai.tools.image import (
    ImageTooLargeError,
    ImageTools,
    UnsupportedImageTypeError,
    register_image_tools,
)

# The smallest possible PNG (a 1x1 transparent pixel) — real, valid bytes,
# not a placeholder, so base64-decoding it back out is a meaningful check.
_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
)


def test_read_image_returns_the_expected_shape(tmp_path) -> None:
    (tmp_path / "logo.png").write_bytes(_TINY_PNG)
    tools = ImageTools(tmp_path)

    result = tools.read_image("logo.png")

    assert result["type"] == "image"
    assert result["media_type"] == "image/png"
    assert base64.b64decode(result["data"]) == _TINY_PNG


@pytest.mark.parametrize(
    "filename,expected_media_type",
    [
        ("a.jpg", "image/jpeg"),
        ("a.jpeg", "image/jpeg"),
        ("a.png", "image/png"),
        ("a.gif", "image/gif"),
        ("a.webp", "image/webp"),
        ("a.PNG", "image/png"),  # extension matching is case-insensitive
    ],
)
def test_read_image_maps_every_supported_extension(
    tmp_path, filename, expected_media_type
) -> None:
    (tmp_path / filename).write_bytes(_TINY_PNG)
    tools = ImageTools(tmp_path)

    result = tools.read_image(filename)

    assert result["media_type"] == expected_media_type


def test_read_image_refuses_an_unsupported_extension(tmp_path) -> None:
    (tmp_path / "figure.svg").write_bytes(b"<svg></svg>")
    tools = ImageTools(tmp_path)

    with pytest.raises(UnsupportedImageTypeError):
        tools.read_image("figure.svg")


def test_read_image_refuses_path_traversal(tmp_path) -> None:
    outside = tmp_path.parent / "outside.png"
    outside.write_bytes(_TINY_PNG)
    tools = ImageTools(tmp_path)

    with pytest.raises(PathTraversalError):
        tools.read_image("../outside.png")


def test_read_image_raises_file_not_found(tmp_path) -> None:
    tools = ImageTools(tmp_path)

    with pytest.raises(FileNotFoundError):
        tools.read_image("missing.png")


def test_read_image_refuses_a_file_over_the_size_cap(tmp_path) -> None:
    (tmp_path / "big.png").write_bytes(b"\x00" * 1000)
    tools = ImageTools(tmp_path, max_image_bytes=500)

    with pytest.raises(ImageTooLargeError):
        tools.read_image("big.png")


def test_read_image_allows_a_file_exactly_at_the_size_cap(tmp_path) -> None:
    (tmp_path / "exact.png").write_bytes(b"\x00" * 500)
    tools = ImageTools(tmp_path, max_image_bytes=500)

    result = tools.read_image("exact.png")  # must not raise

    assert result["media_type"] == "image/png"


def test_register_image_tools_registers_read_image() -> None:
    registry = ToolRegistry()
    register_image_tools(registry, "/tmp")

    names = {schema["name"] for schema in registry.to_anthropic_tools()}
    assert "read_image" in names


def test_read_image_tool_is_callable_through_the_registry(tmp_path) -> None:
    (tmp_path / "shot.png").write_bytes(_TINY_PNG)
    registry = ToolRegistry()
    register_image_tools(registry, tmp_path)

    result = registry.get("read_image")(path="shot.png")

    assert result["type"] == "image"
    assert result["media_type"] == "image/png"
