"""Read-only image access: read_image.

Lets an agent see an image directly — a screenshot, a diagram, a UI
mockup checked into the repo — as an actual image the model looks at,
not an unreadable pile of bytes. The one tool in this repository whose
result isn't text: `ToolResult.result` is a small, plain,
JSON-serializable dict (``{"type": "image", "media_type": ...,
"data": "<base64>"}``), recognized by `agentmeshai.agent`'s tool-result
rendering (``_render_tool_result_content``) and turned into a real
``image`` content block sent to the model — everywhere else in the
agent loop (logging, caching, replay) treats it exactly like any other
tool result, since it is still just a plain dict.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Union

from ..models import ToolSchema
from ..registry import ToolRegistry
from .filesystem import PathTraversalError

__all__ = [
    "DEFAULT_MAX_IMAGE_BYTES",
    "SUPPORTED_IMAGE_MEDIA_TYPES",
    "ImageTooLargeError",
    "ImageTools",
    "UnsupportedImageTypeError",
    "register_image_tools",
]

#: Media types the Messages API accepts for an ``image`` content block —
#: JPEG, PNG, GIF (first frame only; animations aren't supported), and
#: WebP — keyed by lowercase file extension (without the dot).
SUPPORTED_IMAGE_MEDIA_TYPES = {
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "png": "image/png",
    "gif": "image/gif",
    "webp": "image/webp",
}

#: The Claude API's own hard ceiling is 10MB, base64-encoded, per image.
#: Base64 expands raw bytes by roughly 4/3, so capping the *raw* file at
#: this size leaves real headroom (~6.7MB base64) rather than cutting it
#: close to a limit this tool doesn't independently re-derive.
DEFAULT_MAX_IMAGE_BYTES = 5_000_000


class UnsupportedImageTypeError(ValueError):
    """Raised for a file extension outside `SUPPORTED_IMAGE_MEDIA_TYPES`."""


class ImageTooLargeError(ValueError):
    """Raised when a file exceeds ``max_image_bytes`` — checked from the
    file's on-disk size before it is read into memory at all, not just
    before the (already-read) result is returned."""


class ImageTools:
    """Reads an image file and returns it as an API-ready content block.

    Attributes:
        project_root: Directory every path is resolved and sandboxed
            against — the same guarantee `FileEditingTools` provides.
        max_image_bytes: Cap on the raw file size `read_image` will
            encode — see `DEFAULT_MAX_IMAGE_BYTES`.
    """

    def __init__(
        self,
        project_root: Union[str, Path],
        *,
        max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
    ) -> None:
        """Create the tool, sandboxed to ``project_root``.

        Args:
            project_root: Directory every path must resolve inside of.
            max_image_bytes: Cap on the raw file size read and encoded.
        """
        self.project_root = Path(project_root).resolve()
        self.max_image_bytes = max_image_bytes

    def _resolve(self, path: str) -> Path:
        """Resolve ``path`` against the project root, refusing escape.

        Args:
            path: A path, relative or absolute, as supplied by the model.

        Returns:
            The resolved, absolute path.

        Raises:
            PathTraversalError: If the resolved path is not inside
                :attr:`project_root`.
        """
        candidate = (self.project_root / path).resolve()
        try:
            candidate.relative_to(self.project_root)
        except ValueError:
            raise PathTraversalError(
                f"Refusing to read {path!r}: it resolves to {candidate}, "
                f"which is outside the project root {self.project_root}."
            ) from None
        return candidate

    def read_image(self, path: str) -> dict[str, Any]:
        """Read an image file and return it as an image content block.

        Args:
            path: Path to the image file, relative to the project root.

        Returns:
            ``{"type": "image", "media_type": "image/...", "data":
            "<base64>"}`` — recognized by the agent loop and rendered as
            a real ``image`` content block the model sees directly, not
            stringified base64 JSON. See this module's own docstring.

        Raises:
            PathTraversalError: If ``path`` escapes the project root.
            FileNotFoundError: If nothing exists at the resolved path.
            UnsupportedImageTypeError: If the file's extension isn't one
                of `SUPPORTED_IMAGE_MEDIA_TYPES` (jpg/jpeg, png, gif,
                webp — what the Messages API accepts for an image
                content block).
            ImageTooLargeError: If the file is larger than
                :attr:`max_image_bytes`.
        """
        resolved = self._resolve(path)
        if not resolved.exists():
            raise FileNotFoundError(f"No such file: {path!r} (resolved to {resolved}).")

        extension = resolved.suffix.lower().lstrip(".")
        media_type = SUPPORTED_IMAGE_MEDIA_TYPES.get(extension)
        if media_type is None:
            supported = ", ".join(sorted(set(SUPPORTED_IMAGE_MEDIA_TYPES.values())))
            raise UnsupportedImageTypeError(
                f"Refusing to read {path!r}: {extension!r} is not a "
                f"supported image type (supported: {supported})."
            )

        size = resolved.stat().st_size
        if size > self.max_image_bytes:
            raise ImageTooLargeError(
                f"Refusing to read {path!r}: {size} bytes exceeds the "
                f"{self.max_image_bytes}-byte cap."
            )

        data = base64.standard_b64encode(resolved.read_bytes()).decode("ascii")
        return {"type": "image", "media_type": media_type, "data": data}


def register_image_tools(
    registry: ToolRegistry,
    project_root: Union[str, Path],
    *,
    max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
    replace: bool = False,
) -> ImageTools:
    """Register read_image on ``registry``.

    Args:
        registry: Registry to register into.
        project_root: Directory every path is sandboxed to.
        max_image_bytes: Cap on the raw file size `read_image` will
            encode.
        replace: Passed through to `registry.register`.

    Returns:
        The `ImageTools` instance backing the registered tool.
    """
    tools = ImageTools(project_root, max_image_bytes=max_image_bytes)

    registry.register(
        ToolSchema(
            name="read_image",
            description=(
                "Read an image file (jpg/jpeg, png, gif, webp) and see it "
                "directly, as an actual image rather than raw bytes — use "
                "this for a screenshot, diagram, or UI mockup in the "
                "project. Read-only, sandboxed to the project root."
            ),
            params={
                "path": {
                    "type": "string",
                    "description": (
                        "Path to the image file, relative to the project root."
                    ),
                },
            },
            required=["path"],
        ),
        tools.read_image,
        replace=replace,
    )

    return tools
