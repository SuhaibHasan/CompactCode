"""Read-only web access: web_fetch.

Lets an agent read a URL's content directly — checking library docs, an
API reference, a GitHub issue — rather than having no way to see
anything outside the project directory at all. Built on the standard
library only (`urllib.request`, `html.parser`), matching this
repository's stance on adding new hard dependencies for one tool: see
`context_optimizer`'s own dependencies, the only ones this repo already
carries for that reason.

Unlike `read_file`/`glob_files`/`search_text`, a URL is not sandboxed to
the project root — it can't be, by nature. What `fetch` does instead is
a basic SSRF guard (see `_check_fetchable`): only http/https, and only a
hostname that resolves exclusively to public addresses, refusing (for
one concrete example) a crafted URL pointing at a cloud metadata
endpoint or the machine's own loopback interface. This is not gated
behind approval by default, for the same reason `run_command` isn't:
`run_command` can already reach the network today (`curl ...`), so this
tool doesn't introduce a new capability class, just a structured,
truncated, read-only way to do part of what a shell command already
could.
"""

from __future__ import annotations

import ipaddress
import socket
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from typing import Any, Optional

from ..models import ToolSchema
from ..registry import ToolRegistry

__all__ = [
    "DEFAULT_MAX_OUTPUT_CHARS",
    "DEFAULT_MAX_RESPONSE_BYTES",
    "DEFAULT_TIMEOUT",
    "WebFetchError",
    "WebFetcher",
    "register_web_tools",
]

#: Seconds allowed for the whole request (connect + read) by default.
DEFAULT_TIMEOUT = 15.0

#: Raw response bytes read before giving up on the rest — a large or
#: unbounded body (a video, a huge dataset) is never fully downloaded
#: just to extract its first few paragraphs of text.
DEFAULT_MAX_RESPONSE_BYTES = 2_000_000

#: Extracted text over this many characters is truncated before being
#: returned — the same stopgap `run_command`'s own output cap is, ahead
#: of the context optimizer actually compressing it.
DEFAULT_MAX_OUTPUT_CHARS = 20_000

#: Redirects are followed (each hop re-checked by `_check_fetchable` —
#: see `_SafeRedirectHandler`) up to urllib's own default limit before
#: `urllib.error.HTTPError: HTTP Error 310` gives up on our behalf.
_ALLOWED_SCHEMES = frozenset({"http", "https"})

#: Content types decoded and returned as text. Anything else becomes a
#: placeholder string — this framework's tool results are text fed back
#: to the model, the same reason an MCP tool's non-text content becomes
#: one (see docs/mcp.md).
_TEXTLIKE_TYPES = frozenset(
    {
        "application/json",
        "application/xml",
        "application/xhtml+xml",
        "application/javascript",
        "application/x-javascript",
    }
)


class WebFetchError(ValueError):
    """Raised before any request is made: a disallowed scheme, a URL with
    no host, or a host that resolves only to a private/loopback/
    link-local/reserved address (the SSRF guard — see `_check_fetchable`).

    Never raised for an ordinary HTTP-level outcome (a 404, a timeout, a
    connection refused) — `WebFetcher.fetch` reports those as an ordinary
    result instead, the same way `run_command` returns a nonzero exit
    code rather than raising for one.
    """


class _TextExtractor(HTMLParser):
    """Strips tags, `<script>`/`<style>` content included, leaving
    readable plain text — deliberately not a full HTML-to-Markdown
    conversion, just enough for a model to read the page's actual
    content instead of markup soup."""

    def __init__(self) -> None:
        super().__init__()
        self._chunks: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        if tag in ("script", "style"):
            self._skip_depth += 1
        elif not self._skip_depth:
            # A space at every tag boundary, not just block-level ones —
            # collapsed along with the rest of the whitespace in
            # get_text(), but without it two adjacent inline text nodes
            # split by a tag (`<h1>Hi</h1><p>there</p>`) would otherwise
            # run together as "Hithere".
            self._chunks.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style") and self._skip_depth:
            self._skip_depth -= 1
        elif not self._skip_depth:
            self._chunks.append(" ")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self._chunks.append(data)

    def get_text(self) -> str:
        # Collapse runs of whitespace left by stripped tags/indentation —
        # markup's own formatting whitespace isn't the page's content.
        return " ".join("".join(self._chunks).split())


def _is_disallowed_address(host: str) -> bool:
    """Whether ``host`` fails the SSRF guard: unresolvable, or every
    address it resolves to is private/loopback/link-local/reserved/
    multicast/unspecified.

    Checked against *every* address a hostname resolves to, not just the
    first — a host with both a public and a private A record is refused
    rather than trusting that only the "safe" one gets connected to.
    """
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return True  # unresolvable -- refuse rather than fail oddly downstream
    for info in infos:
        raw_address = info[4][0]
        try:
            address = ipaddress.ip_address(raw_address)
        except ValueError:
            return True
        if (
            address.is_private
            or address.is_loopback
            or address.is_link_local
            or address.is_reserved
            or address.is_multicast
            or address.is_unspecified
        ):
            return True
    return False


def _check_fetchable(url: str) -> None:
    """Refuse ``url`` outright if it fails the SSRF guard.

    Not a complete SSRF defense — DNS can still change between this
    check and the actual connection (a TOCTOU gap inherent to checking a
    hostname rather than pinning a resolved address) — but closes the
    common case (a literal internal/metadata address, an obviously
    non-http(s) scheme) cheaply, with no new dependency.
    """
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in _ALLOWED_SCHEMES:
        raise WebFetchError(
            f"Refusing to fetch {url!r}: only http/https URLs are allowed, "
            f"not {parsed.scheme!r}."
        )
    if not parsed.hostname:
        raise WebFetchError(f"Refusing to fetch {url!r}: no host in the URL.")
    if _is_disallowed_address(parsed.hostname):
        raise WebFetchError(
            f"Refusing to fetch {url!r}: {parsed.hostname!r} does not "
            "resolve to a public address."
        )


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Applies `_check_fetchable` to every redirect target, not just the
    original URL — otherwise the SSRF guard would only ever see the
    first hop, and a server could redirect anywhere it liked from there.
    Actual redirect-following (method/header handling, the hop-count
    ceiling) stays `urllib`'s own — this only adds the check in front of
    it."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D102
        _check_fetchable(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _is_textlike(content_type: str) -> bool:
    return content_type.startswith("text/") or content_type in _TEXTLIKE_TYPES


class WebFetcher:
    """Fetches a URL and returns its content as plain text.

    Attributes:
        timeout: Seconds allowed for the whole request.
        max_response_bytes: Raw bytes read before giving up on the rest.
        max_output_chars: Cap applied to the extracted text.
    """

    def __init__(
        self,
        *,
        timeout: float = DEFAULT_TIMEOUT,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
    ) -> None:
        self.timeout = timeout
        self.max_response_bytes = max_response_bytes
        self.max_output_chars = max_output_chars
        self._opener = urllib.request.build_opener(_SafeRedirectHandler)

    def fetch(self, url: str) -> dict[str, Any]:
        """Fetch ``url`` and return its content as plain text.

        Args:
            url: The URL to fetch. Must be http/https and resolve to a
                public address — see `_check_fetchable`.

        Returns:
            A dict with ``url`` (as given), ``final_url`` (after any
            redirects, ``None`` if the request never got a response at
            all), ``status_code`` (``None`` likewise), ``content_type``,
            ``content`` (extracted plain text for HTML, decoded as-is for
            other text-like types, a placeholder string for anything
            else — see `_is_textlike`), ``truncated` (the response body
            or the extracted text was cut), and ``error`` (``None``
            unless the request failed before producing any response —
            a timeout, a DNS failure, a connection refused).

        Raises:
            WebFetchError: If ``url`` fails the SSRF guard, checked
                before any request is made and again on every redirect
                hop this call follows.
        """
        _check_fetchable(url)
        request = urllib.request.Request(
            url, headers={"User-Agent": "agentmeshai-web-fetch/1.0"}
        )
        try:
            response = self._opener.open(request, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            with exc:
                return self._result(url, exc, exc.code)
        except WebFetchError:
            raise  # an SSRF-guard refusal on a redirect hop -- never swallowed
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            return {
                "url": url,
                "final_url": None,
                "status_code": None,
                "content_type": None,
                "content": "",
                "truncated": False,
                "error": str(exc),
            }
        with response:
            return self._result(url, response, response.status)

    def _result(self, url: str, response: Any, status_code: int) -> dict[str, Any]:
        content_type = response.headers.get_content_type() if response.headers else ""
        charset = (
            response.headers.get_content_charset() if response.headers else None
        ) or "utf-8"
        final_url = response.geturl() if hasattr(response, "geturl") else url

        raw = response.read(self.max_response_bytes + 1)
        body_truncated = len(raw) > self.max_response_bytes
        raw = raw[: self.max_response_bytes]

        if not _is_textlike(content_type):
            return {
                "url": url,
                "final_url": final_url,
                "status_code": status_code,
                "content_type": content_type,
                "content": f"[non-text content, content-type: {content_type or 'unknown'}]",
                "truncated": False,
                "error": None,
            }

        text = raw.decode(charset, errors="replace")
        if content_type == "text/html":
            extractor = _TextExtractor()
            extractor.feed(text)
            text = extractor.get_text()

        text_truncated = len(text) > self.max_output_chars
        if text_truncated:
            cut = len(text) - self.max_output_chars
            text = text[: self.max_output_chars] + f"\n... [truncated {cut} characters]"

        return {
            "url": url,
            "final_url": final_url,
            "status_code": status_code,
            "content_type": content_type,
            "content": text,
            "truncated": body_truncated or text_truncated,
            "error": None,
        }


def register_web_tools(
    registry: ToolRegistry,
    *,
    timeout: float = DEFAULT_TIMEOUT,
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
    replace: bool = False,
) -> WebFetcher:
    """Register web_fetch on ``registry``.

    Args:
        registry: Registry to register into.
        timeout: Seconds allowed per request.
        max_output_chars: Cap on the extracted text `fetch` returns.
        replace: Passed through to `registry.register`.

    Returns:
        The `WebFetcher` instance backing the registered tool.
    """
    fetcher = WebFetcher(timeout=timeout, max_output_chars=max_output_chars)

    registry.register(
        ToolSchema(
            name="web_fetch",
            description=(
                "Fetch a URL and return its content as plain text (HTML "
                "is stripped to readable text; non-text content becomes "
                "a placeholder). Read-only, http/https only, refuses a "
                "host that doesn't resolve to a public address. Use this "
                "to check documentation, an API reference, or an issue "
                "page — not for downloading binary files."
            ),
            params={
                "url": {
                    "type": "string",
                    "description": "The http/https URL to fetch.",
                },
            },
            required=["url"],
        ),
        fetcher.fetch,
        replace=replace,
    )

    return fetcher
