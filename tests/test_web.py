"""Tests for web_fetch (agentmeshai.tools.web).

No real network access anywhere: the SSRF guard (`_check_fetchable`/
`_is_disallowed_address`) is tested directly against IP-literal URLs,
which `socket.getaddrinfo` resolves locally with no DNS lookup; the
"happy path" fetch behavior is tested by monkeypatching the fetcher's
own opener with a canned in-memory response, the same way the rest of
this repo fakes the Anthropic client rather than hitting a real API.
"""

from __future__ import annotations

import io
import urllib.error
from email.message import Message
from typing import Optional

import pytest

from agentmeshai.registry import ToolRegistry
from agentmeshai.tools.web import (
    WebFetcher,
    WebFetchError,
    _check_fetchable,
    _is_disallowed_address,
    register_web_tools,
)


def _headers(content_type: str) -> Message:
    msg = Message()
    msg["Content-Type"] = content_type
    return msg


class _FakeResponse:
    """Stands in for what `urllib.request.OpenerDirector.open` returns."""

    def __init__(
        self,
        body: bytes,
        *,
        status: int = 200,
        content_type: str = "text/plain",
        url: Optional[str] = None,
    ) -> None:
        self._body = body
        self.status = status
        self.headers = _headers(content_type)
        self._url = url

    def read(self, amount: int = -1) -> bytes:
        if amount is None or amount < 0:
            data, self._body = self._body, b""
        else:
            data, self._body = self._body[:amount], self._body[amount:]
        return data

    def geturl(self) -> Optional[str]:
        return self._url

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *exc_info: object) -> bool:
        return False


def _fake_http_error(
    url: str, code: int, body: bytes, *, content_type: str = "text/html"
) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        url, code, "error", _headers(content_type), io.BytesIO(body)
    )


# ---------------------------------------------------------------------------
# The SSRF guard — pure functions, no network
# ---------------------------------------------------------------------------


def test_is_disallowed_address_rejects_loopback() -> None:
    assert _is_disallowed_address("127.0.0.1") is True


def test_is_disallowed_address_rejects_private_ranges() -> None:
    assert _is_disallowed_address("10.0.0.5") is True
    assert _is_disallowed_address("172.16.0.5") is True
    assert _is_disallowed_address("192.168.1.1") is True


def test_is_disallowed_address_rejects_link_local_metadata_address() -> None:
    # The canonical cloud-metadata SSRF target.
    assert _is_disallowed_address("169.254.169.254") is True


def test_is_disallowed_address_accepts_a_public_address() -> None:
    assert _is_disallowed_address("8.8.8.8") is False


def test_is_disallowed_address_rejects_an_unresolvable_host() -> None:
    assert _is_disallowed_address("this-host-does-not-exist.invalid") is True


def test_check_fetchable_rejects_non_http_schemes() -> None:
    with pytest.raises(WebFetchError, match="only http/https"):
        _check_fetchable("ftp://8.8.8.8/file")
    with pytest.raises(WebFetchError, match="only http/https"):
        _check_fetchable("file:///etc/passwd")


def test_check_fetchable_rejects_a_url_with_no_host() -> None:
    with pytest.raises(WebFetchError, match="no host"):
        _check_fetchable("http:///path")


def test_check_fetchable_rejects_a_private_host() -> None:
    with pytest.raises(WebFetchError, match="does not resolve to a public address"):
        _check_fetchable("http://127.0.0.1/admin")


def test_check_fetchable_accepts_a_public_http_url() -> None:
    _check_fetchable("http://8.8.8.8/")  # must not raise


# ---------------------------------------------------------------------------
# fetch() — happy paths, via a monkeypatched opener (no real network)
# ---------------------------------------------------------------------------


def test_fetch_refuses_a_disallowed_url_before_ever_opening_it(monkeypatch) -> None:
    fetcher = WebFetcher()

    def fail_if_called(request, timeout=None):
        raise AssertionError("must not attempt a request for a refused URL")

    monkeypatch.setattr(fetcher._opener, "open", fail_if_called)

    with pytest.raises(WebFetchError):
        fetcher.fetch("http://169.254.169.254/latest/meta-data/")


def test_fetch_strips_html_to_plain_text(monkeypatch) -> None:
    fetcher = WebFetcher()
    html = b"<html><head><style>.x{}</style></head><body><h1>Hi</h1><p>there</p></body></html>"
    monkeypatch.setattr(
        fetcher._opener,
        "open",
        lambda request, timeout=None: _FakeResponse(
            html, content_type="text/html", url="http://example.com/"
        ),
    )

    result = fetcher.fetch("http://example.com/")

    assert result["status_code"] == 200
    assert result["content_type"] == "text/html"
    assert result["content"] == "Hi there"
    assert result["error"] is None
    assert result["truncated"] is False


def test_fetch_drops_script_and_style_content(monkeypatch) -> None:
    fetcher = WebFetcher()
    html = b"<html><body><script>evil()</script>Real text<style>body{color:red}</style></body></html>"
    monkeypatch.setattr(
        fetcher._opener,
        "open",
        lambda request, timeout=None: _FakeResponse(html, content_type="text/html"),
    )

    result = fetcher.fetch("http://example.com/")

    assert "evil()" not in result["content"]
    assert "color:red" not in result["content"]
    assert "Real text" in result["content"]


def test_fetch_passes_through_plain_text_and_json_undecorated(monkeypatch) -> None:
    fetcher = WebFetcher()
    monkeypatch.setattr(
        fetcher._opener,
        "open",
        lambda request, timeout=None: _FakeResponse(
            b'{"ok": true}', content_type="application/json"
        ),
    )

    result = fetcher.fetch("http://example.com/api")

    assert result["content"] == '{"ok": true}'


def test_fetch_reports_non_text_content_as_a_placeholder(monkeypatch) -> None:
    fetcher = WebFetcher()
    monkeypatch.setattr(
        fetcher._opener,
        "open",
        lambda request, timeout=None: _FakeResponse(
            b"\x89PNG\r\n...", content_type="image/png"
        ),
    )

    result = fetcher.fetch("http://example.com/logo.png")

    assert "non-text content" in result["content"]
    assert "image/png" in result["content"]


def test_fetch_truncates_long_text(monkeypatch) -> None:
    fetcher = WebFetcher(max_output_chars=50)
    monkeypatch.setattr(
        fetcher._opener,
        "open",
        lambda request, timeout=None: _FakeResponse(
            ("x" * 500).encode(), content_type="text/plain"
        ),
    )

    result = fetcher.fetch("http://example.com/")

    assert result["truncated"] is True
    assert "truncated" in result["content"]
    assert len(result["content"]) < 500


def test_fetch_caps_raw_response_bytes_read(monkeypatch) -> None:
    fetcher = WebFetcher(max_response_bytes=10)
    monkeypatch.setattr(
        fetcher._opener,
        "open",
        lambda request, timeout=None: _FakeResponse(
            b"0123456789ABCDEFGHIJ", content_type="text/plain"
        ),
    )

    result = fetcher.fetch("http://example.com/")

    assert result["truncated"] is True
    assert result["content"].startswith("0123456789")


def test_fetch_reports_an_http_error_status_without_raising(monkeypatch) -> None:
    fetcher = WebFetcher()
    monkeypatch.setattr(
        fetcher._opener,
        "open",
        lambda request, timeout=None: (_ for _ in ()).throw(
            _fake_http_error("http://example.com/missing", 404, b"not found")
        ),
    )

    result = fetcher.fetch("http://example.com/missing")

    assert result["status_code"] == 404
    assert result["error"] is None  # an HTTP-level outcome, not a failed request


def test_fetch_reports_a_connection_failure_as_an_error_field(monkeypatch) -> None:
    fetcher = WebFetcher()

    def raise_url_error(request, timeout=None):
        raise urllib.error.URLError("Connection refused")

    monkeypatch.setattr(fetcher._opener, "open", raise_url_error)

    result = fetcher.fetch("http://example.com/")

    assert result["status_code"] is None
    assert result["final_url"] is None
    assert "Connection refused" in result["error"]


# ---------------------------------------------------------------------------
# register_web_tools / registry integration
# ---------------------------------------------------------------------------


def test_register_web_tools_registers_web_fetch() -> None:
    registry = ToolRegistry()
    register_web_tools(registry)

    names = {schema["name"] for schema in registry.to_anthropic_tools()}
    assert "web_fetch" in names


def test_web_fetch_tool_is_callable_through_the_registry(monkeypatch) -> None:
    registry = ToolRegistry()
    fetcher = register_web_tools(registry)
    monkeypatch.setattr(
        fetcher._opener,
        "open",
        lambda request, timeout=None: _FakeResponse(b"hello", content_type="text/plain"),
    )

    result = registry.get("web_fetch")(url="http://example.com/")

    assert result["content"] == "hello"


def test_web_fetch_tool_raises_for_a_disallowed_url_through_the_registry() -> None:
    registry = ToolRegistry()
    register_web_tools(registry)

    with pytest.raises(WebFetchError):
        registry.get("web_fetch")(url="http://127.0.0.1/")
