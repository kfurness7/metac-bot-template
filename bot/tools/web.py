"""
Safe web access for pages the bot didn't choose itself.

The bot opens addresses suggested by a model that has been reading untrusted pages,
so this refuses anything that isn't on the public internet. On a GitHub machine that
matters: private addresses there can hand out information about the machine itself.
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit, urlunsplit

import aiohttp
from aiohttp.abc import AbstractResolver
from aiohttp.resolver import ThreadedResolver

from bot import settings

# Looks public but answers as the machine's own cloud service. GitHub's machines run on
# Azure, so this one matters.
INTERNAL_ADDRESSES = {"168.63.129.16"}
MAX_REDIRECTS = 5
MAX_BYTES = 12_000_000


class WebError(Exception):
    """The page couldn't be read. The message is safe to show the model."""


class OffLimits(WebError):
    """An address the bot won't open, so it mustn't get the page from anyone else either."""


def is_public(address: str) -> bool:
    try:
        ip = ipaddress.ip_address(address.split("%")[0])
    except ValueError:
        return False
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        ip = mapped
    return ip.is_global and not ip.is_multicast and str(ip) not in INTERNAL_ADDRESSES


class PublicOnlyResolver(AbstractResolver):
    """Looks up names, then drops every address that isn't public."""

    def __init__(self) -> None:
        self._inner = ThreadedResolver()

    async def resolve(self, host, port=0, family=socket.AF_INET):
        found = await self._inner.resolve(host, port, family)
        allowed = [entry for entry in found if is_public(entry["host"])]
        if not allowed:
            raise OSError(f"{host} isn't a public address")
        return allowed

    async def close(self) -> None:
        await self._inner.close()


def on_blocked_site(url: str) -> bool:
    host = (urlsplit(url).hostname or "").lower().rstrip(".")
    return any(host == site or host.endswith("." + site) for site in settings.BLOCKED_SITES)


def refuse_blocked_site(url: str) -> None:
    if on_blocked_site(url):
        raise OffLimits("Metaculus pages can't be read, so use other sources")


def check_url(url: str, allow_private: bool = False) -> str:
    """Return a cleaned address, or raise OffLimits saying why it isn't allowed."""
    url = url.strip().strip("<>\"'")
    if "://" not in url:
        url = "https://" + url
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"}:
        raise OffLimits("only http and https pages can be read")
    if not parts.hostname or parts.username or parts.password:
        raise OffLimits("that isn't a normal web address")
    refuse_blocked_site(url)
    if not allow_private:
        try:
            port = parts.port
        except ValueError:
            raise OffLimits("that isn't a normal web address") from None
        if port not in {None, 80, 443, 8080, 8443}:
            raise OffLimits("that port isn't allowed")
        host = parts.hostname.strip("[]")
        looks_numeric = host.replace(".", "").isdigit() or ":" in host or host.startswith("0x")
        if looks_numeric and not is_public(host):
            raise OffLimits("that address isn't on the public internet")
        if "." not in host and ":" not in host:
            raise OffLimits("that address isn't on the public internet")
    return urlunsplit((parts.scheme, parts.netloc, parts.path or "/", parts.query, ""))


@dataclass
class Page:
    url: str
    content_type: str
    body: bytes
    charset: str | None


class Browser:
    def __init__(self, allow_private: bool = False, use_proxy: bool = False):
        """Both options are for tests only. GitHub's machines need neither."""
        self._allow_private = allow_private
        self._use_proxy = use_proxy
        self._session: aiohttp.ClientSession | None = None

    async def __aenter__(self) -> "Browser":
        resolver = None if self._allow_private else PublicOnlyResolver()
        self._session = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(resolver=resolver, limit=20, limit_per_host=4),
            headers={
                "User-Agent": settings.BOT_USER_AGENT,
                "Accept": "text/html,application/pdf,application/json,text/csv,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
            },
            cookie_jar=aiohttp.DummyCookieJar(),
            trust_env=self._use_proxy,
            max_field_size=32_768,
        )
        return self

    async def __aexit__(self, *_: object) -> None:
        if self._session:
            await self._session.close()

    async def get(
        self,
        url: str,
        *,
        params: dict | None = None,
        timeout: float = 25,
        max_bytes: int = MAX_BYTES,
    ) -> Page:
        """Fetch one address. Every redirect is checked as strictly as the first."""
        assert self._session is not None, "use the browser inside 'async with'"
        current = check_url(url, self._allow_private)
        try:
            async with asyncio.timeout(timeout):
                for _ in range(MAX_REDIRECTS + 1):
                    async with self._session.get(
                        current, params=params, allow_redirects=False
                    ) as response:
                        if response.status in {301, 302, 303, 307, 308}:
                            target = response.headers.get("Location")
                            if not target:
                                raise WebError("the page redirects to nowhere")
                            current = check_url(urljoin(current, target), self._allow_private)
                            params = None
                            continue
                        if response.status != 200:
                            raise WebError(f"the site answered with error {response.status}")
                        body = b""
                        async for chunk in response.content.iter_chunked(65_536):
                            body += chunk
                            if len(body) > max_bytes:
                                raise WebError("the page is too large to read")
                        return Page(
                            url=current,
                            content_type=response.headers.get("Content-Type", "").lower(),
                            body=body,
                            charset=response.charset,
                        )
                raise WebError("the page redirects too many times")
        except TimeoutError:
            raise WebError("the site took too long to answer") from None
        except (aiohttp.ClientError, OSError, ValueError, LookupError) as error:
            raise WebError(f"couldn't reach the site ({type(error).__name__})") from None
