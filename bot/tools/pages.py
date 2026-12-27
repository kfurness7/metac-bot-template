"""
The page reader: opens one address and returns its text.

It tries the site directly, then asks Exa or Tavily for a copy if the site refuses or
the page only works with JavaScript. Full text stays in memory so the guards can check
that a quote really appears on the page.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import re
import unicodedata
from dataclasses import dataclass
from urllib.parse import urlsplit

from bot.tools.search import SearchError, Searcher
from bot.tools.web import Browser, OffLimits, WebError, check_url

logger = logging.getLogger(__name__)

SHOWN_CHARACTERS = 8_000  # about 2,000 tokens, roughly a quarter of a cent on flex
WINDOW = 500
PDF_PAGES = 60
KEPT_CHARACTERS = 1_500_000


@dataclass
class ReadPage:
    url: str
    title: str
    text: str
    published: str | None = None
    via: str = "direct"

    def shown(self, find: str | None = None, limit: int = SHOWN_CHARACTERS) -> str:
        """The start of the page, or the parts around the words in `find`."""
        text = self.text
        if len(text) <= limit:
            return text
        if find and (pieces := _windows(text, find, limit)):
            return pieces
        note = f"No match for '{find}' on this page. " if find else ""
        return (
            f"{text[:limit].rstrip()}\n[{note}Showing the first {limit:,} of {len(text):,} "
            "characters. Read it again with 'find' to see the part you need.]"
        )


def _windows(text: str, find: str, limit: int) -> str:
    terms = [term.strip() for term in find.split("|") if len(term.strip()) >= 2]
    if not terms:
        return ""
    lowered = text.lower()
    spans: list[list[int]] = []
    for term in terms:
        start = 0
        for _ in range(8):
            at = lowered.find(term.lower(), start)
            if at < 0:
                break
            spans.append([max(0, at - WINDOW), min(len(text), at + len(term) + WINDOW)])
            start = at + len(term)
    if not spans:
        return ""
    merged: list[list[int]] = []
    for span in sorted(spans):
        if merged and span[0] <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], span[1])
        else:
            merged.append(span)
    pieces, used = [], 0
    for start, end in merged:
        piece = text[start:end].strip()
        if used + len(piece) > limit:
            pieces.append(piece[: max(0, limit - used)])
            break
        pieces.append(piece)
        used += len(piece)
    return "\n[...]\n".join(p for p in pieces if p)


def _tidy(text: str) -> str:
    # PDFs often store "fi" as one character, which would break every later text match.
    text = unicodedata.normalize("NFKC", text[: 2 * KEPT_CHARACTERS])
    text = text.replace("\x00", "").replace("\r", "\n")
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    return re.sub(r"\n\s*\n\s*(\n\s*)+", "\n\n", text).strip()[:KEPT_CHARACTERS]


def _from_html(body: bytes, url: str) -> tuple[str, str, str | None]:
    import trafilatura
    from bs4 import BeautifulSoup

    title, published, text = "", None, ""
    try:
        found = trafilatura.bare_extraction(
            body,
            url=url,
            include_tables=True,
            include_comments=False,
            include_links=False,
            favor_recall=True,
            with_metadata=True,
        )
        if found is not None:
            data = found if isinstance(found, dict) else found.as_dict()
            title = data.get("title") or ""
            published = data.get("date")
            text = data.get("text") or ""
    except Exception as error:  # trafilatura can raise almost anything on broken pages
        logger.info("Main text extraction failed: %s", type(error).__name__)

    # Official data pages are often mostly tables, which the step above can drop.
    soup = BeautifulSoup(body, "lxml")
    if not title and soup.title and soup.title.string:
        title = soup.title.string.strip()
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "form"]):
        tag.decompose()
    everything = _tidy(soup.get_text("\n"))
    text = _tidy(text)
    if len(text) < 400 or len(everything) > 6 * len(text):
        tables = []
        for table in soup.find_all("table")[:12]:
            for row in table.find_all("tr")[:80]:
                cells = [c.get_text(" ", strip=True) for c in row.find_all(["th", "td"])]
                if any(cells):
                    tables.append(" | ".join(cells))
        extra = "\n".join(tables)
        if extra and extra[:200] not in text:
            text = f"{text}\n\nTables on this page:\n{extra}".strip()
        if len(text) < 400:
            text = everything
    return title, text, published


def _from_pdf(body: bytes) -> tuple[str, str]:
    import pypdf

    reader = pypdf.PdfReader(io.BytesIO(body))
    pages = []
    for number, page in enumerate(reader.pages[:PDF_PAGES], start=1):
        pages.append(f"[page {number}]\n{page.extract_text() or ''}")
    title = ""
    if reader.metadata and reader.metadata.title:
        title = str(reader.metadata.title)
    if len(reader.pages) > PDF_PAGES:
        pages.append(f"[{len(reader.pages) - PDF_PAGES} more pages not read]")
    return title, _tidy("\n".join(pages))


def _decode(body: bytes, charset: str | None) -> str:
    for name in (charset, "utf-8", "latin-1"):
        if not name:
            continue
        try:
            return body.decode(name)
        except (UnicodeDecodeError, LookupError):
            continue
    return body.decode("utf-8", errors="replace")


class PageReader:
    def __init__(self, browser: Browser, searcher: Searcher | None = None):
        self._browser = browser
        self._searcher = searcher
        self._cache: dict[str, asyncio.Task[ReadPage]] = {}

    async def read(self, url: str) -> ReadPage:
        """Read an address once per run. Questions that share a source share the copy."""
        key = check_url(url, self._browser._allow_private)
        task = self._cache.get(key)
        if task is None or (task.done() and (task.cancelled() or task.exception())):
            task = asyncio.create_task(self._read(key))
            self._cache[key] = task
        return await asyncio.shield(task)

    async def _read(self, url: str) -> ReadPage:
        problem = "the page had no readable text"
        try:
            page = await self._browser.get(url)
            result = await self._extract(page.url, page.content_type, page.body, page.charset)
            if len(result.text) >= 200:
                return result
        except OffLimits:  # it leads to a page we don't read, and so might any copy
            raise
        except WebError as error:
            problem = str(error)

        if self._searcher is not None:
            try:
                saved = await self._searcher.saved_copy(url)
            except SearchError as error:
                logger.info("No saved copy: %s", error)
            else:
                if len(saved.text) >= 200:
                    return ReadPage(
                        url=url,
                        title=saved.title,
                        text=_tidy(saved.text),
                        published=saved.published,
                        via="saved copy",
                    )
        raise WebError(problem)

    async def _extract(
        self, url: str, content_type: str, body: bytes, charset: str | None
    ) -> ReadPage:
        name = urlsplit(url).path.rsplit("/", 1)[-1]
        if body[:5] == b"%PDF-" or "application/pdf" in content_type:
            try:
                async with asyncio.timeout(60):
                    title, text = await asyncio.to_thread(_from_pdf, body)
            except Exception as error:  # broken PDFs fail in many different ways
                raise WebError(f"couldn't read the PDF ({type(error).__name__})") from None
            return ReadPage(url, title or name, text)
        if "json" in content_type:
            text = _decode(body, charset)
            try:
                text = json.dumps(json.loads(text), indent=0, ensure_ascii=False)
            except json.JSONDecodeError:
                pass
            return ReadPage(url, name, _tidy(text))
        if "html" in content_type or b"<html" in body[:2000].lower():
            try:
                async with asyncio.timeout(40):
                    title, text, published = await asyncio.to_thread(_from_html, body, url)
            except Exception as error:
                raise WebError(f"couldn't read the page ({type(error).__name__})") from None
            return ReadPage(url, title or name, text, published)
        if content_type.startswith("text/") or "csv" in content_type or "xml" in content_type:
            return ReadPage(url, name, _tidy(_decode(body, charset)))
        raise WebError(f"this kind of file can't be read ({content_type or 'unknown type'})")
