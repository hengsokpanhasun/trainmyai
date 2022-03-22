"""
Web search + crawl.

Fetching is behind a `Fetcher` interface so the crawler and search are fully
testable offline (inject a fake). A real urllib-backed fetcher is included for
actual use; it is never exercised by the tests.
"""
from __future__ import annotations

import re
import urllib.parse
import urllib.request
from html import unescape
from typing import Protocol


class Fetcher(Protocol):
    def fetch(self, url: str) -> str: ...


class UrllibFetcher:
    """Real fetcher. Uses a generic client name and never sends personal data."""

    def __init__(self, timeout: float = 15.0):
        self.timeout = timeout

    def fetch(self, url: str) -> str:
        req = urllib.request.Request(url, headers={"User-Agent": "TrainMyAI-crawler/1.0"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
            charset = resp.headers.get_content_charset() or "utf-8"
            return resp.read().decode(charset, errors="replace")


_TAG = re.compile(r"<[^>]+>")
_SCRIPT = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.I | re.S)
_WS = re.compile(r"\s+")
_HREF = re.compile(r'href=["\']([^"\'#]+)["\']', re.I)


def html_to_text(html: str) -> str:
    html = _SCRIPT.sub(" ", html)
    text = _TAG.sub(" ", html)
    return _WS.sub(" ", unescape(text)).strip()


def extract_links(html: str, base_url: str) -> list[str]:
    out, seen = [], set()
    for m in _HREF.finditer(html):
        href = m.group(1)
        if href.startswith(("mailto:", "javascript:", "tel:")):
            continue
        absu = urllib.parse.urljoin(base_url, href)
        if absu.startswith("http") and absu not in seen:
            seen.add(absu)
            out.append(absu)
    return out


def _domain(url: str) -> str:
    return urllib.parse.urlparse(url).netloc


def crawl(seeds: list[str], fetcher: Fetcher, *, max_pages: int = 10,
          max_depth: int = 2, same_domain: bool = True) -> list[dict]:
    """Breadth-first crawl with page/depth/domain budgets. Returns extracted pages."""
    allowed = {_domain(s) for s in seeds}
    queue: list[tuple[str, int]] = [(s, 0) for s in seeds]
    visited: set[str] = set()
    pages: list[dict] = []

    while queue and len(pages) < max_pages:
        url, depth = queue.pop(0)
        if url in visited:
            continue
        visited.add(url)
        try:
            html = fetcher.fetch(url)
        except Exception:
            continue
        links = extract_links(html, url)
        pages.append({"url": url, "text": html_to_text(html), "links": links, "depth": depth})
        if depth < max_depth:
            for link in links:
                if same_domain and _domain(link) not in allowed:
                    continue
                if link not in visited:
                    queue.append((link, depth + 1))
    return pages


class SearchProvider(Protocol):
    def results(self, query: str, limit: int) -> list[str]: ...


class DuckDuckGoHTML:
    """Parse the no-JS DuckDuckGo results page for result URLs (via the Fetcher)."""

    ENDPOINT = "https://html.duckduckgo.com/html/?q="
    _RESULT = re.compile(r'<a[^>]+class="result__a"[^>]+href="([^"]+)"', re.I)

    def __init__(self, fetcher: Fetcher):
        self.fetcher = fetcher

    def results(self, query: str, limit: int = 5) -> list[str]:
        html = self.fetcher.fetch(self.ENDPOINT + urllib.parse.quote(query))
        urls = []
        for m in self._RESULT.finditer(html):
            href = urllib.parse.unquote(m.group(1))
            # DDG wraps targets in a redirect with uddg=<real>
            q = urllib.parse.urlparse(href).query
            real = urllib.parse.parse_qs(q).get("uddg", [href])[0]
            urls.append(real)
            if len(urls) >= limit:
                break
        return urls


def search_and_read(query: str, provider: SearchProvider, fetcher: Fetcher,
                    limit: int = 3) -> list[dict]:
    """Search, then fetch and extract text from each result."""
    out = []
    for url in provider.results(query, limit):
        try:
            out.append({"url": url, "text": html_to_text(fetcher.fetch(url))})
        except Exception:
            continue
    return out
