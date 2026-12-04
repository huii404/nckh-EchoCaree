"""Prototype RSS news fetcher and TTS text cleaner for Vietnamese news."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import html
from html.parser import HTMLParser
import re
import threading
from email.utils import parsedate_to_datetime
from time import monotonic
import xml.etree.ElementTree as ET

import httpx

RSS_FEEDS: dict[str, dict[str, str]] = {
    "vnexpress": {
        "tin-moi": "https://vnexpress.net/rss/tin-moi-nhat.rss",
        "suc-khoe": "https://vnexpress.net/rss/suc-khoe.rss",
        "thoi-su": "https://vnexpress.net/rss/thoi-su.rss",
        "khoa-hoc": "https://vnexpress.net/rss/khoa-hoc.rss",
    },
    "tuoitre": {
        "tin-moi": "https://tuoitre.vn/rss/tin-moi-nhat.rss",
        "suc-khoe": "https://tuoitre.vn/rss/suc-khoe.rss",
        "thoi-su": "https://tuoitre.vn/rss/thoi-su.rss",
    },
    "dantri": {
        "tin-moi": "https://dantri.com.vn/rss/home.rss",
        "suc-khoe": "https://dantri.com.vn/rss/suc-khoe.rss",
    },
}

_TAG_RE = re.compile(r"<[^>]+>")
_SPACE_RE = re.compile(r"\s+")
_CACHE_LOCK = threading.Lock()
_NEWS_CACHE: dict[tuple[str, str, int], tuple[float, list["NewsItem"]]] = {}
_CACHE_TTL_SEC = 90.0


@dataclass(frozen=True)
class NewsItem:
    title: str
    summary: str
    link: str
    published_at: str
    source: str

    def to_tts_text(self) -> str:
        if self.summary:
            return f"{self.title}. {self.summary}"
        return self.title


def clean_html_text(raw: str) -> str:
    """Strip HTML tags and unescape entities so TTS reads cleanly."""
    unescaped = html.unescape(raw or "")
    no_tags = _TAG_RE.sub(" ", unescaped)
    return _SPACE_RE.sub(" ", no_tags).strip()


def parse_rss_xml(xml_text: str, source: str = "vnexpress", limit: int = 5) -> list[NewsItem]:
    """Parse RSS 2.0 or Atom feeds, including feeds that use XML namespaces."""
    root = ET.fromstring(xml_text)
    items: list[NewsItem] = []
    nodes = [node for node in root.iter() if node.tag.rsplit("}", 1)[-1].casefold() in {"item", "entry"}]
    for node in nodes:
        fields = {child.tag.rsplit("}", 1)[-1].casefold(): child for child in node}
        title_node = fields.get("title")
        title = clean_html_text("".join(title_node.itertext()) if title_node is not None else "")
        summary_node = fields.get("description")
        if summary_node is None:
            summary_node = fields.get("summary")
        if summary_node is None:
            summary_node = fields.get("content")
        summary = clean_html_text("".join(summary_node.itertext()) if summary_node is not None else "")
        link_node = fields.get("link")
        link = (link_node.text or "").strip() if link_node is not None else ""
        if link_node is not None and not link:
            link = next((value for key, value in link_node.attrib.items() if key.casefold() == "href"), "")
        date_node = fields.get("pubdate")
        if date_node is None:
            date_node = fields.get("published")
        if date_node is None:
            date_node = fields.get("updated")
        pub_date = ("".join(date_node.itertext()).strip() if date_node is not None else "")
        if title:
            items.append(NewsItem(title=title, summary=summary, link=link, published_at=pub_date, source=source))
    def published_timestamp(item: NewsItem) -> float:
        try:
            return parsedate_to_datetime(item.published_at).timestamp()
        except (TypeError, ValueError, OverflowError):
            try:
                return datetime.fromisoformat(item.published_at.replace("Z", "+00:00")).timestamp()
            except (TypeError, ValueError, OverflowError):
                return 0
    items.sort(key=published_timestamp, reverse=True)
    return items[:max(1, limit)]


def fetch_rss_news(source: str = "vnexpress", category: str = "tin-moi", limit: int = 5, timeout: float = 10.0) -> list[NewsItem]:
    """Fetch and parse live Vietnamese news from public RSS feeds (with 5-min in-memory cache)."""
    cache_key = (source, category, limit)
    with _CACHE_LOCK:
        cached = _NEWS_CACHE.get(cache_key)
        if cached and cached[1] and (monotonic() - cached[0]) < _CACHE_TTL_SEC:
            return cached[1]

    feeds = RSS_FEEDS.get(source, RSS_FEEDS["vnexpress"])
    url = feeds.get(category) or next(iter(feeds.values()))
    headers = {"User-Agent": "EchoCare-v2-NewsReader/0.1 (+local-research)"}
    # The local app may inherit a disabled placeholder proxy; public RSS feeds
    # are fetched directly so that proxy settings do not make every feed empty.
    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers, trust_env=False) as client:
        response = client.get(url)
        response.raise_for_status()
    items = parse_rss_xml(response.text, source=source, limit=limit)
    if items:
        with _CACHE_LOCK:
            _NEWS_CACHE[cache_key] = (monotonic(), items)
    else:
        with _CACHE_LOCK:
            _NEWS_CACHE.pop(cache_key, None)
    return items


class _ParagraphParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._in_p = False
        self._buffer: list[str] = []
        self.paragraphs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "p":
            self._in_p = True
            self._buffer.clear()

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "p" and self._in_p:
            text = _SPACE_RE.sub(" ", "".join(self._buffer)).strip()
            if len(text) >= 25:
                self.paragraphs.append(text)
            self._in_p = False
            self._buffer.clear()

    def handle_data(self, data: str) -> None:
        if self._in_p:
            self._buffer.append(data)


def extract_article_paragraphs(html_text: str, max_paragraphs: int = 10) -> list[str]:
    """Extract readable body paragraphs from an article HTML page."""
    parser = _ParagraphParser()
    parser.feed(html.unescape(html_text or ""))
    return parser.paragraphs[:max_paragraphs]


def extract_article_content(html_text: str, max_paragraphs: int = 10) -> tuple[list[str], bool]:
    """Return article paragraphs and whether additional paragraphs were omitted."""
    parser = _ParagraphParser()
    parser.feed(html.unescape(html_text or ""))
    return parser.paragraphs[:max_paragraphs], len(parser.paragraphs) > max_paragraphs


def fetch_article_text(url: str, max_paragraphs: int = 10, timeout: float = 10.0) -> list[str]:
    """Download an article URL and extract main paragraphs for TTS reading."""
    headers = {"User-Agent": "EchoCare-v2-NewsReader/0.1 (+local-research)"}
    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers, trust_env=False) as client:
        response = client.get(url)
        response.raise_for_status()
    return extract_article_paragraphs(response.text, max_paragraphs=max_paragraphs)
