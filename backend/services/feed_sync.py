"""Synchronisation d'un flux RSS, réutilisable par l'API et le worker."""

from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from html import unescape
import logging
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

from sqlalchemy import select

from core.database import SessionLocal
from models import Feed, Item

logger = logging.getLogger(__name__)
FETCH_INTERVAL = timedelta(minutes=30)


def _clean_html(value: str) -> str:
    return re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", value))).strip()


def _entry_text(entry: ET.Element, *names: str) -> str:
    for name in names:
        element = entry.find(name)
        if element is not None and element.text:
            return element.text.strip()
    return ""


def _parse_date(value: str) -> datetime:
    try:
        parsed = parsedate_to_datetime(value)
        return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed
    except (TypeError, ValueError):
        return datetime.now(UTC)


def _existing_item(feed_id: int, guid: str) -> bool:
    with SessionLocal() as session:
        return session.scalar(
            select(Item.id).where(
                Item.feed_id == feed_id,
                Item.guid == guid[:512],
            )
        ) is not None


def sync_feed(feed: Feed | int) -> int:
    """Récupère un flux et enregistre ses nouveaux articles.

    Met à jour l'état de synchronisation même en cas d'erreur, puis relance
    l'erreur pour permettre à l'appelant (API/worker) de la traiter.
    """
    feed_id = feed.id if isinstance(feed, Feed) else feed
    with SessionLocal() as session:
        current = session.get(Feed, feed_id)
        if current is None:
            raise ValueError(f"Flux {feed_id} introuvable.")
        feed_url = current.url

    try:
        request = Request(feed_url, headers={"User-Agent": "Lingorank/1.0"})
        with urlopen(request, timeout=20) as response:
            root = ET.fromstring(response.read())

        channel = root.find("channel")
        entries = root.findall(".//item") if channel is not None else root.findall(
            ".//{http://www.w3.org/2005/Atom}entry"
        )
        added = 0
        for entry in entries:
            guid = _entry_text(entry, "guid", "{http://www.w3.org/2005/Atom}id")
            link = _entry_text(entry, "link", "{http://www.w3.org/2005/Atom}link")
            if not link:
                atom_link = entry.find("{http://www.w3.org/2005/Atom}link")
                link = atom_link.get("href", "") if atom_link is not None else ""
            title = _entry_text(entry, "title", "{http://www.w3.org/2005/Atom}title")
            if not guid:
                guid = link or title
            if not guid or not title or _existing_item(feed_id, guid):
                continue

            summary = _entry_text(
                entry,
                "description",
                "content:encoded",
                "{http://www.w3.org/2005/Atom}summary",
                "{http://www.w3.org/2005/Atom}content",
            )
            author = _entry_text(
                entry, "author", "{http://www.w3.org/2005/Atom}author"
            )
            published = _entry_text(entry, "pubDate", "published", "updated")
            with SessionLocal.begin() as session:
                session.add(
                    Item(
                        feed_id=feed_id,
                        guid=guid[:512],
                        url=link or None,
                        title=title,
                        content=_clean_html(summary) or None,
                        author=author or None,
                        published_at=_parse_date(published),
                    )
                )
            added += 1
    except (HTTPError, URLError, TimeoutError, OSError, ET.ParseError) as error:
        with SessionLocal.begin() as session:
            current = session.get(Feed, feed_id)
            if current is not None:
                current.last_error = str(error)[:2000]
                current.error_count += 1
                current.next_fetch_at = datetime.now(UTC) + FETCH_INTERVAL
        raise
    else:
        now = datetime.now(UTC)
        with SessionLocal.begin() as session:
            current = session.get(Feed, feed_id)
            if current is not None:
                current.last_fetched_at = now
                current.last_error = None
                current.error_count = 0
                current.next_fetch_at = now + FETCH_INTERVAL
        logger.info("%s: %d nouvel(s) item(s)", feed_url, added)
        return added
