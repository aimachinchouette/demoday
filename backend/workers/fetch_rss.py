"""Fetch RSS feeds and save new items in the database.

Run from backend/: uv run python -m workers.fetch_rss
"""

from urllib.error import HTTPError, URLError
import logging
import xml.etree.ElementTree as ET

from sqlalchemy import select

from core.database import SessionLocal
from models import Feed
from services.feed_sync import sync_feed

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    with SessionLocal() as session:
        feeds = list(session.scalars(select(Feed).order_by(Feed.id)))

    for feed in feeds:
        try:
            sync_feed(feed.id)
        except (HTTPError, URLError, TimeoutError, OSError, ET.ParseError) as error:
            logger.exception("Échec du flux %s: %s", feed.url, error)


if __name__ == "__main__":
    main()
