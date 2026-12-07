"""Insert repeatable development data.

Run from backend/:
    uv run python -m scripts.seed_test_data

The test user's password is "TestPassword123!". Do not use this script in
production.
"""

from datetime import UTC, datetime, timedelta

from sqlalchemy import select

from core.database import SessionLocal
from core.security import hash_password
from models import Feed, Item, Subscription, User

TEST_EMAIL = "test@example.com"
TEST_PASSWORD = "TestPassword123!"
SECOND_TEST_EMAIL = "reader@example.com"
SECOND_TEST_PASSWORD = "ReaderPassword123!"

RSS_FEEDS = (
    ("https://feeds.bbci.co.uk/news/world/rss.xml", "BBC News - World", "https://www.bbc.com/news/world"),
    ("https://pubmed.ncbi.nlm.nih.gov/rss/search/1ZyzHXV_xuJOd0kQ3458Z8wmbMyyC3nWgIQwSppZwWi9mSmQlz/?limit=15&utm_campaign=pubmed-2&fc=20261201054144", "PubMed", "https://pubmed.ncbi.nlm.nih.gov/"),
    ("https://www.theguardian.com/world/rss", "The Guardian - World", "https://www.theguardian.com/world"),
    ("https://www.nasa.gov/news-release/feed/", "NASA", "https://www.nasa.gov/rss-feeds/")
)


def get_or_create_user(session, email: str, display_name: str, password: str) -> User:
    user = session.scalar(select(User).where(User.email == email))
    if user is None:
        user = User(
            email=email,
            display_name=display_name,
            password_hash=hash_password(password),
        )
        session.add(user)
        session.flush()
    return user


def main() -> None:
    with SessionLocal.begin() as session:
        user = get_or_create_user(session, TEST_EMAIL, "Test User", TEST_PASSWORD)
        second_user = get_or_create_user(
            session, SECOND_TEST_EMAIL, "Test Reader", SECOND_TEST_PASSWORD
        )

        feeds = [
            (
                session.scalar(select(Feed).where(Feed.url == url))
                or Feed(url=url, title=title, site_url=site_url)
            )
            for url, title, site_url in (
                *RSS_FEEDS,
            )
        ]
        for feed in feeds:
            if feed.id is None:
                session.add(feed)
                session.flush()

        for feed in feeds:
            for subscriber in (user, second_user):
                subscription = session.get(Subscription, (subscriber.id, feed.id))
                if subscription is None:
                    session.add(Subscription(user_id=subscriber.id, feed_id=feed.id))

    print(
        "Test data ready. Logins: "
        f"{TEST_EMAIL} / {TEST_PASSWORD}; "
        f"{SECOND_TEST_EMAIL} / {SECOND_TEST_PASSWORD}"
    )


if __name__ == "__main__":
    main()
