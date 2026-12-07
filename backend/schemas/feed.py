from datetime import datetime

from pydantic import BaseModel, Field


class FeedCreate(BaseModel):
    url: str = Field(min_length=3, max_length=2048)
    title: str | None = Field(default=None, max_length=300)
    folder: str | None = Field(default=None, max_length=100)


class FeedUpdate(BaseModel):
    """Champ absent = inchangé ; chaîne vide = effacer la valeur."""

    title: str | None = Field(default=None, max_length=300)
    folder: str | None = Field(default=None, max_length=100)


class SubscriptionOut(BaseModel):
    feed_id: int
    url: str
    site_url: str | None
    title: str  # titre affiché : personnalisé > titre du flux > URL
    custom_title: str | None
    folder: str | None
    unread_count: int
    last_fetched_at: datetime | None
    last_error: str | None
    error_count: int


class OpmlResult(BaseModel):
    imported: int
    skipped: int
