from datetime import datetime

from pydantic import BaseModel, model_validator


class ItemSummary(BaseModel):
    id: int
    feed_id: int
    feed_title: str | None
    url: str | None
    title: str
    cefr_estimated: str | None
    author: str | None
    published_at: datetime
    excerpt: str
    is_read: bool
    is_starred: bool


class ItemDetail(ItemSummary):
    content: str  # HTML nettoyé à l'ingestion


class ItemPage(BaseModel):
    items: list[ItemSummary]
    next_cursor: str | None


class ItemStateUpdate(BaseModel):
    is_read: bool | None = None
    is_starred: bool | None = None

    @model_validator(mode="after")
    def _at_least_one(self) -> "ItemStateUpdate":
        if self.is_read is None and self.is_starred is None:
            raise ValueError("is_read ou is_starred est requis")
        return self


class ItemState(BaseModel):
    item_id: int
    is_read: bool
    is_starred: bool


class MarkAllRead(BaseModel):
    feed_id: int | None = None


class MarkAllReadResult(BaseModel):
    updated: int
