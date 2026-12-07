from datetime import datetime

from sqlalchemy import (
    CheckConstraint,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from models.base import Base


class Feed(Base):
    """Un flux, partagé entre tous les utilisateurs abonnés (téléchargé une seule fois)."""

    __tablename__ = "feeds"

    id: Mapped[int] = mapped_column(primary_key=True)
    url: Mapped[str] = mapped_column(String(2048), unique=True)
    title: Mapped[str | None] = mapped_column(String(500))
    site_url: Mapped[str | None] = mapped_column(String(2048))
    etag: Mapped[str | None] = mapped_column(String(500))
    last_modified: Mapped[str | None] = mapped_column(String(100))
    last_fetched_at: Mapped[datetime | None]
    last_error: Mapped[str | None] = mapped_column(Text)
    error_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    # Prochaine synchro prévue. « Forcer la sync » = la mettre à now().
    next_fetch_at: Mapped[datetime] = mapped_column(
        server_default=func.now(), index=True
    )
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


class Subscription(Base):
    __tablename__ = "subscriptions"

    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    feed_id: Mapped[int] = mapped_column(
        ForeignKey("feeds.id", ondelete="CASCADE"), primary_key=True, index=True
    )
    title: Mapped[str | None] = mapped_column(String(300))  # titre personnalisé
    folder: Mapped[str | None] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


class Item(Base):
    __tablename__ = "items"
    __table_args__ = (
        UniqueConstraint("feed_id", "guid", name="uq_items_feed_guid"),
        Index("ix_items_published", "published_at", "id"),
        CheckConstraint(
            "cefr_estimated IN ('A1','A2','B1','B2','C1','C2')",
            name="ck_items_cefr_estimated",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    feed_id: Mapped[int] = mapped_column(
        ForeignKey("feeds.id", ondelete="CASCADE"), index=True
    )
    guid: Mapped[str] = mapped_column(String(512))
    url: Mapped[str | None] = mapped_column(String(2048))
    title: Mapped[str] = mapped_column(Text)
    content: Mapped[str | None] = mapped_column(
        Text
    )  # HTML déjà nettoyé (nh3) à l'ingestion
    cefr_estimated: Mapped[str | None] = mapped_column(String(2))
    author: Mapped[str | None] = mapped_column(String(300))
    published_at: Mapped[datetime]
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


class UserItem(Base):
    """État d'un article pour un utilisateur. Pas de ligne = non lu, non favori."""

    __tablename__ = "user_items"

    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    item_id: Mapped[int] = mapped_column(
        ForeignKey("items.id", ondelete="CASCADE"), primary_key=True
    )
    is_read: Mapped[bool] = mapped_column(default=False, server_default=text("false"))
    is_starred: Mapped[bool] = mapped_column(
        default=False, server_default=text("false")
    )
    read_at: Mapped[datetime | None]
