import base64
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import and_, or_, select
from sqlalchemy.orm import Session

from api.dependencies import get_current_user
from core.database import get_db
from core.time import utcnow
from models import Feed, Item, Subscription, User, UserItem
from schemas.item import ItemDetail, ItemPage, ItemState, ItemStateUpdate, ItemSummary

router = APIRouter(prefix="/items", tags=["articles"])


def _cursor_encode(published_at: datetime, item_id: int) -> str:
    raw = f"{published_at.isoformat()}|{item_id}".encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _cursor_decode(cursor: str) -> tuple[datetime, int]:
    try:
        raw = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)).decode()
        timestamp, item_id = raw.rsplit("|", 1)
        return datetime.fromisoformat(timestamp), int(item_id)
    except (ValueError, UnicodeDecodeError):
        raise HTTPException(status_code=400, detail="Curseur invalide.") from None


def _query_items(session: Session, user_id: int):
    return (
        select(Item, Feed, UserItem)
        .join(Feed, Feed.id == Item.feed_id)
        .join(Subscription, and_(
            Subscription.feed_id == Feed.id,
            Subscription.user_id == user_id,
        ))
        .outerjoin(UserItem, and_(
            UserItem.item_id == Item.id,
            UserItem.user_id == user_id,
        ))
    )


def _summary(item: Item, feed: Feed, state: UserItem | None) -> ItemSummary:
    return ItemSummary(
        id=item.id,
        feed_id=item.feed_id,
        feed_title=feed.title,
        url=item.url,
        title=item.title,
        cefr_estimated=item.cefr_estimated,
        author=item.author,
        published_at=item.published_at,
        excerpt=(item.content or "")[:300],
        is_read=state.is_read if state else False,
        is_starred=state.is_starred if state else False,
    )


@router.get("", response_model=ItemPage)
def list_items(
    filter: str = Query(default="all", pattern="^(all|unread|starred)$"),
    feed_id: int | None = None,
    folder: str | None = None,
    since: datetime | None = None,
    q: str | None = None,
    limit: int = Query(default=20, ge=1, le=100),
    cursor: str | None = None,
    session: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    query = _query_items(session, current_user.id)
    if filter == "unread":
        query = query.where(or_(UserItem.item_id.is_(None), UserItem.is_read.is_(False)))
    elif filter == "starred":
        query = query.where(UserItem.is_starred.is_(True))
    if feed_id is not None:
        query = query.where(Item.feed_id == feed_id)
    if folder is not None:
        query = query.where(Subscription.folder == folder)
    if since is not None:
        query = query.where(Item.published_at >= since)
    if q:
        query = query.where(
            or_(Item.title.ilike(f"%{q}%"), Item.content.ilike(f"%{q}%"))
        )
    if cursor:
        timestamp, item_id = _cursor_decode(cursor)
        query = query.where(
            or_(
                Item.published_at < timestamp,
                and_(Item.published_at == timestamp, Item.id < item_id),
            )
        )
    rows = session.execute(
        query.order_by(Item.published_at.desc(), Item.id.desc()).limit(limit + 1)
    ).all()
    has_more = len(rows) > limit
    rows = rows[:limit]
    next_cursor = _cursor_encode(rows[-1][0].published_at, rows[-1][0].id) if has_more else None
    return ItemPage(
        items=[_summary(item, feed, state) for item, feed, state in rows],
        next_cursor=next_cursor,
    )


def _get_item(session: Session, item_id: int, user_id: int):
    result = session.execute(
        _query_items(session, user_id).where(Item.id == item_id)
    ).one_or_none()
    if result is None:
        raise HTTPException(status_code=404, detail="Article introuvable.")
    return result


@router.get("/{item_id}", response_model=ItemDetail)
def get_item(
    item_id: int,
    session: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    item, feed, state = _get_item(session, item_id, current_user.id)
    summary = _summary(item, feed, state).model_dump()
    summary["content"] = item.content or ""
    return summary


@router.patch("/{item_id}/state", response_model=ItemState)
def update_item_state(
    item_id: int,
    data: ItemStateUpdate,
    session: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    _get_item(session, item_id, current_user.id)
    state = session.get(UserItem, (current_user.id, item_id))
    if state is None:
        state = UserItem(user_id=current_user.id, item_id=item_id)
        session.add(state)
    if data.is_read is not None:
        state.is_read = data.is_read
        state.read_at = utcnow() if data.is_read else None
    if data.is_starred is not None:
        state.is_starred = data.is_starred
    session.commit()
    return ItemState(
        item_id=item_id, is_read=state.is_read, is_starred=state.is_starred
    )
