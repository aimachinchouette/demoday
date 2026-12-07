from core.database import get_db
from fastapi import APIRouter, Depends, HTTPException, Response, status
from api.dependencies import get_current_user
from models import User
from models import Feed, Item, Subscription, UserItem
from schemas.feed import FeedCreate, FeedUpdate, SubscriptionOut
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from urllib.error import HTTPError, URLError
import logging
import xml.etree.ElementTree as ET

router = APIRouter(prefix="/feeds", tags=["flux"])
logger = logging.getLogger(__name__)

def _subscription_out(subscription: Subscription, feed: Feed, unread_count: int):
    return SubscriptionOut(
        feed_id=feed.id,
        url=feed.url,
        site_url=feed.site_url,
        title=subscription.title or feed.title or feed.url,
        custom_title=subscription.title,
        folder=subscription.folder,
        unread_count=unread_count,
        last_fetched_at=feed.last_fetched_at,
        last_error=feed.last_error,
        error_count=feed.error_count,
    )


def _get_subscription(
    session: Session, feed_id: int, user_id: int
) -> tuple[Subscription, Feed]:
    result = session.execute(
        select(Subscription, Feed)
        .join(Feed, Feed.id == Subscription.feed_id)
        .where(
            Subscription.user_id == user_id,
            Subscription.feed_id == feed_id,
        )
    ).one_or_none()
    if result is None:
        raise HTTPException(status_code=404, detail="Abonnement introuvable.")
    return result


@router.get("", response_model=list[SubscriptionOut])
def list_feeds(
    session: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    unread = (
        select(func.count(Item.id))
        .outerjoin(
            UserItem,
            (UserItem.item_id == Item.id) & (UserItem.user_id == current_user.id),
        )
        .where(Item.feed_id == Feed.id, UserItem.is_read.is_not(True))
        .correlate(Feed)
        .scalar_subquery()
    )
    rows = session.execute(
        select(Subscription, Feed, unread.label("unread_count"))
        .join(Feed, Feed.id == Subscription.feed_id)
        .where(Subscription.user_id == current_user.id)
        .order_by(Subscription.created_at.desc())
    )
    return [_subscription_out(sub, feed, count) for sub, feed, count in rows]


@router.get("/{feed_id}", response_model=SubscriptionOut)
def get_feed(
    feed_id: int,
    session: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    subscription, feed = _get_subscription(session, feed_id, current_user.id)
    unread_count = session.scalar(
        select(func.count(Item.id))
        .outerjoin(
            UserItem,
            (UserItem.item_id == Item.id) & (UserItem.user_id == current_user.id),
        )
        .where(Item.feed_id == feed.id, UserItem.is_read.is_not(True))
    )
    return _subscription_out(subscription, feed, unread_count or 0)


@router.post("", response_model=SubscriptionOut, status_code=status.HTTP_201_CREATED)
def subscribe(
    data: FeedCreate,
    session: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    feed = session.scalar(select(Feed).where(Feed.url == data.url))
    if feed is None:
        feed = Feed(url=data.url)
        session.add(feed)
        session.flush()
    subscription = session.get(Subscription, (current_user.id, feed.id))
    is_new_subscription = subscription is None
    if subscription is None:
        subscription = Subscription(
            user_id=current_user.id,
            feed_id=feed.id,
            title=data.title,
            folder=data.folder,
        )
        session.add(subscription)
    else:
        # Une souscription existante peut être personnalisée par ce POST.
        subscription.title = data.title
        subscription.folder = data.folder
    session.commit()
    session.refresh(feed)
    # Synchronisation synchrone uniquement à la création de l'abonnement.
    if is_new_subscription:
        from services.feed_sync import sync_feed

        try:
            sync_feed(feed.id)
            session.refresh(feed)
        except (HTTPError, URLError, TimeoutError, OSError, ET.ParseError):
            logger.exception("Échec de la synchronisation initiale du flux %s", feed.url)
            session.refresh(feed)

    count = session.scalar(
        select(func.count(Item.id))
        .outerjoin(
            UserItem,
            (UserItem.item_id == Item.id) & (UserItem.user_id == current_user.id),
        )
        .where(Item.feed_id == feed.id, UserItem.is_read.is_not(True))
    )
    return _subscription_out(subscription, feed, count or 0)


@router.patch("/{feed_id}", response_model=SubscriptionOut)
def update_feed(
    feed_id: int,
    data: FeedUpdate,
    session: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    subscription, feed = _get_subscription(session, feed_id, current_user.id)
    changes = data.model_dump(exclude_unset=True)
    for key, value in changes.items():
        setattr(subscription, key, value.strip() or None if value is not None else None)
    session.commit()
    count = session.scalar(
        select(func.count(Item.id))
        .outerjoin(
            UserItem,
            (UserItem.item_id == Item.id) & (UserItem.user_id == current_user.id),
        )
        .where(Item.feed_id == feed.id, UserItem.is_read.is_not(True))
    )
    return _subscription_out(subscription, feed, count or 0)


@router.delete("/{feed_id}", status_code=status.HTTP_204_NO_CONTENT)
def unsubscribe(
    feed_id: int,
    session: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    subscription, _ = _get_subscription(session, feed_id, current_user.id)
    session.delete(subscription)
    session.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
