"""Authentification : access token court et refresh token rotatif."""

from dataclasses import dataclass
from datetime import timedelta
from datetime import timedelta

from core.config import get_settings
from core.time import utcnow
from core.security import (
    create_access_token,
    generate_opaque_token,
    hash_opaque_token,
)
from models import RefreshToken, User
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from services import users as users_service

CONCURRENT_REFRESH_GRACE = timedelta(seconds=10)


class AuthError(Exception):
    """Erreur métier liée à l'authentification."""


@dataclass
class TokenPair:
    access_token: str
    expires_in: int
    refresh_token: str


def _issue(session: Session, user: User, client: str) -> TokenPair:
    access_token, expires_in = create_access_token(user.id)
    raw_token = generate_opaque_token()

    session.add(
        RefreshToken(
            user_id=user.id,
            token_hash=hash_opaque_token(raw_token),
            client=client,
            expires_at=utcnow() + timedelta(days=get_settings().refresh_token_expire_days),
        )
    )
    session.commit()

    return TokenPair(access_token, expires_in, raw_token)


def login(session: Session, email: str, password: str, client: str) -> TokenPair:
    user = users_service.authenticate(session, email, password)
    if user is None:
        raise AuthError("invalid_credentials")
    return _issue(session, user, client)


def refresh(session: Session, raw_token: str, client: str) -> TokenPair:
    now = utcnow()
    result = session.execute(
        select(RefreshToken).where(
            RefreshToken.token_hash == hash_opaque_token(raw_token)
        )
    )
    row = result.scalar_one_or_none()

    if row is None:
        raise AuthError("unknown_token")

    if row.revoked_at is not None:
        if now - row.revoked_at > CONCURRENT_REFRESH_GRACE:
            users_service.revoke_refresh_tokens(session, row.user_id)
            session.commit()
        raise AuthError("token_reused")

    if row.expires_at <= now:
        raise AuthError("expired")

    user = users_service.get_by_id(session, row.user_id)
    if user is None or not user.is_active:
        raise AuthError("inactive_user")

    result = session.execute(
        update(RefreshToken)
        .where(
            RefreshToken.id == row.id,
            RefreshToken.revoked_at.is_(None),
        )
        .values(revoked_at=now)
    )
    if result.rowcount != 1:
        session.rollback()
        raise AuthError("concurrent_refresh")

    return _issue(session, user, client)


def logout(session: Session, raw_token: str) -> None:
    session.execute(
        update(RefreshToken)
        .where(
            RefreshToken.token_hash == hash_opaque_token(raw_token),
            RefreshToken.revoked_at.is_(None),
        )
        .values(revoked_at=utcnow())
    )
    session.commit()
