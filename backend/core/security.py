"""Mots de passe, JWT et tokens opaques.

Deux familles de JWT strictement séparées :
- utilisateurs : audience "rss-user",  signés avec JWT_SECRET
- admin        : audience "rss-admin", signés avec ADMIN_SESSION_SECRET
Un token de l'une n'est jamais accepté par l'autre (secret ET audience différents).
"""

import hashlib
import secrets
from datetime import UTC, datetime, timedelta

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from core.config import get_settings

USER_AUDIENCE = "rss-user"
ADMIN_AUDIENCE = "rss-admin"

_hasher = PasswordHasher()
# Hash factice : permet de faire le même travail quand l'utilisateur n'existe pas
# (évite de révéler l'existence d'un compte par le temps de réponse).
_DUMMY_HASH = _hasher.hash("mot-de-passe-factice")


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password: str, password_hash: str | None) -> bool:
    try:
        _hasher.verify(password_hash or _DUMMY_HASH, password)
    except (VerificationError, InvalidHashError):
        return False
    return password_hash is not None


# --- JWT utilisateur ---------------------------------------------------------


def create_access_token(user_id: int) -> tuple[str, int]:
    """Retourne (token, durée de validité en secondes)."""
    s = get_settings()
    now = datetime.now(UTC)
    payload = {
        "sub": str(user_id),
        "aud": USER_AUDIENCE,
        "iat": now,
        "exp": now + timedelta(minutes=s.access_token_ttl_min),
    }
    return jwt.encode(
        payload, s.jwt_secret, algorithm=s.jwt_algorithm
    ), s.access_token_ttl_min * 60


def decode_access_token(token: str) -> int | None:
    s = get_settings()
    try:
        payload = jwt.decode(
            token,
            s.jwt_secret,
            algorithms=[s.jwt_algorithm],
            audience=USER_AUDIENCE,
            options={"require": ["exp", "sub", "aud"]},
        )
        return int(payload["sub"])
    except (jwt.PyJWTError, ValueError):
        return None


# --- JWT admin -----------------------------------------------------------------


def create_admin_token() -> tuple[str, int]:
    s = get_settings()
    assert s.admin_session_secret
    now = datetime.now(UTC)
    payload = {
        "sub": "admin",
        "aud": ADMIN_AUDIENCE,
        "role": "admin",
        "iat": now,
        "exp": now + timedelta(minutes=s.admin_jwt_ttl_min),
    }
    token = jwt.encode(payload, s.admin_session_secret, algorithm=s.jwt_algorithm)
    return token, s.admin_jwt_ttl_min * 60


def verify_admin_jwt(token: str) -> bool:
    s = get_settings()
    if not s.admin_session_secret:
        return False
    try:
        payload = jwt.decode(
            token,
            s.admin_session_secret,
            algorithms=[s.jwt_algorithm],
            audience=ADMIN_AUDIENCE,
            options={"require": ["exp", "sub", "aud"]},
        )
    except jwt.PyJWTError:
        return False
    return payload.get("role") == "admin"


# --- Tokens opaques (refresh, tokens d'accès personnels) -------------------------


def generate_opaque_token(prefix: str = "") -> str:
    return prefix + secrets.token_urlsafe(32)


def hash_opaque_token(token: str) -> str:
    """Seul ce hash est stocké en base, jamais le token."""
    return hashlib.sha256(token.encode()).hexdigest()
