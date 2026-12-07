import re

from core.security import hash_password, verify_password
from core.time import utcnow
from models import RefreshToken, User
from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

MIN_PASSWORD_LENGTH = 10
MAX_PASSWORD_LENGTH = 256
_EMAIL_RE = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")


class UserError(Exception):
    """Erreur métier, message affichable à l'utilisateur."""


def normalize_email(email: str) -> str:
    return email.strip().lower()


def validate_password(password: str) -> None:
    if len(password) < MIN_PASSWORD_LENGTH:
        raise UserError(
            f"Le mot de passe doit faire au moins {MIN_PASSWORD_LENGTH} caractères."
        )
    if len(password) > MAX_PASSWORD_LENGTH:
        raise UserError(
            f"Le mot de passe ne doit pas dépasser {MAX_PASSWORD_LENGTH} caractères."
        )


def get_by_email(session: Session, email: str) -> User | None:
    result = session.execute(
        select(User).where(User.email == normalize_email(email))
    )
    return result.scalar_one_or_none()


def get_by_id(session: Session, user_id: int) -> User | None:
    return session.get(User, user_id)


def list_users(session: Session) -> list[User]:
    result = session.execute(select(User).order_by(User.id))
    return list(result.scalars())


def count_users(session: Session) -> int:
    return session.execute(select(func.count(User.id))).scalar_one()


def revoke_refresh_tokens(session: Session, user_id: int) -> None:
    """Révoque toutes les sessions de l'utilisateur (le commit est fait par l'appelant)."""
    session.execute(
        update(RefreshToken)
        .where(RefreshToken.user_id == user_id, RefreshToken.revoked_at.is_(None))
        .values(revoked_at=utcnow())
    )


def create_user(
    session: Session, email: str, password: str, display_name: str | None = None
) -> User:
    email = normalize_email(email)
    if len(email) > 320 or not _EMAIL_RE.fullmatch(email):
        raise UserError("Adresse e-mail invalide.")
    validate_password(password)
    if get_by_email(session, email):
        raise UserError("Un utilisateur avec cet e-mail existe déjà.")

    user = User(
        email=email,
        display_name=(display_name or "").strip() or None,
        password_hash=hash_password(password),
    )
    session.add(user)
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        raise UserError("Un utilisateur avec cet e-mail existe déjà.") from None
    session.refresh(user)
    return user


def set_password(session: Session, user: User, new_password: str) -> None:
    validate_password(new_password)
    user.password_hash = hash_password(new_password)
    revoke_refresh_tokens(session, user.id)  # déconnecte toutes les sessions
    session.commit()


def set_active(session: Session, user: User, active: bool) -> None:
    user.is_active = active
    if not active:
        revoke_refresh_tokens(session, user.id)
    session.commit()


def update_display_name(
    session: Session, user: User, value: str | None
) -> User:
    user.display_name = (value or "").strip() or None
    session.commit()
    return user


def delete_user(session: Session, user: User) -> None:
    session.delete(user)
    session.commit()


def authenticate(session: Session, email: str, password: str) -> User | None:
    """Vérifie email + mot de passe. Même coût de calcul que l'utilisateur existe ou non."""
    user = get_by_email(session, email)
    ok = verify_password(password, user.password_hash if user else None)
    if user is not None and ok and user.is_active:
        return user
    return None
