"""Create a user interactively from the command line.

Run from backend/:
    uv run python -m scripts.create_user
"""

from getpass import getpass

from core.database import SessionLocal
from core.security import hash_password
from models import User
from services.users import UserError, normalize_email, validate_password
from sqlalchemy import select


def main() -> None:
    email = normalize_email(input("Email: "))
    display_name = input("Display name (optional): ").strip() or None
    password = getpass("Password (minimum 10 characters): ")
    password_confirmation = getpass("Confirm password: ")

    if password != password_confirmation:
        raise SystemExit("Error: passwords do not match.")

    try:
        validate_password(password)
    except UserError as exc:
        raise SystemExit(f"Error: {exc}") from exc

    with SessionLocal.begin() as session:
        existing = session.scalar(select(User).where(User.email == email))
        if existing is not None:
            raise SystemExit(f"Error: user {email} already exists.")

        session.add(
            User(
                email=email,
                display_name=display_name,
                password_hash=hash_password(password),
            )
        )

    print(f"User {email} created.")


if __name__ == "__main__":
    main()
