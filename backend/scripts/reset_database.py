"""Drop and recreate all tables. Destructive; development use only.

Run from backend/:
    uv run python -m scripts.reset_database
"""

from core.database import engine
from models import Base  # noqa: F401 — importing registers all model tables


CONFIRMATION = "DROP AND RECREATE DATABASE TABLES"
YES_ANSWERS = {"y", "yes", "o", "oui"}


def main() -> None:
    print("WARNING: this will permanently delete all data in the mapped tables.")
    answer = input("Continue? [yes/no]: ").strip().lower()
    if answer not in YES_ANSWERS:
        print("Cancelled; database was not changed.")
        return

    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    print("All mapped tables were dropped and recreated.")


if __name__ == "__main__":
    main()
