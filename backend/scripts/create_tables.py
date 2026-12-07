"""Create missing database tables from the SQLAlchemy models.

Run from backend/ with:
    uv run python -m scripts.create_tables

This does not migrate or alter existing tables. Use Alembic for schema changes.
"""

from core.database import engine
from models import Base  # noqa: F401 — importing registers all model tables


def main() -> None:
    Base.metadata.create_all(bind=engine)
    print("Tables created (or already present).")


if __name__ == "__main__":
    main()
