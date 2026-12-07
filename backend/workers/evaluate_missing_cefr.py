"""Classify RSS items that do not have an estimated CEFR level yet.

Run from backend/: uv run python -m workers.evaluate_missing_cefr
"""

import logging
from core.database import SessionLocal
from models import Item
from sqlalchemy import select
from services.predictor import CefrPredictor

logger = logging.getLogger(__name__)


def get_items_missing_cefr() -> list[Item]:
    with SessionLocal() as session:
        return list(
            session.scalars(
                select(Item).where(Item.cefr_estimated.is_(None)).order_by(Item.id)
            )
        )


def predict_missing_cefr(items: list[Item]) -> None:
    predictor = CefrPredictor()
    logger.info("%d item(s) à classifier", len(items))
    for item in items:
        text = " ".join(
            part for part in (item.title, item.content or "") if part.strip()
        )
        if not text.strip():
            logger.warning("Item %d ignoré : contenu vide", item.id)
            continue
        try:
            level = predictor.predict([text])[0]
            with SessionLocal.begin() as session:
                current = session.get(Item, item.id)
                if current is not None and current.cefr_estimated is None:
                    current.cefr_estimated = level
            logger.info("Item %d : %s", item.id, level)
        except Exception:
            logger.exception("Échec de classification de l'item %d", item.id)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    items = get_items_missing_cefr()
    predict_missing_cefr(items)


if __name__ == "__main__":
    main()
