"""Classify one text with the configured CEFR predictor.

Run from backend/: uv run python -m workers.predict_text --text "Your text..."
"""

import argparse
import logging

from services.predictor import CefrPredictor


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate the CEFR level of a text")
    parser.add_argument("--text", required=True, help="Text to classify")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    level = CefrPredictor().predict([args.text])[0]
    print(level)


if __name__ == "__main__":
    main()
