"""Candidate detection for near-duplicate CEFR sentences."""

import re

from bisect import bisect_right
from collections import Counter

from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from research.datasets.normalization import normalize_text


FUZZY_VERSION = "1.0.0"

MAX_EDITS = 5
MIN_LENGTH = 8
RELATIVE_EDIT_PERCENT = 15

WORD_PATTERN = re.compile(
    r"[^\W_]+(?:['\u2019][^\W_]+)*"
)

NUMBER_PATTERN = re.compile(
    r"\d+(?:[.,]\d+)*"
)

NEGATION_PATTERN = re.compile(
    r"\b(?:no|not|never|neither|nor|without)\b"
    r"|n['\u2019]t\b"
)


def comparison_text(text):
    return normalize_text(text).casefold()


def allowed_edits(length):
    return min(
        MAX_EDITS,
        max(2, length * RELATIVE_EDIT_PERCENT // 100),
    )


def possible_inflection(left, right):

    if left == right:
        return True

    short, long = sorted(
        (left, right),
        key=len,
    )

    return long in {
        short + "s",
        short + "es",
    }


def classify_signals(left, right):

    signals = []

    left_words = WORD_PATTERN.findall(left)
    right_words = WORD_PATTERN.findall(right)

    if left_words == right_words and left != right:
        signals.append("punctuation_candidate")

    elif (
        len(left_words) == len(right_words)
        and left_words != right_words
        and all(
            possible_inflection(a, b)
            for a, b in zip(left_words, right_words)
        )
    ):
        signals.append("regular_inflection_candidate")

    if NUMBER_PATTERN.findall(left) != (
        NUMBER_PATTERN.findall(right)
    ):
        signals.append("number_difference")

    if NEGATION_PATTERN.findall(left) != (
        NEGATION_PATTERN.findall(right)
    ):
        signals.append("negation_difference")

    if not signals:
        signals.append("general_edit_candidate")

    return signals


def find_sentence_candidates(records):

    eligible = [
        record
        for record in records
        if record.granularity == "sentence"
        and record.canonical_candidate
    ]

    entries = [
        (comparison_text(record.text), record)
        for record in eligible
    ]

    entries = [
        (text, record)
        for text, record in entries
        if len(text) >= MIN_LENGTH
    ]

    entries.sort(
        key=lambda item: (
            len(item[0]),
            item[1].record_id,
        )
    )

    texts = [text for text, _ in entries]
    lengths = [len(text) for text in texts]

    pairs = []
    signals_count = Counter()
    distance_count = Counter()

    comparisons = 0

    for index, (left, first) in enumerate(entries):

        end = bisect_right(
            lengths,
            len(left) + MAX_EDITS,
        )

        start = index + 1

        if start >= end:
            continue

        candidates = texts[start:end]

        comparisons += len(candidates)

        matches = process.extract(
            left,
            candidates,
            scorer=Levenshtein.distance,
            processor=None,
            score_cutoff=MAX_EDITS,
            limit=None,
        )

        for right, distance, offset in matches:

            longer = max(len(left), len(right))

            if distance > allowed_edits(longer):
                continue

            second = entries[start + offset][1]

            signals = classify_signals(left, right)

            same_label = (
                first.cefr_level == second.cefr_level
            )

            conservative_candidate = (
                same_label
                and distance <= 2
                and "number_difference" not in signals
                and "negation_difference" not in signals
            )

            pair = {
                "left_id": first.record_id,
                "right_id": second.record_id,
                "left_source": first.source_id,
                "right_source": second.source_id,
                "left_label": first.cefr_level,
                "right_label": second.cefr_level,
                "edit_distance": int(distance),
                "normalized_similarity":
                    1 - distance / longer,
                "same_label": same_label,
                "conservative_candidate":
                    conservative_candidate,
                "signals": signals,
            }

            pairs.append(pair)

            signals_count.update(signals)
            distance_count[str(distance)] += 1

    pairs.sort(
        key=lambda pair: (
            pair["left_id"],
            pair["right_id"],
        )
    )

    affected = {
        record_id
        for pair in pairs
        for record_id in (
            pair["left_id"],
            pair["right_id"],
        )
    }

    report = {
        "fuzzy_version": FUZZY_VERSION,
        "eligible_sentences": len(eligible),
        "compared_sentences": len(entries),
        "excluded_short_sentences":
            len(eligible) - len(entries),
        "candidate_comparisons": comparisons,
        "candidate_pairs": len(pairs),
        "affected_sentences": len(affected),
        "same_label_pairs": sum(
            pair["same_label"] for pair in pairs
        ),
        "different_label_pairs": sum(
            not pair["same_label"] for pair in pairs
        ),
        "cross_source_pairs": sum(
            pair["left_source"] != pair["right_source"]
            for pair in pairs
        ),
        "conservative_candidates": sum(
            pair["conservative_candidate"]
            for pair in pairs
        ),
        "signals": dict(sorted(signals_count.items())),
        "edit_distances":
            dict(sorted(distance_count.items())),
        "removed_records": 0,
    }

    return pairs, report
