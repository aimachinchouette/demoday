from itertools import combinations
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent

RAW_DATASETS_PATHS = [
    BASE_DIR / "raw/Daniel_CEFR/train.csv",
    BASE_DIR / "raw/UniversalCEFR__cefr_sp_en/train.csv",
    BASE_DIR / "raw/UniversalCEFR__elg_cefr_en/train.csv",
    BASE_DIR / "raw/UniversalCEFR__icle500_en/train.csv",
    BASE_DIR / "raw/UniversalCEFR__readme_en/train.csv",
]

OUTPUT_DIRECTORY = BASE_DIR / "preprocessed" / "near_duplicate_filtered_balanced"

TARGET_FIELD = "cefr_level"
FEATURE_FIELDS = ["text"]

RANDOM_STATE = 42
SIMILARITY_THRESHOLD = 98


def build_concatenated_dataset(raw_datasets_paths) -> pd.DataFrame:
    fields_to_keep = [TARGET_FIELD, *FEATURE_FIELDS]
    datasets = []

    for path in raw_datasets_paths:
        df = pd.read_csv(path)
        df = df[fields_to_keep]
        datasets.append(df)

    return pd.concat(datasets, ignore_index=True)


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df_clean = df.copy()
    df_clean = df_clean.dropna(subset=[TARGET_FIELD])
    df_clean = df_clean.dropna(subset=FEATURE_FIELDS)
    df_clean["text"] = df_clean["text"].str.replace("^Title: ", "", regex=True)
    df_clean["cefr_level"] = df_clean["cefr_level"].str.replace("+", "")

    # Keep exact duplicates so they follow the same CEFR-aware rules below.
    return df_clean


def remove_similar_texts(
    df: pd.DataFrame, threshold_score: int = SIMILARITY_THRESHOLD
) -> pd.DataFrame:
    rows = list(df[[*FEATURE_FIELDS, TARGET_FIELD]].itertuples(index=False, name=None))
    parent = list(range(len(rows)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(index1: int, index2: int) -> None:
        root1 = find(index1)
        root2 = find(index2)
        if root1 != root2:
            parent[root2] = root1

    for index1, index2 in combinations(range(len(rows)), 2):
        text1 = rows[index1][0]
        text2 = rows[index2][0]
        if fuzz.ratio(text1, text2) >= threshold_score:
            union(index1, index2)

    groups: dict[int, list[int]] = {}
    for index in range(len(rows)):
        groups.setdefault(find(index), []).append(index)

    keep_indices = set(range(len(rows)))
    for group in groups.values():
        if len(group) == 2:
            first, second = group
            if rows[first][-1] == rows[second][-1]:
                keep_indices.remove(second)
            else:
                keep_indices.difference_update(group)
        elif len(group) > 2:
            keep_indices.difference_update(group)

    removed_count = len(rows) - len(keep_indices)
    print(f"Similarité : {removed_count} ligne(s) supprimée(s).")
    return df.iloc[sorted(keep_indices)].copy()


def balance_dataset(df: pd.DataFrame) -> pd.DataFrame:
    class_counts = df[TARGET_FIELD].value_counts()
    target_count = int(class_counts.min())
    print("Répartition avant équilibrage :")
    print(class_counts.sort_index())

    balanced_df = df.groupby(TARGET_FIELD, group_keys=False).sample(
        n=target_count, random_state=RANDOM_STATE
    )
    balanced_df = balanced_df.reset_index(drop=True)

    print(f"\n{target_count} exemples conservés par niveau CEFR.")
    print("Répartition après équilibrage :")
    print(balanced_df[TARGET_FIELD].value_counts().sort_index())
    return balanced_df


def save_dataset(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def split_dataset(
    df: pd.DataFrame,
    test_ratio: float = 0.1,
    validation_ratio: float = 0.1,
    stratify: bool = True,
):
    # define train
    stratify_labels = df[TARGET_FIELD] if stratify else None
    train_df, temp_df = train_test_split(
        df,
        test_size=test_ratio + validation_ratio,
        random_state=RANDOM_STATE,
        stratify=stratify_labels,
    )

    # define test + validation from temp_df
    temp_stratify_labels = temp_df[TARGET_FIELD] if stratify else None
    test_size = 1 - validation_ratio / (test_ratio + validation_ratio)
    validation_df, test_df = train_test_split(
        temp_df,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=temp_stratify_labels,
    )

    return train_df, test_df, validation_df


def preprocess():
    df = build_concatenated_dataset(RAW_DATASETS_PATHS)
    df = clean_dataset(df)
    df = remove_similar_texts(df)
    df = balance_dataset(df)
    df = df.sample(frac=1).reset_index(drop=True)
    save_dataset(df, OUTPUT_DIRECTORY / "full.csv")
    train_df, test_df, validation_df = split_dataset(df)
    save_dataset(train_df, OUTPUT_DIRECTORY / "train.csv")
    save_dataset(test_df, OUTPUT_DIRECTORY / "test.csv")
    save_dataset(validation_df, OUTPUT_DIRECTORY / "validation.csv")


if __name__ == "__main__":
    preprocess()
