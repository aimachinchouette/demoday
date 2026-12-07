from itertools import combinations

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display
from rapidfuzz import fuzz


def similarity(df: pd.DataFrame):
    text = df["text"]
    count = 0

    for t1, t2 in combinations(text, 2):
        score = fuzz.ratio(t1, t2)

        if 90 <= score < 100:
            count += 1
            print(f"{score:.1f}% \n {t1} \n {t2} \n\n")

    print(count)


def count_cefr_level(df: pd.DataFrame):
    print(df.groupby("cefr_level")["text"].count())


def count_cefr_level_histo(df: pd.DataFrame):
    counts = df["cefr_level"].value_counts().sort_index()

    # Créer le graphique
    plt.figure(figsize=(8, 5))
    plt.bar(counts.index, counts.values)

    plt.title("Répartition des niveaux CEFR")
    plt.xlabel("Niveau CEFR")
    plt.ylabel("Nombre de documents")
    display(plt.grid(axis="y", alpha=0.3))


def shape_overview(df: pd.DataFrame):
    print("shape", df.shape)
    print("nb_rows : ", df.shape[0])
    print("nb_cols : ", df.shape[1])


def missing_infos(df: pd.DataFrame) -> pd.DataFrame:
    missing_count = df.isnull().sum()
    missing_percentage = missing_count / len(df) * 100
    return pd.DataFrame(
        {
            "missing_count": missing_count,
            "missing_percentage": missing_percentage.round(2),
        }
    )


def duplicates_infos(df: pd.DataFrame) -> dict[str, int | float]:
    duplicate_mask = df.duplicated()

    duplicate_count = duplicate_mask.sum()
    duplicate_percentage = duplicate_mask.mean() * 100

    return {
        "count": int(duplicate_count),
        "percentage": float(duplicate_percentage),
    }


def text_similarity(df: pd.DataFrame, threshold_score=98):
    count = 0
    similar_indices = set()

    rows = df[["text", "cefr_level"]].itertuples(index=True, name=None)
    for (index1, text1, level1), (index2, text2, level2) in combinations(rows, 2):
        score = fuzz.ratio(text1, text2)

        if threshold_score <= score < 100:
            count += 1
            similar_indices.update((index1, index2))
            print(
                f"{score:.1f}% similarity"
                f"\n[{index1}] CEFR {level1}: {text1}"
                f"\n[{index2}] CEFR {level2}: {text2}\n"
            )

    total_entries = len(df)
    similar_entries = len(similar_indices)
    proportion = similar_entries / total_entries * 100 if total_entries else 0
    print(
        f"{count} paire(s) similaire(s); {similar_entries}/{total_entries} "
        f"entrée(s) impliquée(s) ({proportion:.2f} %)"
    )


def full_analyse(df: pd.DataFrame):
    print("describe: \n")
    display(df.describe(include="all"))
    print("\n\nmissing infos: \n")
    display(missing_infos(df))
    print("\n\n duplicated : \n")
    display(duplicates_infos(df))
    print("\n\n cefr distribution : \n")
    count_cefr_level_histo(df)
    print("\n\n")
