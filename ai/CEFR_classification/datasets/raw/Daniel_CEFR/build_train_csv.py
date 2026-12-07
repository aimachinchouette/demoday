# Construit un CSV d'entraînement à partir de base.csv
# et des textes présents dans ./texts_clean/
# Convention : article_id, cefr_level, text

import pandas as pd


def normalize_text(text):
    if not isinstance(text, str):
        return ""

    # Supprimer le BOM
    text = text.lstrip("\ufeff")

    # Uniformiser les fins de ligne sans supprimer les paragraphes
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    return text.strip()


def processBuildTrainCsv():
    df = pd.read_csv("base.csv")

    texts = []

    for row in df.itertuples(index=False):
        article_path = f"./texts_clean/{row.article_id}.txt"

        with open(article_path, "r", encoding="utf-8") as file:
            content = normalize_text(file.read())

        texts.append(content)

    df["text"] = texts

    df.to_csv("train.csv", index=False, encoding="utf-8")

    print(f"CSV généré : {len(df)} articles")


def debug(article_path):
    with open(article_path, "r", encoding="utf-8") as file:
        content = file.read()

    print("Nombre de caractères :", len(content))
    print("Nombre de LF :", content.count("\n"))
    print("Nombre de CRLF :", content.count("\r\n"))
    print("Début du texte :", repr(content[:500]))

    for i, line in enumerate(content.split("\n")):
        print(f"{i:02d}: {line[:150]!r}")


def testouille():
    article_id = "news_18901bd334b3"

    # Fichier TXT original
    with open(f"./texts_clean/{article_id}.txt", "r", encoding="utf-8") as f:
        source = normalize_text(f.read())

    # CSV généré et relu
    df_check = pd.read_csv("train.csv", encoding="utf-8")

    apres_csv = df_check.loc[df_check["article_id"] == article_id, "text"].iloc[0]

    print("Nombre de LF source :", source.count("\n"))
    print("Nombre de LF CSV :", apres_csv.count("\n"))

    print("Source == CSV :", source == apres_csv)

    print("\nDébut source :", repr(source[:300]))
    print("\nDébut CSV :", repr(apres_csv[:300]))


if __name__ == "__main__":
    processBuildTrainCsv()
    # debug("./texts_clean/news_18901bd334b3.txt")
    # testouille()
