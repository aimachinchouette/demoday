import pandas as pd
from rapidfuzz import fuzz
from itertools import combinations
import matplotlib.pyplot as plt
from IPython.display import display

def cleaning(path, name):
    df = pd.read_csv(path+name)

    df_clean = df[['cefr_level','text']]
    df_clean = df_clean.drop_duplicates(subset=["text"], keep="first")

    df_clean['text'] = df_clean['text'].str.replace('^Title: ','', regex=True)
    df_clean['cefr_level'] = df_clean['cefr_level'].str.replace('+','')

    df_clean.to_csv(f"../prepocessed/{name}", index=False)


def similarity(path, name):
    df = pd.read_csv(path+name)
    text = df["text"]
    count = 0

    for t1, t2 in combinations(text, 2):
        score = fuzz.ratio(t1, t2)

        if 90 <= score < 100:
            count+=1
            print(f"{score:.1f}% \n {t1} \n {t2} \n\n")

    print(count)

def count_cefr_level(path, name):
    df = pd.read_csv(path+name)
    print(df.groupby("cefr_level")["text"].count())

def histo(path, name):
    df = pd.read_csv(path+name)
    counts = df["cefr_level"].value_counts().sort_index()

    # Créer le graphique
    plt.figure(figsize=(8, 5))
    plt.bar(counts.index, counts.values)

    plt.title("Répartition des niveaux CEFR pour icle500")
    plt.xlabel("Niveau CEFR")
    plt.ylabel("Nombre de documents")
    display(plt.grid(axis="y", alpha=0.3))