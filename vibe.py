"""
DM PBL project  |  Song "vibe" mining
Python + pandas + scikit-learn + Matplotlib

Steps: clean data -> cluster song tastes (KMeans + PCA view, outliers flagged)
       -> predict mood with a classifier -> save plots.

Run:  python -m pip install pandas scikit-learn matplotlib
      python vibe_miner.py            (needs songs.csv in the same folder)
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")                      # save plots to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix,
                             silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "songs.csv")
FEATURES = ["danceability", "energy", "valence", "tempo", "loudness", "acousticness"]
SEED = 42


def load_and_clean(path):
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} songs, {df['genre'].nunique()} genres")

    # tempo == 400 is a placeholder/error value, not a real BPM
    bad_tempo = (df["tempo"] >= 300).sum()
    df.loc[df["tempo"] >= 300, "tempo"] = np.nan
    miss = df[FEATURES].isna().sum()
    print(f"Capped tempo values treated as missing: {bad_tempo}")
    print("Missing values per column:\n" + miss[miss > 0].to_string())

    # fill gaps with the median of the same genre (fallback: overall median)
    for col in FEATURES:
        df[col] = df[col].fillna(df.groupby("genre")[col].transform("median"))
        df[col] = df[col].fillna(df[col].median())
    return df


def add_mood(df):
    """Mood label from the valence/energy plane (classic mood model)."""
    def mood(r):
        if r.valence >= 0.5:
            return "energetic" if r.energy >= 0.6 else "happy"
        return "chill" if r.energy < 0.5 else "sad"
    df["mood"] = df.apply(mood, axis=1)
    return df


def cluster_tastes(df):
    X = StandardScaler().fit_transform(df[FEATURES])
    km = KMeans(n_clusters=4, n_init=10, random_state=SEED).fit(X)
    df["cluster"] = km.labels_
    print(f"\nKMeans k=4  silhouette = {silhouette_score(X, km.labels_):.3f}")
    print(df.groupby("cluster")[FEATURES].mean().round(2).to_string())

    iso = IsolationForest(contamination=0.017, random_state=SEED).fit(X)
    df["outlier"] = iso.predict(X) == -1
    print(f"Outliers flagged: {df['outlier'].sum()}")

    xy = PCA(n_components=2, random_state=SEED).fit_transform(X)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(xy[:, 0], xy[:, 1], c=df["cluster"], cmap="viridis", s=8)
    o = df["outlier"].values
    ax.scatter(xy[o, 0], xy[o, 1], c="red", marker="x", s=25, label="outlier")
    ax.set_title("Song taste clusters (PCA view)")
    ax.legend()
    fig.savefig(os.path.join(HERE, "clusters.png"), dpi=100)
    plt.close(fig)
    return df


def predict_mood(df):
    data = df[~df["outlier"]]
    X, y = data[FEATURES], data["mood"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
    clf = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(Xtr, ytr)
    pred = clf.predict(Xte)
    print(f"\nMood prediction accuracy: {accuracy_score(yte, pred):.3f}")
    print(classification_report(yte, pred))
    print("Feature importance:")
    for n, v in sorted(zip(FEATURES, clf.feature_importances_), key=lambda t: -t[1]):
        print(f"  {n:<13}{v:.3f}")

    labels = sorted(y.unique())
    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay(confusion_matrix(yte, pred, labels=labels), display_labels=labels).plot(
        ax=ax, cmap="magma")
    ax.set_title("Mood prediction - confusion matrix")
    fig.savefig(os.path.join(HERE, "confusion_matrix.png"), dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    if not os.path.exists(CSV):
        sys.exit(f"songs.csv not found next to this script ({CSV})")
    songs = add_mood(load_and_clean(CSV))
    print("\nMood counts:\n" + songs["mood"].value_counts().to_string())
    songs = cluster_tastes(songs)
    predict_mood(songs)
    print("\nSaved clusters.png and confusion_matrix.png")