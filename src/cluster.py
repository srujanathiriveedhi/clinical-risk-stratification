import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PROCESSED_DATA_PATH, FIGURES_PATH, TARGET_COLUMN, RANDOM_STATE, N_CLUSTERS, MAX_K_SEARCH


def load_data():
    return pd.read_csv(PROCESSED_DATA_PATH)


def scale_features(X):
    scaler = StandardScaler()
    return scaler.fit_transform(X), scaler


def find_optimal_k(X_scaled):
    inertias = []
    k_range = range(2, MAX_K_SEARCH + 1)
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        km.fit(X_scaled)
        inertias.append(km.inertia_)

    os.makedirs(FIGURES_PATH, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(list(k_range), inertias, marker="o", color="steelblue")
    ax.set_xlabel("k")
    ax.set_ylabel("Inertia")
    ax.set_title("Elbow Method")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_PATH, "elbow_plot.png"), dpi=150)
    plt.close()
    print("elbow plot saved")


def run_kmeans(X_scaled, k=N_CLUSTERS):
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    labels = km.fit_predict(X_scaled)
    print("cluster sizes:", pd.Series(labels).value_counts().to_dict())
    return labels


def plot_pca_clusters(X_scaled, labels):
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)

    os.makedirs(FIGURES_PATH, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    palette = sns.color_palette("tab10", n_colors=len(np.unique(labels)))
    for i, cid in enumerate(np.unique(labels)):
        mask = labels == cid
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1], s=8, alpha=0.5,
                   color=palette[i], label=f"Cluster {cid}")
    ax.set_title("PCA - Patient Clusters")
    ax.legend(markerscale=3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_PATH, "pca_clusters.png"), dpi=150)
    plt.close()
    return X_pca


def plot_tsne_clusters(X_scaled, labels, sample=5000):
    # tsne on full data takes forever, sample it
    rng = np.random.RandomState(RANDOM_STATE)
    idx = rng.choice(len(X_scaled), min(sample, len(X_scaled)), replace=False)
    X_s = X_scaled[idx]
    lab_s = labels[idx]

    tsne = TSNE(n_components=2, random_state=RANDOM_STATE, perplexity=30, max_iter=1000)
    X_tsne = tsne.fit_transform(X_s)

    os.makedirs(FIGURES_PATH, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    palette = sns.color_palette("tab10", n_colors=len(np.unique(lab_s)))
    for i, cid in enumerate(np.unique(lab_s)):
        mask = lab_s == cid
        ax.scatter(X_tsne[mask, 0], X_tsne[mask, 1], s=8, alpha=0.5,
                   color=palette[i], label=f"Cluster {cid}")
    ax.set_title("t-SNE - Patient Clusters (sampled)")
    ax.legend(markerscale=3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_PATH, "tsne_clusters.png"), dpi=150)
    plt.close()


def analyze_cluster_risk(df, labels):
    df = df.copy()
    df["cluster"] = labels
    risk = (
        df.groupby("cluster")[TARGET_COLUMN]
        .agg(["mean", "count"])
        .rename(columns={"mean": "readmission_rate", "count": "n_patients"})
        .sort_values("readmission_rate", ascending=False)
    )
    print("\ncluster risk table:\n", risk)

    os.makedirs(FIGURES_PATH, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(risk.index.astype(str), risk["readmission_rate"], color="steelblue")
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Readmission Rate")
    ax.set_title("Risk by Cluster")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_PATH, "cluster_risk_bar.png"), dpi=150)
    plt.close()
    return risk


def main():
    df = load_data()
    X = df.drop(columns=[TARGET_COLUMN])
    X_scaled, _ = scale_features(X)

    find_optimal_k(X_scaled)
    labels = run_kmeans(X_scaled)
    plot_pca_clusters(X_scaled, labels)
    plot_tsne_clusters(X_scaled, labels)
    analyze_cluster_risk(df, labels)
    print("clustering done.")


if __name__ == "__main__":
    main()