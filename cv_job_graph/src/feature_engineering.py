"""
Step 6 — Feature Engineering
Builds feature vectors for CV and Job nodes combining graph metrics, attributes, and embeddings.
"""

import os
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.decomposition import PCA

SEED = 42


def build_features():
    """Main entry point: construct feature matrices for CV and Job nodes."""
    from src.graph_analysis import load_graph

    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")

    G, cv_df, job_df, edges_df = load_graph()

    cv_nodes = {n for n, d in G.nodes(data=True) if d.get("bipartite") == 0}
    job_nodes = {n for n, d in G.nodes(data=True) if d.get("bipartite") == 1}

    # Reload CSVs (they now have community_id from Step 3)
    cv_df = pd.read_csv(os.path.join(data_dir, "cv_nodes.csv"))
    job_df = pd.read_csv(os.path.join(data_dir, "job_nodes.csv"))

    # Betweenness centrality on full graph
    print("  Computing betweenness centrality...")
    betweenness = nx.betweenness_centrality(G)

    # Load embeddings
    cv_emb_path = os.path.join(data_dir, "cv_embeddings.npy")
    job_emb_path = os.path.join(data_dir, "job_embeddings.npy")
    cv_embeddings = np.load(cv_emb_path)
    job_embeddings = np.load(job_emb_path)

    # PCA on CV embeddings (top 10 components)
    n_cv_components = min(10, cv_embeddings.shape[1], cv_embeddings.shape[0])
    pca_cv = PCA(n_components=n_cv_components, random_state=SEED)
    cv_pca = pca_cv.fit_transform(cv_embeddings)

    n_job_components = min(10, job_embeddings.shape[1], job_embeddings.shape[0])
    pca_job = PCA(n_components=n_job_components, random_state=SEED)
    job_pca = pca_job.fit_transform(job_embeddings)

    # --- CV Features ---
    domain_map = {d: i for i, d in enumerate(sorted(cv_df["domain"].unique()))}
    education_map = {"Bachelor": 0, "Master": 1, "PhD": 2}
    seniority_map = {"Junior": 0, "Mid": 1, "Senior": 2}

    cv_features = pd.DataFrame()
    cv_features["cv_id"] = cv_df["cv_id"]
    cv_features["degree"] = cv_df["cv_id"].apply(lambda x: G.degree(x) if x in G else 0)
    cv_features["betweenness_centrality"] = cv_df["cv_id"].apply(lambda x: betweenness.get(x, 0))
    cv_features["community_id"] = cv_df["community_id"].fillna(-1).astype(int)
    cv_features["experience_years"] = cv_df["experience_years"]
    cv_features["education_level_enc"] = cv_df["education_level"].map(education_map).fillna(0).astype(int)
    cv_features["domain_enc"] = cv_df["domain"].map(domain_map).fillna(0).astype(int)
    cv_features["seniority_enc"] = cv_df["seniority"].map(seniority_map).fillna(0).astype(int)

    for k in range(n_cv_components):
        cv_features[f"embedding_pca_{k+1}"] = cv_pca[:, k]

    # --- Job Features ---
    job_domain_map = {d: i for i, d in enumerate(sorted(job_df["domain"].unique()))}
    level_map = {"Junior": 0, "Mid": 1, "Senior": 2}

    job_features = pd.DataFrame()
    job_features["job_id"] = job_df["job_id"]
    job_features["degree"] = job_df["job_id"].apply(lambda x: G.degree(x) if x in G else 0)
    job_features["betweenness_centrality"] = job_df["job_id"].apply(lambda x: betweenness.get(x, 0))
    job_features["community_id"] = job_df["community_id"].fillna(-1).astype(int)
    job_features["level_enc"] = job_df["level"].map(level_map).fillna(0).astype(int)
    job_features["domain_enc"] = job_df["domain"].map(job_domain_map).fillna(0).astype(int)

    for k in range(n_job_components):
        job_features[f"embedding_pca_{k+1}"] = job_pca[:, k]

    # Handle missing values
    cv_missing = cv_features.isnull().sum().sum()
    job_missing = job_features.isnull().sum().sum()
    if cv_missing > 0:
        print(f"  WARNING: {cv_missing} missing values in CV features — filling with 0")
        cv_features = cv_features.fillna(0)
    if job_missing > 0:
        print(f"  WARNING: {job_missing} missing values in Job features — filling with 0")
        job_features = job_features.fillna(0)

    # Save
    cv_features.to_csv(os.path.join(data_dir, "cv_features.csv"), index=False)
    job_features.to_csv(os.path.join(data_dir, "job_features.csv"), index=False)

    print(f"\n  CV features shape: {cv_features.shape}")
    print(f"  Job features shape: {job_features.shape}")
    print(f"  CV missing values: {cv_missing}")
    print(f"  Job missing values: {job_missing}")
    print(f"  Saved cv_features.csv and job_features.csv")

    return cv_features, job_features


if __name__ == "__main__":
    build_features()
