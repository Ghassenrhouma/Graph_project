"""
Step 4 — LLM-Based Link Prediction
Uses sentence embeddings (or TF-IDF fallback) to predict CV-Job links via cosine similarity.
"""

import os
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

SEED = 42
SIMILARITY_THRESHOLD = 0.55


def _generate_cv_description(row):
    """Create a text description for a CV node.
    Omits seniority label so PCA embeddings don't leak the classification target.
    Includes experience years as natural text (legitimate CV info).
    """
    return (f"Professional profile with {row['experience_years']} years of experience. "
            f"Skills: {row['skills']}. "
            f"Education: {row['education_level']}'s degree. "
            f"Field: {row['domain']}.")


def _generate_job_description(row):
    """Create a text description for a Job node.
    Deliberately omits job title (which encodes domain) so that
    PCA embedding features don't leak the domain classification target.
    """
    return (f"Job opening at {row['company']}. "
            f"Required skills: {row['required_skills']}. "
            f"Level: {row['level']}.")


def predict_links_llm():
    """Main entry point: compute embeddings and predict links."""
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")

    cv_df = pd.read_csv(os.path.join(data_dir, "cv_nodes.csv"))
    job_df = pd.read_csv(os.path.join(data_dir, "job_nodes.csv"))
    edges_df = pd.read_csv(os.path.join(data_dir, "edges.csv"))

    # Generate text descriptions
    cv_texts = cv_df.apply(_generate_cv_description, axis=1).tolist()
    job_texts = job_df.apply(_generate_job_description, axis=1).tolist()

    # Try sentence-transformers, fall back to TF-IDF
    cv_embeddings, job_embeddings, method_used = _compute_embeddings(cv_texts, job_texts)

    print(f"  Embedding method used: {method_used}")
    print(f"  CV embeddings shape: {cv_embeddings.shape}")
    print(f"  Job embeddings shape: {job_embeddings.shape}")

    # Save embeddings
    np.save(os.path.join(data_dir, "cv_embeddings.npy"), cv_embeddings)
    np.save(os.path.join(data_dir, "job_embeddings.npy"), job_embeddings)
    print(f"  Saved embeddings to data/cv_embeddings.npy and data/job_embeddings.npy")

    # Compute cosine similarity matrix (CV x Job)
    sim_matrix = cosine_similarity(cv_embeddings, job_embeddings)

    # Find existing edges to exclude
    existing_edges = set(zip(edges_df["cv_id"], edges_df["job_id"]))

    # Predict links for non-existing edges above threshold
    predicted_links = []
    total_candidates = 0

    for i, cv_id in enumerate(cv_df["cv_id"]):
        for j, job_id in enumerate(job_df["job_id"]):
            if (cv_id, job_id) not in existing_edges:
                total_candidates += 1
                score = sim_matrix[i, j]
                if score >= SIMILARITY_THRESHOLD:
                    predicted_links.append({
                        "cv_id": cv_id,
                        "job_id": job_id,
                        "similarity_score": round(float(score), 4),
                    })

    predicted_df = pd.DataFrame(predicted_links)
    predicted_df = predicted_df.sort_values("similarity_score", ascending=False).reset_index(drop=True)
    predicted_df.to_csv(os.path.join(data_dir, "predicted_links_llm.csv"), index=False)

    print(f"\n  Total candidate pairs evaluated: {total_candidates}")
    print(f"  Predicted links (similarity >= {SIMILARITY_THRESHOLD}): {len(predicted_df)}")

    if len(predicted_df) > 0:
        print(f"\n  Top 10 highest-similarity predicted pairs:")
        for _, row in predicted_df.head(10).iterrows():
            print(f"    {row['cv_id']} <-> {row['job_id']}  (similarity={row['similarity_score']:.4f})")

    return cv_embeddings, job_embeddings, predicted_df


def _compute_embeddings(cv_texts, job_texts):
    """Try sentence-transformers first, fall back to TF-IDF."""
    try:
        from sentence_transformers import SentenceTransformer
        print("  Loading sentence-transformers model (all-MiniLM-L6-v2)...")
        model = SentenceTransformer("all-MiniLM-L6-v2")
        cv_emb = model.encode(cv_texts, show_progress_bar=False)
        job_emb = model.encode(job_texts, show_progress_bar=False)
        return np.array(cv_emb), np.array(job_emb), "sentence-transformers (all-MiniLM-L6-v2)"
    except ImportError:
        print("  sentence-transformers not available, falling back to TF-IDF...")

    from sklearn.feature_extraction.text import TfidfVectorizer
    all_texts = cv_texts + job_texts
    vectorizer = TfidfVectorizer(max_features=500)
    all_emb = vectorizer.fit_transform(all_texts).toarray()
    cv_emb = all_emb[:len(cv_texts)]
    job_emb = all_emb[len(cv_texts):]
    return cv_emb, job_emb, "TF-IDF (fallback)"


if __name__ == "__main__":
    predict_links_llm()
