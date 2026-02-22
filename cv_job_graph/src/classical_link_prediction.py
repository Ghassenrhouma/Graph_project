"""
Step 5 — Classical Link Prediction (Comparison)
Applies Common Neighbors, Jaccard, and Adamic-Adar adapted for bipartite graphs.
Combines topological scores with attribute matching (domain + skill overlap)
to handle the sparsity of the bipartite graph.
"""

import os
import json
import random
import numpy as np
import pandas as pd
import networkx as nx
from networkx.algorithms import bipartite
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
random.seed(SEED)
np.random.seed(SEED)


def _compute_attribute_scores(cv_df, job_df, cv_list, job_list, cv_idx, job_idx):
    """
    Compute attribute-based similarity between CVs and Jobs.
    - Domain match: 1.0 if same domain, 0.0 otherwise
    - Skill overlap: Jaccard similarity between CV skills and Job required_skills
    Returns a (n_cv x n_job) matrix of attribute scores in [0, 1].
    """
    n_cv = len(cv_list)
    n_job = len(job_list)
    attr_matrix = np.zeros((n_cv, n_job), dtype=float)

    # Build lookup dicts
    cv_domain = dict(zip(cv_df["cv_id"], cv_df["domain"]))
    job_domain = dict(zip(job_df["job_id"], job_df["domain"]))
    cv_skills = {}
    for _, row in cv_df.iterrows():
        skills = set(s.strip().lower() for s in str(row.get("skills", "")).split(",") if s.strip())
        cv_skills[row["cv_id"]] = skills
    job_skills = {}
    for _, row in job_df.iterrows():
        skills = set(s.strip().lower() for s in str(row.get("required_skills", "")).split(",") if s.strip())
        job_skills[row["job_id"]] = skills

    for i, cv_id in enumerate(cv_list):
        for j, job_id in enumerate(job_list):
            # Domain match (0 or 1)
            domain_match = 1.0 if cv_domain.get(cv_id) == job_domain.get(job_id) else 0.0

            # Skill Jaccard overlap
            cs = cv_skills.get(cv_id, set())
            js = job_skills.get(job_id, set())
            if cs or js:
                skill_jaccard = len(cs & js) / len(cs | js) if (cs | js) else 0.0
            else:
                skill_jaccard = 0.0

            # Combined attribute score: weighted average
            attr_matrix[i, j] = 0.5 * domain_match + 0.5 * skill_jaccard

    return attr_matrix


def classical_link_prediction():
    """Main entry point: hold out edges, predict with classical methods, evaluate."""
    from src.graph_analysis import load_graph

    G, cv_df, job_df, edges_df = load_graph()
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    fig_dir = os.path.join(os.path.dirname(__file__), "..", "outputs", "figures")
    os.makedirs(fig_dir, exist_ok=True)

    cv_nodes_set = {n for n, d in G.nodes(data=True) if d.get("bipartite") == 0}
    job_nodes_set = {n for n, d in G.nodes(data=True) if d.get("bipartite") == 1}

    cv_list = sorted(cv_nodes_set)
    job_list = sorted(job_nodes_set)
    cv_idx = {n: i for i, n in enumerate(cv_list)}
    job_idx = {n: i for i, n in enumerate(job_list)}

    # Hold out 20% of edges
    all_edges = list(G.edges())
    random.shuffle(all_edges)
    split_idx = int(len(all_edges) * 0.8)
    train_edges = all_edges[:split_idx]
    test_edges = all_edges[split_idx:]
    # Normalize test set so CV is always first
    test_set = set()
    for u, v in test_edges:
        if u in cv_nodes_set:
            test_set.add((u, v))
        else:
            test_set.add((v, u))

    print(f"  Train edges: {len(train_edges)}, Test edges: {len(test_edges)}")

    # Training edge set (normalized: CV first)
    train_set = set()
    for u, v in train_edges:
        if u in cv_nodes_set:
            train_set.add((u, v))
        else:
            train_set.add((v, u))

    # Build biadjacency matrix from TRAINING edges only
    n_cv = len(cv_list)
    n_job = len(job_list)
    A = np.zeros((n_cv, n_job), dtype=float)
    for u, v in train_edges:
        if u in cv_idx and v in job_idx:
            A[cv_idx[u], job_idx[v]] = 1.0
        elif v in cv_idx and u in job_idx:
            A[cv_idx[v], job_idx[u]] = 1.0

    # --- Compute attribute-based similarity ---
    print("  Computing attribute-based similarity (domain + skill overlap)...")
    attr_matrix = _compute_attribute_scores(cv_df, job_df, cv_list, job_list, cv_idx, job_idx)

    # --- Compute topological scores ---
    # CV-CV similarity via shared jobs: S = A @ A^T
    S_cv = A @ A.T

    # Job degrees (from training graph)
    job_degrees_train = A.sum(axis=0)

    # Common Neighbors: (A @ A^T) @ A — counts length-3 bipartite paths
    print("  Computing Common Neighbors scores...")
    CN_matrix = S_cv @ A

    # Jaccard: normalized CN
    print("  Computing Jaccard scores...")
    cv_proj_degree = (S_cv > 0).sum(axis=1).reshape(-1, 1)
    job_bip_degree = A.sum(axis=0).reshape(1, -1)
    jaccard_denom = cv_proj_degree + job_bip_degree - CN_matrix
    jaccard_denom = np.where(jaccard_denom > 0, jaccard_denom, 1)
    JC_matrix = CN_matrix / jaccard_denom

    # Adamic-Adar: weight paths by 1/log(intermediate node degree)
    print("  Computing Adamic-Adar scores...")
    log_degrees = np.log(np.maximum(job_degrees_train, 2))
    A_weighted = A / log_degrees
    AA_matrix = (A_weighted @ A.T) @ A

    # --- Normalize topological scores to [0, 1] and combine with attributes ---
    # Normalization: divide by max (avoid div by 0)
    def _normalize(M):
        mx = M.max()
        return M / mx if mx > 0 else M

    CN_norm = _normalize(CN_matrix)
    JC_norm = _normalize(JC_matrix)
    AA_norm = _normalize(AA_matrix)

    # Combined scores: 60% topology + 40% attributes
    # This ensures topology is primary but attributes break ties on sparse regions
    TOPO_WEIGHT = 0.6
    ATTR_WEIGHT = 0.4

    methods_matrices = {
        "Common Neighbors": TOPO_WEIGHT * CN_norm + ATTR_WEIGHT * attr_matrix,
        "Jaccard": TOPO_WEIGHT * JC_norm + ATTR_WEIGHT * attr_matrix,
        "Adamic-Adar": TOPO_WEIGHT * AA_norm + ATTR_WEIGHT * attr_matrix,
    }

    # Extract top predictions for each method (excluding training edges)
    methods = {}
    for method_name, score_matrix in methods_matrices.items():
        scores = []
        for i in range(n_cv):
            for j in range(n_job):
                cv_id = cv_list[i]
                job_id = job_list[j]
                if (cv_id, job_id) in train_set:
                    continue
                s = score_matrix[i, j]
                if s > 0:
                    scores.append((cv_id, job_id, float(s)))
        scores.sort(key=lambda x: -x[2])
        methods[method_name] = scores

    # Save all predictions
    all_predictions = []
    for method_name, scores in methods.items():
        for cv_id, job_id, score in scores[:100]:
            all_predictions.append({
                "cv_id": cv_id, "job_id": job_id,
                "method": method_name, "score": round(score, 4)
            })

    pred_df = pd.DataFrame(all_predictions)
    pred_df.to_csv(os.path.join(data_dir, "predicted_links_classical.csv"), index=False)
    print(f"  Saved predicted_links_classical.csv ({len(pred_df)} rows)")

    # Evaluate Precision@K and Recall@K
    print(f"\n  === Link Prediction Evaluation ===")
    eval_results = {}
    for method_name, scores in methods.items():
        predicted_pairs = [(cv, job) for cv, job, _ in scores]
        metrics = {}
        for K in [10, 50, 100]:
            top_k = set(predicted_pairs[:K])
            hits = top_k & test_set
            precision = len(hits) / K if K > 0 else 0
            recall = len(hits) / len(test_set) if len(test_set) > 0 else 0
            metrics[K] = {"precision": precision, "recall": recall}

        eval_results[method_name] = metrics
        print(f"\n  {method_name}:")
        for K in [10, 50, 100]:
            p = metrics[K]["precision"]
            r = metrics[K]["recall"]
            print(f"    @{K:3d}: Precision={p:.4f}, Recall={r:.4f}")

    # --- LLM predictions overlap & evaluation ---
    llm_pred_path = os.path.join(data_dir, "predicted_links_llm.csv")
    cv_emb_path = os.path.join(data_dir, "cv_embeddings.npy")
    job_emb_path = os.path.join(data_dir, "job_embeddings.npy")

    if os.path.exists(cv_emb_path) and os.path.exists(job_emb_path):
        from sklearn.metrics.pairwise import cosine_similarity as cos_sim

        cv_embeddings = np.load(cv_emb_path)
        job_embeddings = np.load(job_emb_path)
        sim_matrix = cos_sim(cv_embeddings, job_embeddings)

        # Score all non-training pairs (including held-out test edges)
        llm_scores = []
        for i, cv_id in enumerate(cv_list):
            for j, job_id in enumerate(job_list):
                if (cv_id, job_id) not in train_set:
                    llm_scores.append((cv_id, job_id, float(sim_matrix[i, j])))
        llm_scores.sort(key=lambda x: -x[2])

        # Overlap with classical methods
        if os.path.exists(llm_pred_path):
            llm_df = pd.read_csv(llm_pred_path)
            llm_pairs = set(zip(llm_df["cv_id"], llm_df["job_id"]))
            print(f"\n  === LLM vs Classical Overlap ===")
            print(f"  LLM predicted links: {len(llm_pairs)}")
            for method_name, scores in methods.items():
                classical_top100 = set((cv, job) for cv, job, _ in scores[:100])
                overlap = len(llm_pairs & classical_top100)
                print(f"  Overlap with {method_name} (top-100): {overlap}")

        # Evaluate LLM Precision@K on the same train/test split
        llm_all_pairs = [(cv, job) for cv, job, _ in llm_scores]
        llm_metrics = {}
        for K in [10, 50, 100]:
            top_k = set(llm_all_pairs[:K])
            hits = top_k & test_set
            precision = len(hits) / K if K > 0 else 0
            recall = len(hits) / len(test_set) if len(test_set) > 0 else 0
            llm_metrics[K] = {"precision": precision, "recall": recall}

        eval_results["LLM (Embeddings)"] = llm_metrics
        print(f"\n  LLM (Embeddings):")
        for K in [10, 50, 100]:
            p = llm_metrics[K]["precision"]
            r = llm_metrics[K]["recall"]
            print(f"    @{K:3d}: Precision={p:.4f}, Recall={r:.4f}")
    else:
        print("  LLM embeddings not found, skipping LLM evaluation.")

    # --- Bar chart ---
    _plot_comparison(eval_results, fig_dir)

    # Save evaluation results to JSON for the report
    report_dir = os.path.join(os.path.dirname(__file__), "..", "outputs", "reports")
    os.makedirs(report_dir, exist_ok=True)
    eval_json_path = os.path.join(report_dir, "link_prediction_eval.json")
    with open(eval_json_path, "w", encoding="utf-8") as f:
        json.dump(eval_results, f, indent=2)
    print(f"  Saved evaluation metrics: {eval_json_path}")

    return eval_results


def _plot_comparison(eval_results, fig_dir):
    """Grouped bar chart comparing Precision@K and Recall@K for all methods."""
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    method_names = list(eval_results.keys())
    K_values = [10, 50, 100]
    n_methods = len(method_names)
    n_k = len(K_values)

    bar_width = 0.2
    x = np.arange(n_methods)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    # --- Precision chart ---
    ax = axes[0]
    for idx, K in enumerate(K_values):
        precisions = [eval_results[m][K]["precision"] for m in method_names]
        offset = (idx - (n_k - 1) / 2) * bar_width
        bars = ax.bar(x + offset, precisions, bar_width, label=f"@{K}",
                       color=colors[idx], edgecolor="black", alpha=0.85)
        for bar, p in zip(bars, precisions):
            if p > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                        f"{p:.3f}", ha="center", va="bottom", fontsize=7)

    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision@K", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(method_names, rotation=20, ha="right", fontsize=9)
    all_p = [eval_results[m][K]["precision"] for m in method_names for K in K_values]
    ax.set_ylim(0, max(max(all_p) * 1.4, 0.05) + 0.01)
    ax.legend(title="K", fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    # --- Recall chart ---
    ax = axes[1]
    for idx, K in enumerate(K_values):
        recalls = [eval_results[m][K]["recall"] for m in method_names]
        offset = (idx - (n_k - 1) / 2) * bar_width
        bars = ax.bar(x + offset, recalls, bar_width, label=f"@{K}",
                       color=colors[idx], edgecolor="black", alpha=0.85)
        for bar, r in zip(bars, recalls):
            if r > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                        f"{r:.3f}", ha="center", va="bottom", fontsize=7)

    ax.set_ylabel("Recall", fontsize=12)
    ax.set_title("Recall@K", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(method_names, rotation=20, ha="right", fontsize=9)
    all_r = [eval_results[m][K]["recall"] for m in method_names for K in K_values]
    ax.set_ylim(0, max(max(all_r) * 1.4, 0.05) + 0.01)
    ax.legend(title="K", fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Link Prediction \u2014 Precision & Recall @K Comparison",
                 fontsize=15, fontweight="bold")
    fig.tight_layout()

    path = os.path.join(fig_dir, "link_prediction_comparison.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


if __name__ == "__main__":
    classical_link_prediction()
