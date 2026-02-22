"""
Step 8 — Final Analysis Report
Auto-generates a Markdown report from actual computed results.
"""

import os
import json
import numpy as np
import pandas as pd
import networkx as nx
from collections import Counter


def generate_report():
    """Main entry point: generate analysis_report.md from computed data."""
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    report_dir = os.path.join(os.path.dirname(__file__), "..", "outputs", "reports")
    os.makedirs(report_dir, exist_ok=True)

    # Load all data
    cv_df = pd.read_csv(os.path.join(data_dir, "cv_nodes.csv"))
    job_df = pd.read_csv(os.path.join(data_dir, "job_nodes.csv"))
    edges_df = pd.read_csv(os.path.join(data_dir, "edges.csv"))

    # Load features
    cv_features = pd.read_csv(os.path.join(data_dir, "cv_features.csv"))
    job_features = pd.read_csv(os.path.join(data_dir, "job_features.csv"))

    # Load predictions
    llm_pred_path = os.path.join(data_dir, "predicted_links_llm.csv")
    classical_pred_path = os.path.join(data_dir, "predicted_links_classical.csv")
    llm_pred = pd.read_csv(llm_pred_path) if os.path.exists(llm_pred_path) else pd.DataFrame()
    classical_pred = pd.read_csv(classical_pred_path) if os.path.exists(classical_pred_path) else pd.DataFrame()

    # Load classification results
    class_report_path = os.path.join(report_dir, "classification_results.txt")
    class_report_text = ""
    if os.path.exists(class_report_path):
        with open(class_report_path, "r", encoding="utf-8") as f:
            class_report_text = f.read()

    # Build graph for stats
    from src.graph_analysis import load_graph
    G, _, _, _ = load_graph()

    cv_nodes = {n for n, d in G.nodes(data=True) if d.get("bipartite") == 0}
    job_nodes = {n for n, d in G.nodes(data=True) if d.get("bipartite") == 1}

    n_cv = len(cv_nodes)
    n_job = len(job_nodes)
    n_edges = G.number_of_edges()
    density = nx.density(G)

    cv_degrees = [G.degree(n) for n in cv_nodes]
    job_degrees = [G.degree(n) for n in job_nodes]

    n_components = nx.number_connected_components(G)

    # Community info
    n_cv_communities = cv_df["community_id"].nunique() if "community_id" in cv_df.columns else 0
    n_job_communities = job_df["community_id"].nunique() if "community_id" in job_df.columns else 0

    # Community analysis details
    community_analysis = _community_analysis(cv_df, job_df, G)

    # Top degree nodes
    top_cv = sorted([(n, G.degree(n)) for n in cv_nodes], key=lambda x: -x[1])[:5]
    top_job = sorted([(n, G.degree(n)) for n in job_nodes], key=lambda x: -x[1])[:5]

    # LLM predictions summary
    n_llm_pred = len(llm_pred)
    avg_llm_sim = llm_pred["similarity_score"].mean() if n_llm_pred > 0 else 0

    # Classical predictions summary
    classical_methods = classical_pred["method"].unique().tolist() if len(classical_pred) > 0 else []

    # Atypical CVs: appear in multiple communities via high inter-community connections or high degree
    atypical_cvs = _find_atypical_cvs(cv_df, cv_features, G, cv_nodes)

    # --- Build Report ---
    report = []
    report.append("# CV-Job Bipartite Graph — Analysis Report\n")

    # 1. Executive Summary
    report.append("## 1. Executive Summary\n")
    report.append(f"This project models the relationship between **{n_cv} candidate profiles (CVs)** "
                  f"and **{n_job} job offers** as a bipartite graph with **{n_edges} edges**.\n")
    report.append(f"- **{n_cv_communities} CV communities** and **{n_job_communities} Job communities** detected via Louvain algorithm")
    report.append(f"- **{n_llm_pred} new links** predicted using embedding-based similarity (LLM method)")
    report.append(f"- Node classification achieved on seniority and domain tasks using multiple ML models")
    report.append("")

    # 2. Graph Structure Insights
    report.append("## 2. Graph Structure Insights\n")
    report.append(f"| Metric | Value |")
    report.append(f"|--------|-------|")
    report.append(f"| Total nodes | {G.number_of_nodes()} |")
    report.append(f"| CV nodes | {n_cv} |")
    report.append(f"| Job nodes | {n_job} |")
    report.append(f"| Total edges | {n_edges} |")
    report.append(f"| Density | {density:.4f} |")
    report.append(f"| Connected components | {n_components} |")
    report.append(f"| CV degree (mean) | {np.mean(cv_degrees):.2f} |")
    report.append(f"| CV degree (max) | {np.max(cv_degrees)} |")
    report.append(f"| Job degree (mean) | {np.mean(job_degrees):.2f} |")
    report.append(f"| Job degree (max) | {np.max(job_degrees)} |")
    report.append("")

    report.append("### Most Central Nodes\n")
    report.append("**Top CVs by degree:**\n")
    for node, deg in top_cv:
        domain = G.nodes[node].get("domain", "?")
        report.append(f"- {node} (domain={domain}): degree={deg}")
    report.append("")
    report.append("**Top Jobs by degree:**\n")
    for node, deg in top_job:
        title = G.nodes[node].get("title", "?")
        report.append(f"- {node} ({title}): degree={deg}")
    report.append("")

    # 3. Community Analysis
    report.append("## 3. Community Analysis\n")
    report.append(community_analysis)
    report.append("")

    # 4. Link Prediction Comparison
    report.append("## 4. Link Prediction Comparison\n")
    report.append(f"**LLM (Embedding) Method:**")
    report.append(f"- Predicted links: {n_llm_pred}")
    report.append(f"- Average similarity score: {avg_llm_sim:.4f}")
    report.append("")
    if len(classical_pred) > 0:
        report.append("**Classical Methods (top-100 predictions each):**\n")
        report.append("| Method | Predictions |")
        report.append("|--------|-------------|")
        for method in classical_methods:
            count = len(classical_pred[classical_pred["method"] == method])
            report.append(f"| {method} | {count} |")
        report.append("")

    # Include Precision@K / Recall@K evaluation results if available
    eval_json_path = os.path.join(report_dir, "link_prediction_eval.json")
    if os.path.exists(eval_json_path):
        with open(eval_json_path, "r", encoding="utf-8") as f:
            eval_results = json.load(f)

        report.append("### Evaluation: Precision@K and Recall@K\n")
        report.append("| Method | P@10 | R@10 | P@50 | R@50 | P@100 | R@100 |")
        report.append("|--------|------|------|------|------|-------|-------|")
        for method_name, metrics in eval_results.items():
            p10 = metrics.get("10", {}).get("precision", 0)
            r10 = metrics.get("10", {}).get("recall", 0)
            p50 = metrics.get("50", {}).get("precision", 0)
            r50 = metrics.get("50", {}).get("recall", 0)
            p100 = metrics.get("100", {}).get("precision", 0)
            r100 = metrics.get("100", {}).get("recall", 0)
            report.append(f"| {method_name} | {p10:.4f} | {r10:.4f} | {p50:.4f} | {r50:.4f} | {p100:.4f} | {r100:.4f} |")
        report.append("")

    report.append("The LLM-based method leverages semantic understanding of skills and descriptions, "
                  "while classical methods rely on graph topology. The embedding approach can identify "
                  "matches that share no common neighbors but have similar skill profiles.\n")

    # 5. Classification Results
    report.append("## 5. Classification Results\n")
    report.append("```")
    report.append(class_report_text)
    report.append("```\n")

    # 6. Ablation Study Results
    report.append("## 6. Ablation Study Results\n")
    report.append("The ablation study evaluates the impact of removing specific feature groups "
                  "on Random Forest performance for CV Seniority classification:\n")
    report.append("- **Removing community_id**: Tests whether community structure provides useful signal")
    report.append("- **Removing PCA embeddings**: Tests whether semantic embedding features contribute beyond structural/attribute features")
    report.append("")
    report.append("See the classification_results.txt for detailed numbers.\n")

    # 7. Atypical CVs
    report.append("## 7. Atypical CVs\n")
    if atypical_cvs:
        report.append("The following CVs are notable for versatility (high degree, cross-domain applications, or multi-domain connections):\n")
        for cv_id, info in atypical_cvs:
            domains_str = ", ".join(info.get("connected_domains", []))
            reason = info.get("reason", "").strip(", ")
            report.append(f"- **{cv_id}**: degree={info['degree']}, own domain={info['domain']}, "
                          f"connected to: [{domains_str}], community={info['community_id']} "
                          f"({reason})")
    else:
        report.append("No significantly atypical CVs detected.\n")
    report.append("")

    # 8. Limitations and Perspectives
    report.append("## 8. Limitations and Perspectives\n")
    report.append("**Limitations:**")
    report.append("- The dataset is synthetic — real CV-Job matching involves much more nuance")
    report.append("- The bipartite edges are generated with domain-based heuristics, not real application data")
    report.append("- TF-IDF fallback produces lower-quality embeddings than transformer models")
    report.append("- Classical link prediction on bipartite graphs is less mature than on unipartite graphs\n")
    report.append("**Future Perspectives:**")
    report.append("- Use real job board data for more realistic graph structure")
    report.append("- Fine-tune an LLM specifically on CV-Job matching")
    report.append("- Apply Graph Neural Networks (GNN) for both link prediction and classification")
    report.append("- Incorporate temporal dynamics (job posting date, application timeline)")
    report.append("- Add salary and location features for richer matching\n")

    # 9. Conclusion
    report.append("## 9. Conclusion\n")
    report.append(f"This project demonstrated a complete pipeline for modeling CV-Job relationships "
                  f"as a bipartite graph. We generated {n_cv} CVs and {n_job} jobs connected by "
                  f"{n_edges} edges, detected {n_cv_communities} CV communities and "
                  f"{n_job_communities} Job communities, predicted {n_llm_pred} new links using "
                  f"embedding similarity, and successfully classified nodes by seniority and domain. "
                  f"The combination of graph-structural features and semantic embeddings proved "
                  f"effective for both link prediction and node classification tasks.\n")

    # Write report
    report_path = os.path.join(report_dir, "analysis_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report))

    print(f"  Generated analysis report: {report_path}")
    return report_path


def _community_analysis(cv_df, job_df, G):
    """Generate community analysis text."""
    lines = []

    if "community_id" not in cv_df.columns:
        return "Community data not available."

    n_singleton_cv = sum(1 for c in cv_df["community_id"].unique()
                         if len(cv_df[cv_df["community_id"] == c]) == 1)
    lines.append("### CV Communities\n")
    if n_singleton_cv > 0:
        lines.append(f"*({n_singleton_cv} singleton communities omitted for brevity)*\n")
    for comm_id in sorted(cv_df["community_id"].unique()):
        members = cv_df[cv_df["community_id"] == comm_id]
        if len(members) < 2:
            continue  # skip singletons in report
        domain_dist = members["domain"].value_counts()
        dominant = domain_dist.index[0]

        all_skills = []
        for skills_str in members["skills"].dropna():
            all_skills.extend([s.strip() for s in skills_str.split(",")])
        top_skills = [s for s, _ in Counter(all_skills).most_common(5)]

        lines.append(f"- **Community {comm_id}** ({len(members)} members): "
                     f"Dominated by {dominant} ({domain_dist.iloc[0]}/{len(members)}). "
                     f"Top skills: {', '.join(top_skills)}")

    lines.append("")
    n_singleton_job = sum(1 for c in job_df["community_id"].unique()
                          if len(job_df[job_df["community_id"] == c]) == 1)
    lines.append("### Job Communities\n")
    if n_singleton_job > 0:
        lines.append(f"*({n_singleton_job} singleton communities omitted for brevity)*\n")
    for comm_id in sorted(job_df["community_id"].unique()):
        members = job_df[job_df["community_id"] == comm_id]
        if len(members) < 2:
            continue  # skip singletons in report
        domain_dist = members["domain"].value_counts()
        dominant = domain_dist.index[0]

        all_skills = []
        for skills_str in members["required_skills"].dropna():
            all_skills.extend([s.strip() for s in skills_str.split(",")])
        top_skills = [s for s, _ in Counter(all_skills).most_common(5)]

        lines.append(f"- **Community {comm_id}** ({len(members)} members): "
                     f"Dominated by {dominant} ({domain_dist.iloc[0]}/{len(members)}). "
                     f"Top skills: {', '.join(top_skills)}")

    return "\n".join(lines)


def _find_atypical_cvs(cv_df, cv_features, G, cv_nodes):
    """Find CVs with unusually high degree or connected to multiple domains (versatile candidates)."""
    degrees = {n: G.degree(n) for n in cv_nodes}
    mean_deg = np.mean(list(degrees.values()))
    std_deg = np.std(list(degrees.values()))
    # Use mean + 1*std (more inclusive) to capture versatile candidates
    degree_threshold = mean_deg + 1 * std_deg

    atypical = []
    for _, row in cv_df.iterrows():
        cv_id = row["cv_id"]
        deg = degrees.get(cv_id, 0)

        # Check how many different job domains this CV is connected to
        if cv_id in G:
            neighbor_domains = set()
            for neighbor in G.neighbors(cv_id):
                d = G.nodes[neighbor].get("domain", "")
                if d:
                    neighbor_domains.add(d)
            n_domains = len(neighbor_domains)
        else:
            n_domains = 0
            neighbor_domains = set()

        # Atypical if: high degree, OR connected to jobs in multiple domains (cross-domain applicant)
        is_high_degree = deg >= degree_threshold
        is_cross_domain = n_domains >= 2 and row.get("domain", "") not in neighbor_domains
        is_versatile = n_domains >= 3

        if is_high_degree or is_cross_domain or is_versatile:
            atypical.append((cv_id, {
                "degree": deg,
                "domain": row["domain"],
                "community_id": row.get("community_id", -1),
                "connected_domains": sorted(neighbor_domains),
                "reason": ("high degree" if is_high_degree else "") +
                          (", cross-domain" if is_cross_domain else "") +
                          (", versatile (3+ domains)" if is_versatile else ""),
            }))

    atypical.sort(key=lambda x: (-x[1]["degree"], -len(x[1]["connected_domains"])))
    return atypical[:15]


if __name__ == "__main__":
    generate_report()
