"""
Step 3 — Community Detection
Projects the bipartite graph and applies Louvain community detection.
"""

import os
import random
import pandas as pd
import networkx as nx
from networkx.algorithms import bipartite
from collections import Counter
import community as community_louvain
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

SEED = 42
random.seed(SEED)


def detect_communities():
    """Main entry point: detect communities on CV and Job projections, plus skill co-occurrence."""
    from src.graph_analysis import load_graph

    G, cv_df, job_df, edges_df = load_graph()
    fig_dir = os.path.join(os.path.dirname(__file__), "..", "outputs", "figures")
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(fig_dir, exist_ok=True)

    cv_nodes = {n for n, d in G.nodes(data=True) if d.get("bipartite") == 0}
    job_nodes = {n for n, d in G.nodes(data=True) if d.get("bipartite") == 1}

    # --- CV Projection ---
    print("  Projecting bipartite graph onto CV nodes...")
    cv_proj = bipartite.weighted_projected_graph(G, cv_nodes)
    print(f"  CV projection: {cv_proj.number_of_nodes()} nodes, {cv_proj.number_of_edges()} edges")

    cv_partition = community_louvain.best_partition(cv_proj, random_state=SEED)
    cv_communities = {}
    for node, comm_id in cv_partition.items():
        cv_communities.setdefault(comm_id, []).append(node)

    print(f"\n  CV Communities detected: {len(cv_communities)}")
    for comm_id in sorted(cv_communities.keys()):
        members = cv_communities[comm_id]
        domains = [G.nodes[n].get("domain", "?") for n in members]
        all_skills = []
        for n in members:
            skills_str = G.nodes[n].get("skills", "")
            if skills_str:
                all_skills.extend([s.strip() for s in skills_str.split(",")])
        domain_counter = Counter(domains)
        skill_counter = Counter(all_skills)
        dominant_domain = domain_counter.most_common(1)[0][0]
        top_skills = [s for s, _ in skill_counter.most_common(5)]
        print(f"    Community {comm_id}: {len(members)} members, "
              f"dominant domain={dominant_domain}, "
              f"top skills={top_skills}")

    # --- Job Projection ---
    print("\n  Projecting bipartite graph onto Job nodes...")
    job_proj = bipartite.weighted_projected_graph(G, job_nodes)
    print(f"  Job projection: {job_proj.number_of_nodes()} nodes, {job_proj.number_of_edges()} edges")

    job_partition = community_louvain.best_partition(job_proj, random_state=SEED)
    job_communities = {}
    for node, comm_id in job_partition.items():
        job_communities.setdefault(comm_id, []).append(node)

    print(f"\n  Job Communities detected: {len(job_communities)}")
    for comm_id in sorted(job_communities.keys()):
        members = job_communities[comm_id]
        domains = [G.nodes[n].get("domain", "?") for n in members]
        all_skills = []
        for n in members:
            skills_str = G.nodes[n].get("required_skills", "")
            if skills_str:
                all_skills.extend([s.strip() for s in skills_str.split(",")])
        domain_counter = Counter(domains)
        skill_counter = Counter(all_skills)
        dominant_domain = domain_counter.most_common(1)[0][0]
        top_skills = [s for s, _ in skill_counter.most_common(5)]
        print(f"    Community {comm_id}: {len(members)} members, "
              f"dominant domain={dominant_domain}, "
              f"top skills={top_skills}")

    # --- Update CSV files with community_id ---
    cv_df = pd.read_csv(os.path.join(data_dir, "cv_nodes.csv"))
    cv_df["community_id"] = cv_df["cv_id"].map(cv_partition).fillna(-1).astype(int)
    cv_df.to_csv(os.path.join(data_dir, "cv_nodes.csv"), index=False)
    print(f"\n  Updated cv_nodes.csv with community_id column")

    job_df = pd.read_csv(os.path.join(data_dir, "job_nodes.csv"))
    job_df["community_id"] = job_df["job_id"].map(job_partition).fillna(-1).astype(int)
    job_df.to_csv(os.path.join(data_dir, "job_nodes.csv"), index=False)
    print(f"  Updated job_nodes.csv with community_id column")

    # --- Figures ---
    _plot_projection_communities(cv_proj, cv_partition, "CV Communities",
                                  os.path.join(fig_dir, "cv_communities.png"))
    _plot_projection_communities(job_proj, job_partition, "Job Communities",
                                  os.path.join(fig_dir, "job_communities.png"))

    # --- Skill Co-occurrence Graph ---
    _build_skill_cooccurrence(cv_df, fig_dir)

    return cv_partition, job_partition


def _plot_projection_communities(proj_graph, partition, title, save_path):
    """Draw projection graph with nodes colored by community."""
    fig, ax = plt.subplots(figsize=(14, 11))

    pos = nx.spring_layout(proj_graph, seed=SEED, k=0.3)

    communities = set(partition.values())
    cmap = plt.cm.get_cmap("tab20", max(len(communities), 1))
    node_colors = [cmap(partition.get(n, 0)) for n in proj_graph.nodes()]

    # Node size proportional to degree in projection
    degrees = dict(proj_graph.degree())
    node_sizes = [max(degrees[n] * 3, 30) for n in proj_graph.nodes()]

    nx.draw_networkx_nodes(proj_graph, pos, node_color=node_colors,
                           node_size=node_sizes, alpha=0.8, ax=ax,
                           edgecolors="white", linewidths=0.3)
    nx.draw_networkx_edges(proj_graph, pos, alpha=0.06, ax=ax, width=0.5)

    # Legend for communities
    patches = [mpatches.Patch(color=cmap(i), label=f"Community {i}")
               for i in sorted(communities)]
    ax.legend(handles=patches, loc="upper left", fontsize=7, ncol=2,
              framealpha=0.9)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.axis("off")

    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path}")


def _build_skill_cooccurrence(cv_df, fig_dir):
    """Build a skill co-occurrence graph from CVs and detect communities."""
    print("\n  Building skill co-occurrence graph...")
    skill_graph = nx.Graph()

    for _, row in cv_df.iterrows():
        skills_str = row.get("skills", "")
        if pd.isna(skills_str):
            continue
        skills = [s.strip() for s in skills_str.split(",")]
        # Add edges between all pairs
        for i in range(len(skills)):
            for j in range(i + 1, len(skills)):
                if skill_graph.has_edge(skills[i], skills[j]):
                    skill_graph[skills[i]][skills[j]]["weight"] += 1
                else:
                    skill_graph.add_edge(skills[i], skills[j], weight=1)

    print(f"  Skill graph: {skill_graph.number_of_nodes()} skills, "
          f"{skill_graph.number_of_edges()} co-occurrence edges")

    if skill_graph.number_of_nodes() == 0:
        print("  WARNING: Skill graph is empty, skipping visualization.")
        return

    # Community detection on skill graph
    skill_partition = community_louvain.best_partition(skill_graph, random_state=SEED)
    skill_communities = {}
    for node, comm_id in skill_partition.items():
        skill_communities.setdefault(comm_id, []).append(node)

    print(f"  Skill communities detected: {len(skill_communities)}")
    for comm_id in sorted(skill_communities.keys()):
        members = skill_communities[comm_id]
        print(f"    Community {comm_id}: {members}")

    # Plot
    fig, ax = plt.subplots(figsize=(14, 10))
    pos = nx.spring_layout(skill_graph, seed=SEED, k=0.5)

    communities = set(skill_partition.values())
    cmap = plt.cm.get_cmap("tab10", max(len(communities), 1))
    node_colors = [cmap(skill_partition.get(n, 0)) for n in skill_graph.nodes()]

    # Edge width proportional to weight
    weights = [skill_graph[u][v]["weight"] * 0.3 for u, v in skill_graph.edges()]

    nx.draw_networkx_nodes(skill_graph, pos, node_color=node_colors,
                           node_size=200, alpha=0.8, ax=ax)
    nx.draw_networkx_edges(skill_graph, pos, width=weights, alpha=0.3, ax=ax)
    nx.draw_networkx_labels(skill_graph, pos, font_size=7, ax=ax)

    patches = [mpatches.Patch(color=cmap(i), label=f"Cluster {i}")
               for i in sorted(communities)]
    ax.legend(handles=patches, loc="upper left", fontsize=8)
    ax.set_title("Skill Co-occurrence Graph — Communities", fontsize=13)
    ax.axis("off")

    path = os.path.join(fig_dir, "skill_communities.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


if __name__ == "__main__":
    detect_communities()
