"""
Step 2 — Graph Construction and Structural Analysis
Builds a bipartite graph from CSV data and computes structural metrics.
"""

import os
import numpy as np
import pandas as pd
import networkx as nx
from networkx.algorithms import bipartite
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


def load_graph():
    """Load CSVs and build a bipartite NetworkX graph."""
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    cv_df = pd.read_csv(os.path.join(data_dir, "cv_nodes.csv"))
    job_df = pd.read_csv(os.path.join(data_dir, "job_nodes.csv"))
    edges_df = pd.read_csv(os.path.join(data_dir, "edges.csv"))

    G = nx.Graph()

    # Add CV nodes (bipartite=0)
    for _, row in cv_df.iterrows():
        G.add_node(row["cv_id"], bipartite=0, node_type="cv",
                    domain=row["domain"], experience_years=row["experience_years"],
                    education_level=row["education_level"], skills=row["skills"],
                    seniority=row["seniority"], name=row["name"])

    # Add Job nodes (bipartite=1)
    for _, row in job_df.iterrows():
        G.add_node(row["job_id"], bipartite=1, node_type="job",
                    domain=row["domain"], level=row["level"],
                    title=row["title"], company=row["company"],
                    required_skills=row["required_skills"])

    # Add edges
    for _, row in edges_df.iterrows():
        if row["cv_id"] in G.nodes and row["job_id"] in G.nodes:
            G.add_edge(row["cv_id"], row["job_id"])

    return G, cv_df, job_df, edges_df


def analyze_graph():
    """Main entry point: perform structural analysis and save figures."""
    G, cv_df, job_df, edges_df = load_graph()
    fig_dir = os.path.join(os.path.dirname(__file__), "..", "outputs", "figures")
    os.makedirs(fig_dir, exist_ok=True)

    cv_nodes = {n for n, d in G.nodes(data=True) if d.get("bipartite") == 0}
    job_nodes = {n for n, d in G.nodes(data=True) if d.get("bipartite") == 1}

    # Basic stats
    print(f"  Total nodes: {G.number_of_nodes()} (CVs: {len(cv_nodes)}, Jobs: {len(job_nodes)})")
    print(f"  Total edges: {G.number_of_edges()}")
    density = nx.density(G)
    print(f"  Graph density: {density:.4f}")

    # Degree distribution per type
    cv_degrees = [G.degree(n) for n in cv_nodes]
    job_degrees = [G.degree(n) for n in job_nodes]

    print(f"\n  CV Degree Distribution:")
    print(f"    Min: {np.min(cv_degrees)}, Max: {np.max(cv_degrees)}, "
          f"Mean: {np.mean(cv_degrees):.2f}, Median: {np.median(cv_degrees):.1f}")

    print(f"  Job Degree Distribution:")
    print(f"    Min: {np.min(job_degrees)}, Max: {np.max(job_degrees)}, "
          f"Mean: {np.mean(job_degrees):.2f}, Median: {np.median(job_degrees):.1f}")

    # Top 10 CVs by degree
    cv_degree_list = sorted([(n, G.degree(n)) for n in cv_nodes], key=lambda x: -x[1])
    print(f"\n  Top 10 most connected CVs:")
    for node, deg in cv_degree_list[:10]:
        domain = G.nodes[node].get("domain", "?")
        print(f"    {node} (domain={domain}): degree={deg}")

    # Top 10 Jobs by degree
    job_degree_list = sorted([(n, G.degree(n)) for n in job_nodes], key=lambda x: -x[1])
    print(f"\n  Top 10 most connected Jobs:")
    for node, deg in job_degree_list[:10]:
        title = G.nodes[node].get("title", "?")
        print(f"    {node} ({title}): degree={deg}")

    # Connected components
    n_components = nx.number_connected_components(G)
    print(f"\n  Connected components: {n_components}")

    # --- Figure 1: Bipartite layout ---
    _plot_bipartite(G, cv_nodes, job_nodes, fig_dir)

    # --- Figure 2: Degree distribution histogram ---
    _plot_degree_distribution(cv_degrees, job_degrees, fig_dir)

    return G, cv_nodes, job_nodes


def _plot_bipartite(G, cv_nodes, job_nodes, fig_dir):
    """Draw bipartite layout: CVs left, Jobs right, colored by domain."""
    domain_colors = {
        "Data Science": "#1f77b4",
        "Finance": "#ff7f0e",
        "Marketing": "#2ca02c",
        "Software Engineering": "#d62728",
        "HR": "#9467bd",
    }

    # Position: CVs on left (x=0), Jobs on right (x=1)
    pos = {}
    cv_sorted = sorted(cv_nodes)
    job_sorted = sorted(job_nodes)
    for i, n in enumerate(cv_sorted):
        pos[n] = (0, i / max(len(cv_sorted) - 1, 1))
    for i, n in enumerate(job_sorted):
        pos[n] = (1, i / max(len(job_sorted) - 1, 1))

    fig, ax = plt.subplots(figsize=(16, 20))

    # Draw edges colored by CV domain for readability
    edge_colors = []
    for u, v in G.edges():
        cv_node = u if u in cv_nodes else v
        domain = G.nodes[cv_node].get("domain", "")
        edge_colors.append(domain_colors.get(domain, "#888888"))
    nx.draw_networkx_edges(G, pos, alpha=0.15, ax=ax, edge_color=edge_colors, width=0.8)

    # Draw CV nodes — size scaled by degree
    cv_colors = [domain_colors.get(G.nodes[n].get("domain", ""), "#888") for n in cv_sorted]
    cv_sizes = [max(G.degree(n) * 40, 25) for n in cv_sorted]
    nx.draw_networkx_nodes(G, pos, nodelist=cv_sorted, node_color=cv_colors,
                           node_size=cv_sizes, ax=ax, alpha=0.85,
                           edgecolors="white", linewidths=0.5)

    # Draw Job nodes — square markers, larger
    job_colors = [domain_colors.get(G.nodes[n].get("domain", ""), "#888") for n in job_sorted]
    job_sizes = [max(G.degree(n) * 40, 30) for n in job_sorted]
    nx.draw_networkx_nodes(G, pos, nodelist=job_sorted, node_color=job_colors,
                           node_size=job_sizes, node_shape="s", ax=ax, alpha=0.85,
                           edgecolors="white", linewidths=0.5)

    # Label high-degree nodes
    high_degree_labels = {}
    for n in cv_sorted:
        if G.degree(n) >= 4:
            high_degree_labels[n] = n
    for n in job_sorted:
        if G.degree(n) >= 8:
            high_degree_labels[n] = n
    if high_degree_labels:
        nx.draw_networkx_labels(G, pos, labels=high_degree_labels, font_size=6,
                                font_color="black", ax=ax)

    # Legend
    patches = [mpatches.Patch(color=c, label=d) for d, c in domain_colors.items()]
    ax.legend(handles=patches, loc="upper center", ncol=3, fontsize=9,
              framealpha=0.9, edgecolor="gray")
    ax.set_title("CV-Job Bipartite Graph\n(CVs left \u25cf, Jobs right \u25a0 \u2014 colored by domain)",
                 fontsize=14, fontweight="bold")
    ax.text(0, -0.02, "CVs (200)", ha="center", fontsize=11, transform=ax.transAxes,
            fontweight="bold")
    ax.text(1, -0.02, "Jobs (80)", ha="center", fontsize=11, transform=ax.transAxes,
            fontweight="bold")
    ax.axis("off")

    path = os.path.join(fig_dir, "graph_bipartite.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def _plot_degree_distribution(cv_degrees, job_degrees, fig_dir):
    """Histogram of degree distributions for CVs and Jobs side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(cv_degrees, bins=range(0, max(cv_degrees) + 2), color="#1f77b4",
                 edgecolor="black", alpha=0.75, rwidth=0.85)
    axes[0].set_title("CV Node Degree Distribution", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Degree", fontsize=11)
    axes[0].set_ylabel("Count", fontsize=11)
    axes[0].axvline(np.mean(cv_degrees), color="red", linestyle="--", linewidth=1.5,
                    label=f"Mean={np.mean(cv_degrees):.2f}")
    axes[0].legend(fontsize=9)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].hist(job_degrees, bins=range(0, max(job_degrees) + 2), color="#ff7f0e",
                 edgecolor="black", alpha=0.75, rwidth=0.85)
    axes[1].set_title("Job Node Degree Distribution", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Degree", fontsize=11)
    axes[1].set_ylabel("Count", fontsize=11)
    axes[1].axvline(np.mean(job_degrees), color="red", linestyle="--", linewidth=1.5,
                    label=f"Mean={np.mean(job_degrees):.2f}")
    axes[1].legend(fontsize=9)
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle("Degree Distribution \u2014 CV vs Job Nodes", fontsize=14, fontweight="bold")
    fig.tight_layout()

    path = os.path.join(fig_dir, "degree_distribution.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


if __name__ == "__main__":
    analyze_graph()
