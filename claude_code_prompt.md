# Claude Code Prompt — CV-Job Graph Project

> **How to use this file:** Copy everything inside the block below and paste it as your first message to Claude Code in a new session.

---

```
You are going to build a complete, fully executable end-to-end Python project for a Master's-level academic assignment.
The project is titled: **"CV-Job Bipartite Graph — Link Prediction with LLM and Node Classification"**

Before writing any code, read all instructions carefully. Then implement everything step by step, running and verifying each step before moving to the next.

---

## CONTEXT

The goal is to model the relationship between candidate profiles (CVs) and job offers as a bipartite graph, then apply:
- Structural graph analysis
- Community detection
- LLM-based and classical link prediction
- Node classification using engineered features

No real dataset is available. **You must generate a realistic synthetic dataset** as part of the project. The data must be realistic enough to produce meaningful graph structure (not fully random).

---

## STEP 0 — Project Setup

Create the following folder structure at the root of the project:

```
cv_job_graph/
├── data/
│   ├── cv_nodes.csv
│   ├── job_nodes.csv
│   └── edges.csv
├── outputs/
│   ├── figures/
│   └── reports/
├── src/
│   ├── data_generation.py
│   ├── graph_analysis.py
│   ├── community_detection.py
│   ├── llm_link_prediction.py
│   ├── classical_link_prediction.py
│   ├── feature_engineering.py
│   ├── node_classification.py
│   └── analysis.py
├── main.py
└── requirements.txt
```

All code must use **relative paths** from the project root. Use `random seed = 42` everywhere. All figures must be **saved to outputs/figures/**, never just displayed.

---

## STEP 1 — Synthetic Dataset Generation

**File:** `src/data_generation.py`

Generate and save three CSV files:

### cv_nodes.csv (200 rows)
Columns:
- `cv_id`: unique identifier (CV_001 to CV_200)
- `name`: realistic first + last name
- `domain`: one of [Data Science, Finance, Marketing, Software Engineering, HR]
- `experience_years`: integer between 0 and 15
- `education_level`: one of [Bachelor, Master, PhD] — weighted (60% Bachelor, 30% Master, 10% PhD)
- `skills`: comma-separated list of 3–7 skills relevant to the domain
- `seniority`: derived from experience_years (0–2 → Junior, 3–6 → Mid, 7+ → Senior)

### job_nodes.csv (80 rows)
Columns:
- `job_id`: unique identifier (JOB_001 to JOB_080)
- `title`: realistic job title matching the domain
- `company`: realistic company name
- `domain`: one of the same 5 domains as CVs
- `level`: one of [Junior, Mid, Senior]
- `required_skills`: comma-separated list of 3–6 required skills

### edges.csv (350 rows)
- `cv_id`, `job_id`: represent known CV↔Job matches
- Rules: a CV is more likely to match a job in the same domain; each CV has 1–5 connections; no duplicate edges
- This is a **bipartite graph** — no CV-CV or Job-Job edges

After generating, print a summary: number of nodes, edges, domain distribution, average degree per node type.

---

## STEP 2 — Graph Construction and Structural Analysis

**File:** `src/graph_analysis.py`

Using NetworkX:
1. Load cv_nodes.csv, job_nodes.csv, edges.csv
2. Build a bipartite graph with proper node attributes (domain, level, skills, etc.)
3. Compute and print to console:
   - Total nodes, edges, density
   - Degree distribution stats (min, max, mean, median) for CV nodes and Job nodes separately
   - Top 10 most connected CVs by degree
   - Top 10 most connected Jobs by degree
   - Number of connected components
4. Save two figures:
   - `outputs/figures/graph_bipartite.png`: bipartite layout (CVs left, Jobs right), nodes colored by domain, node size proportional to degree
   - `outputs/figures/degree_distribution.png`: histogram of degree distribution for both node types side by side

---

## STEP 3 — Community Detection

**File:** `src/community_detection.py`

1. Project the bipartite graph onto CV nodes only (using NetworkX bipartite projection)
2. Apply the Louvain algorithm (`python-louvain` / `community` package) to detect communities on the CV projection
3. Also project onto Job nodes and detect communities on Jobs
4. For each community, print:
   - Community ID, number of members, dominant domain, most frequent skills
5. Add `community_id` as a new column to cv_nodes.csv and job_nodes.csv (update the files in-place)
6. Save figures:
   - `outputs/figures/cv_communities.png`: CV projection graph with nodes colored by community
   - `outputs/figures/job_communities.png`: Job projection graph with nodes colored by community
7. Also build a **skill co-occurrence graph** for CVs:
   - Nodes = skills, edges = two skills appear on the same CV
   - Detect communities in this skill graph
   - Save `outputs/figures/skill_communities.png`

---

## STEP 4 — LLM-Based Link Prediction

**File:** `src/llm_link_prediction.py`

1. Generate a text description for each CV:
   - Example: "Mid-level Data Science professional with 4 years of experience. Skills: Python, SQL, Machine Learning. Education: Master's degree."
2. Generate a text description for each Job:
   - Example: "Data Analyst position at TechCorp. Requires: Python, SQL, Tableau. Level: Mid."
3. Compute embeddings using `sentence-transformers` with model `all-MiniLM-L6-v2`
   - If sentence-transformers is not available, fall back to **TF-IDF vectors** (explicitly print which method is used)
4. For all CV-Job pairs NOT already in edges.csv:
   - Compute cosine similarity between their embeddings
   - Predict a link if cosine similarity ≥ 0.55
5. Save:
   - `data/cv_embeddings.npy` and `data/job_embeddings.npy`
   - `data/predicted_links_llm.csv` with columns: cv_id, job_id, similarity_score
6. Print: total candidate pairs evaluated, number of predicted links, top 10 highest-similarity predicted pairs

---

## STEP 5 — Classical Link Prediction (Comparison)

**File:** `src/classical_link_prediction.py`

1. Hold out 20% of known edges as a test set (random seed=42), train on the remaining 80%
2. On the CV-Job bipartite graph, apply these NetworkX link prediction algorithms:
   - Common Neighbors (via bipartite projection)
   - Jaccard Coefficient
   - Adamic-Adar Index
3. For each method: predict top-100 most likely missing links
4. Evaluate on the held-out 20%: compute Precision@K, Recall@K for K in [10, 50, 100]
5. Save `data/predicted_links_classical.csv` with columns: cv_id, job_id, method, score
6. Compute and print an overlap table: how many predictions are shared between LLM predictions and each classical method
7. Save figure: `outputs/figures/link_prediction_comparison.png` — bar chart comparing Precision@50 for all methods including LLM

---

## STEP 6 — Feature Engineering

**File:** `src/feature_engineering.py`

Build a feature vector for each node combining:

**For CV nodes:**
- `degree`: from the bipartite graph
- `betweenness_centrality`: computed on the full graph
- `community_id`: encoded as integer (from Step 3)
- `experience_years`: raw integer
- `education_level_enc`: label encoded (Bachelor=0, Master=1, PhD=2)
- `domain_enc`: label encoded
- `seniority_enc`: label encoded (Junior=0, Mid=1, Senior=2)
- `embedding_pca_1` to `embedding_pca_10`: top 10 PCA components from LLM embeddings (Step 4)

**For Job nodes:**
- `degree`, `betweenness_centrality`, `community_id`
- `level_enc`: label encoded
- `domain_enc`: label encoded
- `embedding_pca_1` to `embedding_pca_10`

Save:
- `data/cv_features.csv`
- `data/job_features.csv`

Print: shape of each feature matrix, any missing values detected and how they are handled.

---

## STEP 7 — Node Classification

**File:** `src/node_classification.py`

### Task A — CV Seniority Classification (Junior / Mid / Senior)
Target column: `seniority_enc`
Features: all columns from cv_features.csv except identifiers and the target

### Task B — Job Domain Classification (5 domains)
Target column: `domain_enc`
Features: all columns from job_features.csv except identifiers and the target

**For each task, train and evaluate:**
1. Logistic Regression
2. Random Forest (100 trees)
3. Gradient Boosting (XGBoost or sklearn GradientBoosting)

**Evaluation per model:**
- Stratified 80/20 train/test split (seed=42)
- Accuracy, F1-score (macro), classification report
- Confusion matrix saved as:
  - `outputs/figures/cv_seniority_confusion_matrix.png`
  - `outputs/figures/job_domain_confusion_matrix.png`

**Ablation study:**
- Re-run Random Forest for Task A:
  1. Without community_id feature
  2. Without PCA embedding features
  3. With all features (baseline)
- Print a comparison table showing the accuracy difference

Save a summary table to `outputs/reports/classification_results.txt`

---

## STEP 8 — Final Analysis Report

**File:** `src/analysis.py`

Generate `outputs/reports/analysis_report.md` (in Markdown format) containing:

1. **Executive Summary**: what was built and the key numbers (nodes, edges, communities, predictions)
2. **Graph Structure Insights**: density, degree distribution, most central nodes
3. **Community Analysis**: what each community represents semantically, dominant skills per community
4. **Link Prediction Comparison**: table comparing LLM vs classical methods, which performs best and why
5. **Classification Results**: summary table of all models and tasks, best model per task
6. **Ablation Study Results**: impact of removing community features vs. embedding features
7. **Atypical CVs**: list of CVs appearing in multiple communities or with unusually high degree (versatile candidates)
8. **Limitations and Perspectives**: what could be improved with real data or more compute
9. **Conclusion**

The report must be auto-generated from actual computed results (not hardcoded text). Use f-strings and real metrics from previous steps.

---

## STEP 9 — Main Pipeline

**File:** `main.py`

Orchestrate all steps in order:

```python
if __name__ == "__main__":
    print("=" * 60)
    print("CV-Job Graph Project — Full Pipeline")
    print("=" * 60)
    
    # Step 1
    print("\n[STEP 1] Generating synthetic dataset...")
    from src.data_generation import generate_all
    generate_all()
    
    # Step 2
    print("\n[STEP 2] Building and analyzing graph...")
    from src.graph_analysis import analyze_graph
    analyze_graph()
    
    # ... and so on for all steps
    
    print("\n✅ Pipeline complete. Check outputs/ folder for results.")
```

Each step must print its start/end and any key metrics. Catch and handle errors gracefully (if a step fails, print the error and continue with the next step if possible).

---

## requirements.txt

Generate a complete requirements.txt with pinned or minimum versions for:
networkx, pandas, numpy, matplotlib, seaborn, scikit-learn, python-louvain, sentence-transformers, torch, umap-learn, xgboost, faker

---

## Final Instructions

1. Implement all files completely — no placeholder functions, no `pass` statements, no `TODO` comments
2. Run `python main.py` at the end and fix all errors until it runs successfully from start to finish
3. Every figure must be saved with `bbox_inches='tight'` and `dpi=150`
4. All print outputs must be clear and informative (not just raw numbers)
5. The final output must include a working `outputs/reports/analysis_report.md` with real computed values
6. Code must be clean, commented, and ready for academic submission
```
