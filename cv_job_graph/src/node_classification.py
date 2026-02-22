"""
Step 7 — Node Classification
Task A: CV Seniority classification (Junior/Mid/Senior)
Task B: Job Domain classification (5 domains)
Includes ablation study on feature subsets.
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

SEED = 42


def run_classification():
    """Main entry point: run both classification tasks and ablation study."""
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    fig_dir = os.path.join(os.path.dirname(__file__), "..", "outputs", "figures")
    report_dir = os.path.join(os.path.dirname(__file__), "..", "outputs", "reports")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(report_dir, exist_ok=True)

    cv_features = pd.read_csv(os.path.join(data_dir, "cv_features.csv"))
    job_features = pd.read_csv(os.path.join(data_dir, "job_features.csv"))

    results_text = []
    results_text.append("=" * 60)
    results_text.append("Node Classification Results")
    results_text.append("=" * 60)

    # --- Task A: CV Seniority Classification ---
    print("\n  === Task A: CV Seniority Classification ===")
    results_text.append("\n--- Task A: CV Seniority Classification ---")

    target_col_a = "seniority_enc"
    # Exclude experience_years: it directly determines seniority (0-2=Jr, 3-6=Mid, 7+=Sr)
    exclude_cols_a = ["cv_id", target_col_a, "experience_years"]
    feature_cols_a = [c for c in cv_features.columns if c not in exclude_cols_a]

    X_a = cv_features[feature_cols_a].values
    y_a = cv_features[target_col_a].values
    class_names_a = ["Junior", "Mid", "Senior"]

    X_train_a, X_test_a, y_train_a, y_test_a = train_test_split(
        X_a, y_a, test_size=0.2, random_state=SEED, stratify=y_a
    )

    models_a = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED, class_weight="balanced"),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, random_state=SEED),
    }

    best_model_a = None
    best_f1_a = 0
    best_name_a = ""
    all_preds_a = {}

    for name, model in models_a.items():
        model.fit(X_train_a, y_train_a)
        y_pred = model.predict(X_test_a)
        acc = accuracy_score(y_test_a, y_pred)
        f1 = f1_score(y_test_a, y_pred, average="macro")

        # Cross-validation for more reliable estimate
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        cv_scores = cross_val_score(model, X_a, y_a, cv=cv, scoring="f1_macro")

        print(f"\n  {name}:")
        print(f"    Accuracy: {acc:.4f}")
        print(f"    F1 (macro): {f1:.4f}")
        print(f"    CV F1 (macro): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        report = classification_report(y_test_a, y_pred, target_names=class_names_a)
        print(f"    Classification Report:\n{report}")

        results_text.append(f"\n{name}:")
        results_text.append(f"  Accuracy: {acc:.4f}")
        results_text.append(f"  F1 (macro): {f1:.4f}")
        results_text.append(f"  CV F1 (macro): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        results_text.append(f"  Classification Report:\n{report}")

        all_preds_a[name] = y_pred

        if f1 > best_f1_a:
            best_f1_a = f1
            best_model_a = model
            best_name_a = name

    # Confusion matrices for ALL models (Task A)
    _save_all_confusion_matrices(y_test_a, all_preds_a, class_names_a,
                                 "CV Seniority Classification",
                                 os.path.join(fig_dir, "cv_seniority_confusion_matrix.png"))

    # Feature importance for Random Forest (Task A)
    rf_model_a = models_a["Random Forest"]
    _save_feature_importance(rf_model_a, feature_cols_a,
                             "Feature Importance — CV Seniority (Random Forest)",
                             os.path.join(fig_dir, "cv_seniority_feature_importance.png"))

    # --- Task B: Job Domain Classification ---
    print("\n  === Task B: Job Domain Classification ===")
    results_text.append("\n--- Task B: Job Domain Classification ---")

    target_col_b = "domain_enc"
    exclude_cols_b = ["job_id", target_col_b]
    feature_cols_b = [c for c in job_features.columns if c not in exclude_cols_b]

    X_b = job_features[feature_cols_b].values
    y_b = job_features[target_col_b].values

    # Recover domain names from encoding
    domain_names = sorted(pd.read_csv(os.path.join(data_dir, "job_nodes.csv"))["domain"].unique())

    X_train_b, X_test_b, y_train_b, y_test_b = train_test_split(
        X_b, y_b, test_size=0.2, random_state=SEED, stratify=y_b
    )

    models_b = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED, class_weight="balanced"),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, random_state=SEED),
    }

    best_model_b = None
    best_f1_b = 0
    best_name_b = ""
    all_preds_b = {}

    for name, model in models_b.items():
        model.fit(X_train_b, y_train_b)
        y_pred = model.predict(X_test_b)
        acc = accuracy_score(y_test_b, y_pred)
        f1 = f1_score(y_test_b, y_pred, average="macro")

        # Cross-validation for more reliable estimate
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        cv_scores = cross_val_score(model, X_b, y_b, cv=cv, scoring="f1_macro")

        print(f"\n  {name}:")
        print(f"    Accuracy: {acc:.4f}")
        print(f"    F1 (macro): {f1:.4f}")
        print(f"    CV F1 (macro): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        report = classification_report(y_test_b, y_pred, target_names=domain_names)
        print(f"    Classification Report:\n{report}")

        results_text.append(f"\n{name}:")
        results_text.append(f"  Accuracy: {acc:.4f}")
        results_text.append(f"  F1 (macro): {f1:.4f}")
        results_text.append(f"  CV F1 (macro): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        results_text.append(f"  Classification Report:\n{report}")

        all_preds_b[name] = y_pred

        if f1 > best_f1_b:
            best_f1_b = f1
            best_model_b = model
            best_name_b = name

    # Confusion matrices for ALL models (Task B)
    _save_all_confusion_matrices(y_test_b, all_preds_b, domain_names,
                                 "Job Domain Classification",
                                 os.path.join(fig_dir, "job_domain_confusion_matrix.png"))

    # Feature importance for Random Forest (Task B)
    rf_model_b = models_b["Random Forest"]
    _save_feature_importance(rf_model_b, feature_cols_b,
                             "Feature Importance — Job Domain (Random Forest)",
                             os.path.join(fig_dir, "job_domain_feature_importance.png"))

    # --- Ablation Study ---
    print("\n  === Ablation Study (Task A — Random Forest) ===")
    results_text.append("\n--- Ablation Study (Task A — Random Forest) ---")

    pca_cols = [c for c in feature_cols_a if c.startswith("embedding_pca_")]
    community_col = "community_id"

    # Baseline: all features
    rf_baseline = RandomForestClassifier(n_estimators=200, random_state=SEED, class_weight="balanced")
    rf_baseline.fit(X_train_a, y_train_a)
    baseline_acc = accuracy_score(y_test_a, rf_baseline.predict(X_test_a))
    baseline_f1 = f1_score(y_test_a, rf_baseline.predict(X_test_a), average="macro")

    # Without community_id
    cols_no_community = [c for c in feature_cols_a if c != community_col]
    idx_no_community = [feature_cols_a.index(c) for c in cols_no_community]
    rf_no_comm = RandomForestClassifier(n_estimators=200, random_state=SEED, class_weight="balanced")
    rf_no_comm.fit(X_train_a[:, idx_no_community], y_train_a)
    no_comm_acc = accuracy_score(y_test_a, rf_no_comm.predict(X_test_a[:, idx_no_community]))
    no_comm_f1 = f1_score(y_test_a, rf_no_comm.predict(X_test_a[:, idx_no_community]), average="macro")

    # Without PCA embedding features
    cols_no_pca = [c for c in feature_cols_a if c not in pca_cols]
    idx_no_pca = [feature_cols_a.index(c) for c in cols_no_pca]
    rf_no_pca = RandomForestClassifier(n_estimators=200, random_state=SEED, class_weight="balanced")
    rf_no_pca.fit(X_train_a[:, idx_no_pca], y_train_a)
    no_pca_acc = accuracy_score(y_test_a, rf_no_pca.predict(X_test_a[:, idx_no_pca]))
    no_pca_f1 = f1_score(y_test_a, rf_no_pca.predict(X_test_a[:, idx_no_pca]), average="macro")

    ablation_table = (
        f"  {'Configuration':<35} {'Accuracy':>10} {'F1 Macro':>10} {'Acc Delta':>10}\n"
        f"  {'-'*65}\n"
        f"  {'All features (baseline)':<35} {baseline_acc:>10.4f} {baseline_f1:>10.4f} {'—':>10}\n"
        f"  {'Without community_id':<35} {no_comm_acc:>10.4f} {no_comm_f1:>10.4f} {no_comm_acc - baseline_acc:>+10.4f}\n"
        f"  {'Without PCA embeddings':<35} {no_pca_acc:>10.4f} {no_pca_f1:>10.4f} {no_pca_acc - baseline_acc:>+10.4f}\n"
    )
    print(ablation_table)
    results_text.append(ablation_table)

    # Save report
    report_path = os.path.join(report_dir, "classification_results.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(results_text))
    print(f"  Saved: {report_path}")

    return {
        "task_a_best": (best_name_a, best_f1_a),
        "task_b_best": (best_name_b, best_f1_b),
        "ablation": {
            "baseline": baseline_acc,
            "no_community": no_comm_acc,
            "no_pca": no_pca_acc,
        },
    }


def _save_all_confusion_matrices(y_true, all_preds, class_names, suptitle, save_path):
    """Save confusion matrices for all models side by side."""
    n_models = len(all_preds)
    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 5))
    if n_models == 1:
        axes = [axes]

    for ax, (name, y_pred) in zip(axes, all_preds.items()):
        cm = confusion_matrix(y_true, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
        disp.plot(ax=ax, cmap="Blues", colorbar=False)
        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, average="macro")
        ax.set_title(f"{name}\nAcc={acc:.2f}, F1={f1:.2f}", fontsize=11)

    fig.suptitle(suptitle, fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path}")


def _save_feature_importance(model, feature_names, title, save_path):
    """Save a horizontal bar chart of feature importances."""
    importances = model.feature_importances_
    indices = np.argsort(importances)

    fig, ax = plt.subplots(figsize=(10, max(6, len(feature_names) * 0.3)))
    ax.barh(range(len(indices)), importances[indices], color="#2196F3", edgecolor="black", alpha=0.85)
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] for i in indices], fontsize=9)
    ax.set_xlabel("Importance", fontsize=11)
    ax.set_title(title, fontsize=13)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path}")


if __name__ == "__main__":
    run_classification()
