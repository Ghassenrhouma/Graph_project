"""
CV-Job Graph Project — Main Pipeline
Orchestrates all steps in order.
"""

import sys
import os
import traceback

# Ensure the project root is in the path
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Set working directory to project root for relative paths
os.chdir(project_root)


def run_step(step_num, description, func):
    """Run a pipeline step with error handling."""
    print(f"\n{'=' * 60}")
    print(f"[STEP {step_num}] {description}")
    print(f"{'=' * 60}")
    try:
        result = func()
        print(f"\n[STEP {step_num}] Completed successfully.")
        return result
    except Exception as e:
        print(f"\n[STEP {step_num}] FAILED: {e}")
        traceback.print_exc()
        return None


if __name__ == "__main__":
    print("=" * 60)
    print("CV-Job Graph Project — Full Pipeline")
    print("=" * 60)

    # Step 1: Generate synthetic dataset
    from src.data_generation import generate_all
    run_step(1, "Generating synthetic dataset...", generate_all)

    # Step 2: Build and analyze graph
    from src.graph_analysis import analyze_graph
    run_step(2, "Building and analyzing graph...", analyze_graph)

    # Step 3: Community detection
    from src.community_detection import detect_communities
    run_step(3, "Detecting communities...", detect_communities)

    # Step 4: LLM-based link prediction
    from src.llm_link_prediction import predict_links_llm
    run_step(4, "LLM-based link prediction...", predict_links_llm)

    # Step 5: Classical link prediction
    from src.classical_link_prediction import classical_link_prediction
    run_step(5, "Classical link prediction...", classical_link_prediction)

    # Step 6: Feature engineering
    from src.feature_engineering import build_features
    run_step(6, "Building feature vectors...", build_features)

    # Step 7: Node classification
    from src.node_classification import run_classification
    run_step(7, "Running node classification...", run_classification)

    # Step 8: Generate analysis report
    from src.analysis import generate_report
    run_step(8, "Generating analysis report...", generate_report)

    print("\n" + "=" * 60)
    print("Pipeline complete. Check outputs/ folder for results.")
    print("=" * 60)
