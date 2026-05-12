"""
main.py
-------
Runs the full Bike Sharing pipeline.

Usage (from the project root):
    python src/main.py
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_exploration import load_data, explore
from preprocessing import run_preprocessing
from visualization import make_all_plots
from model import build_model, train_model
from evaluation import evaluate, save_metrics, save_predictions, print_summary


def main():
    print("\n" + "#" * 70)
    print("# STEP 1 — LOAD DATASET")
    print("#" * 70)
    df_raw = load_data()
    print(f"Loaded {len(df_raw):,} rows and {df_raw.shape[1]} columns.")

    print("\n" + "#" * 70)
    print("# STEP 2 — EXPLORE")
    print("#" * 70)
    explore(df_raw)

    print("\n" + "#" * 70)
    print("# STEP 3 — VISUALIZE (raw data)")
    print("#" * 70)
    make_all_plots(df_raw)

    print("\n" + "#" * 70)
    print("# STEP 4 — PREPROCESS")
    print("#" * 70)
    bundle = run_preprocessing(df_raw)

    print("\n" + "#" * 70)
    print("# STEP 5 — TRAIN MODEL")
    print("#" * 70)
    model = build_model()
    model = train_model(model, bundle["X_train"], bundle["y_train"])
    print(f"Trained {type(model).__name__} on "
          f"{bundle['X_train'].shape[0]:,} samples.")

    print("\n" + "#" * 70)
    print("# STEP 6 — EVALUATE")
    print("#" * 70)
    metrics = evaluate(
        model, bundle["X_test"], bundle["y_test"],
        feature_names=bundle["feature_names"],
    )
    print_summary(metrics)

    print("\n" + "#" * 70)
    print("# STEP 7 — SAVE OUTPUTS")
    print("#" * 70)
    save_metrics(metrics)
    save_predictions(metrics)

    print("\nPipeline completed successfully.")


if __name__ == "__main__":
    main()
