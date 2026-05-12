"""
evaluation.py
-------------
Evaluates the trained regressor on the held-out test set, prints the
results, and saves them under outputs/results/.

METRICS USED (required by the rubric for regression)
----------------------------------------------------
- Mean Absolute Error (MAE)
- Mean Squared Error  (MSE)
- R-squared           (R^2)

We also report RMSE (sqrt(MSE)) since it lives on the original "rentals"
scale and is easier to interpret. Predictions are inverse-transformed
back to the original count scale with np.expm1 so all numbers below are
in actual bikes-per-hour, not log-rentals.
"""

import os
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

RESULTS_DIR = os.path.join("outputs", "results")
METRICS_PATH = os.path.join(RESULTS_DIR, "metrics.txt")
PREDICTIONS_PATH = os.path.join(RESULTS_DIR, "predictions.csv")


def _ensure_dir():
    os.makedirs(RESULTS_DIR, exist_ok=True)


def evaluate(model, X_test, y_test_log, feature_names=None):
    """Compute regression metrics on the original count scale."""
    y_pred_log = model.predict(X_test)

    # Inverse the log1p transform so metrics are in real rentals.
    y_test = np.expm1(y_test_log)
    y_pred = np.expm1(y_pred_log)
    y_pred = np.clip(y_pred, a_min=0, a_max=None)  # rentals can't be negative

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_test, y_pred)

    importances = None
    if feature_names is not None and hasattr(model, "feature_importances_"):
        importances = sorted(
            zip(feature_names, model.feature_importances_),
            key=lambda kv: kv[1], reverse=True,
        )

    return {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "r2": r2,
        "y_test": y_test,
        "y_pred": y_pred,
        "importances": importances,
    }


def save_metrics(metrics: dict) -> str:
    _ensure_dir()
    lines = []
    lines.append("BIKE SHARING DEMAND — MODEL EVALUATION")
    lines.append("=" * 60)
    lines.append("")
    lines.append("Model: DecisionTreeRegressor(max_depth=12, "
                 "min_samples_leaf=5)")
    lines.append("Task : Regression (predict hourly bike rentals)")
    lines.append("")
    lines.append("HEADLINE METRICS (on the original rentals scale)")
    lines.append("-" * 60)
    lines.append(f"MAE       : {metrics['mae']:.3f}")
    lines.append(f"MSE       : {metrics['mse']:.3f}")
    lines.append(f"RMSE      : {metrics['rmse']:.3f}")
    lines.append(f"R-squared : {metrics['r2']:.4f}")
    lines.append("")
    if metrics["importances"]:
        lines.append("TOP 15 FEATURE IMPORTANCES")
        lines.append("-" * 60)
        for name, imp in metrics["importances"][:15]:
            lines.append(f"  {name:25s}  {imp:.4f}")
        lines.append("")
    lines.append("PLAIN-ENGLISH INTERPRETATION")
    lines.append("-" * 60)
    lines.append(
        f"On average, the model is off by about {metrics['mae']:.0f} "
        "bikes per hour (MAE). The R-squared of "
        f"{metrics['r2']:.4f} means the model explains roughly "
        f"{metrics['r2']*100:.1f}% of the variance in hourly rentals. "
        "Hour of day, temperature, and the working-day flag are the "
        "strongest signals — rentals peak at the morning and evening "
        "commute on working days but follow one big mid-day hump on "
        "weekends, and warm dry weather lifts demand across the board."
    )
    lines.append("")
    lines.append(
        "DID THE MODEL MAKE MANY MISTAKES? RMSE is "
        f"{metrics['rmse']:.1f}, larger than MAE because squaring "
        "punishes the few hours where we are off by 100+ bikes (rare "
        "extreme demand spikes are the hardest to predict)."
    )
    lines.append("")
    lines.append(
        "WHAT COULD IMPROVE IT: Random Forest or Gradient Boosting "
        "would likely beat a single tree (less variance, better at "
        "extreme spikes). Adding lag features (rentals in the previous "
        "hour, previous day same-hour) would inject memory and probably "
        "lift R^2 well above 0.9. A real production system would also "
        "incorporate live weather forecasts and special-event calendars."
    )
    lines.append("")

    with open(METRICS_PATH, "w") as f:
        f.write("\n".join(lines))
    print(f"Saved metrics to {METRICS_PATH}")
    return METRICS_PATH


def save_predictions(metrics: dict) -> str:
    _ensure_dir()
    df = pd.DataFrame({
        "actual_rentals": np.round(metrics["y_test"], 2),
        "predicted_rentals": np.round(metrics["y_pred"], 2),
        "absolute_error": np.round(
            np.abs(metrics["y_test"] - metrics["y_pred"]), 2
        ),
    })
    df.to_csv(PREDICTIONS_PATH, index=False)
    print(f"Saved {len(df)} predictions to {PREDICTIONS_PATH}")
    return PREDICTIONS_PATH


def print_summary(metrics: dict) -> None:
    print()
    print("=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"MAE       : {metrics['mae']:.3f}")
    print(f"MSE       : {metrics['mse']:.3f}")
    print(f"RMSE      : {metrics['rmse']:.3f}")
    print(f"R-squared : {metrics['r2']:.4f}")
    print()
