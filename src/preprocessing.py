"""
preprocessing.py
----------------
Cleans the Bike Sharing dataset and prepares X (features) and y (target).

PREPROCESSING STEPS PERFORMED HERE
----------------------------------
1.  Drop columns that would leak the target or are not useful for
    prediction: "instant" (just an index), "dteday" (we already have
    yr/mnth/weekday encoded), "casual" and "registered" (their sum
    equals the target cnt).                                  (cleaning)
2.  Drop duplicate rows (defensive).                         (cleaning)
3.  Filter out rows with weathersit == 4 (only 3 such rows
    in the whole dataset; they are extreme outliers).        (filter)
4.  Sort by year + month + hour so the order makes sense
    if anyone inspects the cleaned file.                     (sort)
5.  Rename the target column "cnt" to "rentals" for clarity. (rename)
6.  Engineer a new feature "is_rush_hour" (1 if hour is
    7-9 or 17-19, else 0) — encodes commuter pattern.        (new column)
7.  NumPy: log1p-transform the target to compress the heavy
    right tail (some hours have 900+ rentals).               (np task)
8.  NumPy: clip windspeed at the 99th percentile.            (np task)
9.  NumPy: cyclically encode the "hour" feature as
    sin(2*pi*hr/24), cos(2*pi*hr/24) so that hour 23 is
    close to hour 0 in feature space.                        (np task)
10. NumPy: cyclically encode the "month" feature in the
    same way.                                                (np task)
11. One-hot encode "season" and "weathersit" so the model
    treats them as categories, not ordinal numbers.          (categorical -> numeric)
12. Standard-scale numeric features (fit on train only).     (scaling)
13. Split into X (features) and y (target).                  (split)
14. Train/test split (random, no stratification — regression). (train/test split)

NOTE ON TARGET TRANSFORM
------------------------
We model log1p(rentals) instead of rentals directly because the
distribution is heavily right-skewed and a regressor trained on raw
counts spends most of its capacity on rare high-demand hours. We invert
the transform with np.expm1 at evaluation time so that all reported
metrics (MAE, MSE, R^2) are on the original scale.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

TARGET_COL = "rentals"
RANDOM_STATE = 42
TEST_SIZE = 0.2

DROP_COLS = ["instant", "dteday", "casual", "registered"]


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Drop unused/leaky columns, drop duplicates, filter, sort, rename."""

    # 1. Drop columns
    df = df.drop(columns=DROP_COLS)
    print(f"Dropped columns: {DROP_COLS}")

    # 2. Drop duplicates
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Dropped {before - len(df)} duplicate rows.")

    # 3. Filter out the 3 ultra-rare weathersit=4 rows
    n_w4 = int((df["weathersit"] == 4).sum())
    df = df[df["weathersit"] != 4].reset_index(drop=True)
    print(f"Dropped {n_w4} rows with weathersit=4 (heavy storm).")

    # 4. Sort
    df = df.sort_values(["yr", "mnth", "hr"]).reset_index(drop=True)

    # 5. Rename
    df = df.rename(columns={"cnt": TARGET_COL})

    # 6. New column — rush hour flag
    df["is_rush_hour"] = (
        df["hr"].between(7, 9) | df["hr"].between(17, 19)
    ).astype(int)

    return df


def numpy_feature_treatment(df: pd.DataFrame) -> pd.DataFrame:
    """NumPy-based transforms: target log, windspeed clip, cyclic encoding."""
    df = df.copy()

    # NumPy task #1 — log1p target.
    df[TARGET_COL] = np.log1p(df[TARGET_COL].values)

    # NumPy task #2 — clip windspeed at the 99th percentile.
    cap = np.percentile(df["windspeed"].values, 99)
    df["windspeed"] = np.clip(df["windspeed"].values, a_min=0, a_max=cap)

    # NumPy task #3 — cyclic hour encoding.
    hours = df["hr"].values.astype(float)
    df["hr_sin"] = np.sin(2 * np.pi * hours / 24.0)
    df["hr_cos"] = np.cos(2 * np.pi * hours / 24.0)

    # NumPy task #4 — cyclic month encoding.
    months = df["mnth"].values.astype(float)
    df["mnth_sin"] = np.sin(2 * np.pi * (months - 1) / 12.0)
    df["mnth_cos"] = np.cos(2 * np.pi * (months - 1) / 12.0)

    # NumPy task #5 — basic stat printout for confidence
    arr = df[["hr_sin", "hr_cos", "mnth_sin", "mnth_cos"]].values
    print(f"\nCyclic features ranges -> "
          f"min={arr.min():.3f}  max={arr.max():.3f}  "
          f"(should be in [-1, 1]).")

    # Replace raw hr/mnth with their cyclic versions; drop the originals.
    df = df.drop(columns=["hr", "mnth"])

    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode categorical columns."""
    df = pd.get_dummies(
        df,
        columns=["season", "weathersit", "weekday"],
        drop_first=True,
        dtype=int,
    )
    return df


def split_features_target(df: pd.DataFrame):
    """Return (X, y) as numpy arrays plus column names."""
    y = df[TARGET_COL].values
    X = df.drop(columns=[TARGET_COL])
    feature_names = X.columns.tolist()
    print(f"\nFinal feature matrix shape: {X.shape}")
    print(f"Target vector shape:         {y.shape}")
    print(f"Features used: {feature_names}")
    return X.values, y, feature_names


def train_test_split_and_scale(X, y):
    """Train/test split + standard scaling (fit on TRAIN only)."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE,
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    print(f"\nTrain shape: {X_train_s.shape}  |  Test shape: {X_test_s.shape}")
    return X_train_s, X_test_s, y_train, y_test, scaler


def run_preprocessing(df: pd.DataFrame):
    df = clean_dataframe(df)
    df = numpy_feature_treatment(df)
    df = encode_categoricals(df)
    X, y, feature_names = split_features_target(df)
    X_train, X_test, y_train, y_test, scaler = train_test_split_and_scale(X, y)
    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,           # log-scale
        "y_test": y_test,             # log-scale
        "scaler": scaler,
        "feature_names": feature_names,
        "df_clean": df,
    }


if __name__ == "__main__":
    from data_exploration import load_data

    df = load_data()
    out = run_preprocessing(df)
    print("\nPreprocessing finished.")
