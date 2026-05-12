"""
model.py
--------
Trains a regression model on the preprocessed Bike Sharing data.

CHOICE OF MODEL
---------------
We use a Decision Tree Regressor. It is one of the three regression
models the project rubric allows (Linear / Decision Tree / KNN). We pick
a Decision Tree because:

  - The relationship between the inputs (hour of day, weather, season)
    and the target is strongly non-linear — e.g. rentals peak twice a
    day at rush hours on working days but follow one big mid-day hump
    on weekends. Linear Regression cannot model this without manual
    interaction features.
  - It naturally handles the mix of one-hot-encoded categorical
    features (season, weather, weekday) and numeric features
    (temp, humidity, cyclic hour) with no extra treatment.
  - It is interpretable — feature importances tell us which signals
    matter.

We cap depth and set a minimum leaf size to limit overfitting.
"""

import numpy as np
from sklearn.tree import DecisionTreeRegressor

RANDOM_STATE = 42


def build_model() -> DecisionTreeRegressor:
    """Return an untrained DecisionTreeRegressor with sensible defaults."""
    return DecisionTreeRegressor(
        max_depth=12,
        min_samples_leaf=5,
        random_state=RANDOM_STATE,
    )


def train_model(model, X_train, y_train):
    """Fit the model on the training data."""
    model.fit(X_train, y_train)
    return model


def predict(model, X) -> np.ndarray:
    """Return predictions (still on the log1p scale)."""
    return model.predict(X)


if __name__ == "__main__":
    from data_exploration import load_data
    from preprocessing import run_preprocessing

    df = load_data()
    bundle = run_preprocessing(df)
    model = build_model()
    train_model(model, bundle["X_train"], bundle["y_train"])
    preds = predict(model, bundle["X_test"])
    print(f"Smoke test — predicted {len(preds)} test points; "
          f"mean log-pred = {preds.mean():.3f}")
