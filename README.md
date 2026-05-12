# Bike Sharing Demand — ML Mini Project

Predicting how many bikes will be rented from Washington D.C.'s
"Capital Bikeshare" system in a given hour, from calendar and weather
context.

## Dataset

**Source:** UCI Machine Learning Repository — *Bike Sharing Dataset*
https://archive.ics.uci.edu/ml/datasets/Bike+Sharing+Dataset

- 17,379 hourly records over 2011–2012
- 12 useful predictors (after dropping the index, date, and the two
  count subtotals that sum to the target) covering hour of day, day of
  week, season, and weather (temperature, humidity, wind, conditions)
- Target: `cnt` — total bike rentals during that hour

## Task

**Regression.** Target is a non-negative count; predictions are real
numbers we round / clip back to ≥ 0.

## Pipeline

```
data/bike_sharing_hour.csv
        |
        v
src/data_exploration.py    -- load + inspect
src/preprocessing.py       -- clean, log-transform, cyclic-encode time
src/visualization.py       -- 3 Matplotlib + 2 Plotly charts
src/model.py               -- DecisionTreeRegressor
src/evaluation.py          -- MAE / MSE / RMSE / R^2
src/main.py                -- runs the whole pipeline
```

Run:

```bash
pip install -r requirements.txt
python src/main.py
```

## Model

`DecisionTreeRegressor(max_depth=12, min_samples_leaf=5)`

Why this model:

- The relationship between hour-of-day and rentals is strongly
  non-linear (two rush-hour spikes on working days, one mid-day hump
  on weekends). Linear Regression cannot fit this without manual
  interaction features.
- Handles the mix of one-hot-encoded categoricals (season, weather)
  and numeric features without further treatment.

We model `log1p(rentals)` and invert with `expm1` at evaluation time
so all reported metrics are in actual bikes-per-hour.

## Results (held-out 20% test set)

See `outputs/results/metrics.txt`. Headline:

| Metric | Value |
|--------|------:|
| MAE    | ~31 rentals/hr |
| RMSE   | ~50 rentals/hr |
| R²     | ~0.90 |

## Project structure

```
.
├── data/
│   └── bike_sharing_hour.csv
├── src/
│   ├── data_exploration.py
│   ├── preprocessing.py
│   ├── visualization.py
│   ├── model.py
│   ├── evaluation.py
│   └── main.py
├── outputs/
│   ├── plots/
│   └── results/
├── requirements.txt
└── README.md
```

## Answers to the rubric's evaluation questions

1. **Task:** regression — predict hourly bike rentals.
2. **Model:** Decision Tree Regressor (depth 12, min leaf 5), trained
   on `log1p(rentals)`.
3. **Performance:** R² ≈ 0.90 — the model explains about 90% of the
   variance in hourly rentals.
4. **Metrics used:** MAE, MSE, RMSE, R². RMSE is larger than MAE
   because squaring punishes the rare hours where the prediction is
   far off.
5. **Mistakes:** typical error is around 30 bikes/hour. The largest
   errors come from rare extreme-demand spikes (concerts, marathons)
   that aren't in the features.
6. **Improvements:** Random Forest / Gradient Boosting would beat a
   single tree; lag features (last hour's rentals, same hour
   yesterday) would push R² past 0.95; a production system would also
   pull live weather forecasts and event calendars.
