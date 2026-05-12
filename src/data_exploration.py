"""
data_exploration.py
-------------------
Loads the Bike Sharing Demand dataset and prints exploratory information.

DATASET SOURCE
--------------
UCI Machine Learning Repository — "Bike Sharing Dataset"
URL: https://archive.ics.uci.edu/ml/datasets/Bike+Sharing+Dataset
Original paper: Fanaee-T, Hadi, and Gama, Joao. "Event labeling combining
ensemble detectors and background knowledge", Progress in Artificial
Intelligence (2013).

WHAT THE DATA IS
----------------
Each row is one HOUR in Washington D.C.'s "Capital Bikeshare" system in
2011-2012. There are 17,379 hourly records covering two full years of
operation. The system records how many bikes were rented each hour,
along with the weather and calendar context.

IMPORTANT COLUMNS
-----------------
Calendar / time context:
  dteday      - the date of the record
  season      - 1=winter, 2=spring, 3=summer, 4=fall
  yr          - 0=2011, 1=2012
  mnth        - month of the year (1..12)
  hr          - hour of the day (0..23)
  holiday     - 1 if the day is a holiday, else 0
  weekday     - day of the week (0..6)
  workingday  - 1 if it's a working day (not weekend, not holiday)

Weather:
  weathersit  - 1=clear, 2=mist, 3=light rain/snow, 4=heavy rain/snow
  temp        - normalized temperature in Celsius (0..1, max=41)
  atemp       - normalized "feels-like" temperature (0..1, max=50)
  hum         - normalized humidity (0..1)
  windspeed   - normalized wind speed (0..1, max=67)

Target:
  cnt         - total bike rentals during that hour (= casual + registered)

(We drop "instant", "casual", and "registered" before modeling because
"instant" is just an index and casual+registered = cnt by construction,
so they would leak the target.)

TASK TYPE
---------
Regression. The target "cnt" is a non-negative count, and the goal is to
predict how many bikes will be rented in a given hour from the calendar
and weather context. This matters operationally: bike-share operators
need to redistribute bikes between stations before demand spikes.
"""

import os
import pandas as pd

DATA_PATH = os.path.join("data", "bike_sharing_hour.csv")


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Load the dataset from CSV. (Pandas task: pd.read_csv)"""
    df = pd.read_csv(path)
    return df


def explore(df: pd.DataFrame) -> None:
    """Print exploratory summaries of the dataframe."""

    print("=" * 70)
    print("FIRST 5 ROWS")
    print("=" * 70)
    print(df.head())
    print()

    print("=" * 70)
    print("DATAFRAME INFO")
    print("=" * 70)
    df.info()
    print()

    print("=" * 70)
    print("SUMMARY STATISTICS")
    print("=" * 70)
    print(df.describe())
    print()

    print("=" * 70)
    print("MISSING VALUES PER COLUMN")
    print("=" * 70)
    print(df.isnull().sum())
    print(f"\nTotal missing cells: {df.isnull().sum().sum()}")
    print()

    # groupby — average rentals per hour of the day
    print("=" * 70)
    print("AVERAGE RENTALS BY HOUR OF DAY (groupby)")
    print("=" * 70)
    by_hour = df.groupby("hr")["cnt"].mean().round(1)
    print(by_hour.to_string())
    print()

    # groupby — average rentals per weather situation
    print("=" * 70)
    print("AVERAGE RENTALS BY WEATHER SITUATION (groupby)")
    print("=" * 70)
    weather_labels = {
        1: "1 - Clear/few clouds",
        2: "2 - Mist/cloudy",
        3: "3 - Light rain/snow",
        4: "4 - Heavy rain/snow",
    }
    by_weather = df.groupby("weathersit")["cnt"].mean().round(1)
    for k, v in by_weather.items():
        print(f"  {weather_labels.get(k, k):25s}  avg cnt = {v}")
    print()

    print("=" * 70)
    print("TARGET DISTRIBUTION (cnt)")
    print("=" * 70)
    print(f"  min : {df['cnt'].min()}")
    print(f"  max : {df['cnt'].max()}")
    print(f"  mean: {df['cnt'].mean():.2f}")
    print(f"  std : {df['cnt'].std():.2f}")
    print()


if __name__ == "__main__":
    df = load_data()
    explore(df)
