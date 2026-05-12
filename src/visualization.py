"""
visualization.py
----------------
Creates 3 Matplotlib (PNG) plots and 2 Plotly (HTML) plots for the
Bike Sharing dataset, all saved into outputs/plots/.

The plots are designed to illustrate the regression problem: how does
the number of hourly rentals depend on the calendar and weather context?
"""

import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.express as px

PLOTS_DIR = os.path.join("outputs", "plots")


def _ensure_dir():
    os.makedirs(PLOTS_DIR, exist_ok=True)


# ----------------------------------------------------------------------
#  Matplotlib
# ----------------------------------------------------------------------

def plot_rentals_by_hour(df: pd.DataFrame) -> str:
    """Line plot: average rentals by hour of day, split working vs not."""
    _ensure_dir()
    avg = df.groupby(["hr", "workingday"])["cnt"].mean().unstack()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(avg.index, avg[1], marker="o", label="Working day", color="#2563eb")
    ax.plot(avg.index, avg[0], marker="s", label="Weekend / holiday",
            color="#dc2626")
    ax.set_title("Average Hourly Bike Rentals — Working vs Non-Working Days")
    ax.set_xlabel("Hour of the day")
    ax.set_ylabel("Average rentals")
    ax.set_xticks(range(0, 24, 2))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, "01_rentals_by_hour.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def plot_rentals_histogram(df: pd.DataFrame) -> str:
    """Histogram of the target variable — required: histogram."""
    _ensure_dir()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(df["cnt"].values, bins=60, color="#0ea5e9", edgecolor="white")
    ax.set_title("Distribution of Hourly Bike Rentals (cnt)")
    ax.set_xlabel("Rentals in the hour")
    ax.set_ylabel("Number of hours")
    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, "02_rentals_histogram.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def plot_temp_vs_rentals(df: pd.DataFrame) -> str:
    """
    Scatter plot of temperature vs rentals — directly explains the
    regression problem (warmer => more rentals, but with diminishing
    returns at the top end).
    """
    _ensure_dir()
    sample = df.sample(n=min(3000, len(df)), random_state=0)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(
        sample["temp"], sample["cnt"],
        alpha=0.25, s=15, color="#16a34a",
    )
    ax.set_title("Temperature vs Hourly Rentals (sampled)")
    ax.set_xlabel("Normalized temperature (0..1, max = 41 C)")
    ax.set_ylabel("Rentals in the hour")
    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, "03_temp_vs_rentals.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------
#  Plotly
# ----------------------------------------------------------------------

def plotly_rentals_by_month(df: pd.DataFrame) -> str:
    """Interactive bar — average rentals per month, split by year."""
    _ensure_dir()
    grouped = (
        df.groupby(["yr", "mnth"])["cnt"].mean().reset_index()
    )
    grouped["year"] = grouped["yr"].map({0: "2011", 1: "2012"})
    fig = px.bar(
        grouped,
        x="mnth", y="cnt", color="year", barmode="group",
        labels={"cnt": "Average rentals per hour", "mnth": "Month"},
        title="Average Hourly Rentals by Month — 2011 vs 2012",
    )
    fig.update_layout(xaxis=dict(tickmode="linear", dtick=1))
    out = os.path.join(PLOTS_DIR, "04_rentals_by_month.html")
    fig.write_html(out, include_plotlyjs="cdn")
    return out


def plotly_weather_scatter(df: pd.DataFrame) -> str:
    """Interactive scatter — humidity vs rentals, colored by weather."""
    _ensure_dir()
    sample = df.sample(n=min(3000, len(df)), random_state=1).copy()
    sample["weather"] = sample["weathersit"].map({
        1: "Clear",
        2: "Mist",
        3: "Light rain/snow",
        4: "Heavy rain/snow",
    })
    fig = px.scatter(
        sample,
        x="hum", y="cnt", color="weather",
        hover_data=["temp", "windspeed", "hr"],
        title="Humidity vs Rentals, Colored by Weather Situation (sampled)",
        labels={"hum": "Normalized humidity",
                "cnt": "Rentals in the hour"},
        opacity=0.6,
    )
    out = os.path.join(PLOTS_DIR, "05_humidity_vs_rentals.html")
    fig.write_html(out, include_plotlyjs="cdn")
    return out


def make_all_plots(df: pd.DataFrame) -> list:
    paths = [
        plot_rentals_by_hour(df),
        plot_rentals_histogram(df),
        plot_temp_vs_rentals(df),
        plotly_rentals_by_month(df),
        plotly_weather_scatter(df),
    ]
    print("Saved plots:")
    for p in paths:
        print(f"  - {p}")
    return paths


if __name__ == "__main__":
    from data_exploration import load_data
    make_all_plots(load_data())
