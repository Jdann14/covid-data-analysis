import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from utils import get_top_countries, filter_country

sns.set_theme(style="darkgrid")
plt.rcParams["figure.figsize"] = (14, 8)
plt.rcParams["figure.dpi"] = 150


def plot_cases_over_time(df, countries, metric="confirmed", rolling=True):
    """Plot cumulative or daily cases over time for multiple countries."""
    fig, ax = plt.subplots()
    col = f"daily_{metric}_7day_avg" if rolling else metric

    for country in countries:
        country_df = filter_country(df, country)
        ax.plot(country_df["Date"], country_df[col], label=country, linewidth=1.5)

    ax.set_title(f'COVID-19 {"7-Day Avg" if rolling else "Cumulative"} {metric.title()} by Country')
    ax.set_xlabel("Date")
    ax.set_ylabel(f'{"Daily" if rolling else "Total"} {metric.title()}')
    ax.legend(loc="upper left", fontsize=8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f"data/{metric}_over_time.png")
    plt.close()
    print(f"Saved: data/{metric}_over_time.png")


def plot_mortality_heatmap(df, n=20):
    """Create heatmap of monthly mortality rates by country."""
    top = get_top_countries(df, "confirmed", n=n)
    subset = df[df["Country"].isin(top)].copy()
    subset["Month"] = subset["Date"].dt.to_period("M").astype(str)

    pivot = subset.pivot_table(values="mortality_rate", index="Country", columns="Month", aggfunc="mean")
    pivot = pivot.fillna(0)

    fig, ax = plt.subplots(figsize=(20, 10))
    sns.heatmap(pivot, cmap="YlOrRd", ax=ax, linewidths=0.5, fmt=".1f")
    ax.set_title("Monthly Mortality Rate by Country (%)")
    plt.tight_layout()
    plt.savefig("data/mortality_heatmap.png")
    plt.close()
    print("Saved: data/mortality_heatmap.png")


def plot_top_countries_bar(df, metric="confirmed", n=15):
    """Bar chart of top countries by given metric."""
    latest = df[df["Date"] == df["Date"].max()]
    top = latest.nlargest(n, metric)

    fig, ax = plt.subplots()
    colors = sns.color_palette("viridis", n)
    bars = ax.barh(top["Country"], top[metric], color=colors)
    ax.set_xlabel(metric.title())
    ax.set_title(f"Top {n} Countries by {metric.title()}")
    ax.invert_yaxis()

    for bar, val in zip(bars, top[metric]):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2,
                f" {val:,.0f}", va="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(f"data/top_{metric}_bar.png")
    plt.close()
    print(f"Saved: data/top_{metric}_bar.png")


def plot_daily_vs_cumulative(df, country):
    """Dual axis plot: daily cases vs cumulative."""
    country_df = filter_country(df, country)

    fig, ax1 = plt.subplots()
    ax2 = ax1.twinx()

    ax1.bar(country_df["Date"], country_df["daily_confirmed"], alpha=0.3, color="steelblue", label="Daily Cases")
    ax1.plot(country_df["Date"], country_df["daily_confirmed_7day_avg"], color="navy", linewidth=2, label="7-Day Avg")
    ax2.plot(country_df["Date"], country_df["confirmed"], color="red", linewidth=2, label="Cumulative", linestyle="--")

    ax1.set_xlabel("Date")
    ax1.set_ylabel("Daily Cases", color="steelblue")
    ax2.set_ylabel("Cumulative Cases", color="red")
    ax1.set_title(f"COVID-19 Cases in {country}")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    plt.tight_layout()
    plt.savefig(f"data/{country.lower()}_daily_cumulative.png")
    plt.close()
    print(f"Saved: data/{country.lower()}_daily_cumulative.png")


if __name__ == "__main__":
    df = pd.read_csv("data/covid_cleaned.csv", parse_dates=["Date"])
    top = get_top_countries(df, "confirmed", n=10)
    plot_cases_over_time(df, top, metric="confirmed")
    plot_cases_over_time(df, top, metric="deaths")
    plot_mortality_heatmap(df)
    plot_top_countries_bar(df, "confirmed")
    plot_top_countries_bar(df, "deaths")
    plot_daily_vs_cumulative(df, "US")
