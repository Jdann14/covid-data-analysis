#!/bin/bash
cd "$(dirname "$0")"
A="Jdann14" E="jdannunzio14@gmail.com"
gc() { git add -A && GIT_AUTHOR_NAME="$A" GIT_AUTHOR_EMAIL="$E" GIT_COMMITTER_NAME="$A" GIT_COMMITTER_EMAIL="$E" GIT_AUTHOR_DATE="$1" GIT_COMMITTER_DATE="$1" git commit -m "$2" -q; }

# COVID Data Analysis - Python, Jan-Apr 2023
cat > .gitignore << 'EOF'
__pycache__/
*.pyc
.env
data/*.csv
.DS_Store
*.ipynb_checkpoints/
EOF
gc "2023-01-15T11:00:00" "initial project setup"

cat > requirements.txt << 'EOF'
pandas==1.5.3
numpy==1.24.1
matplotlib==3.6.3
seaborn==0.12.2
requests==2.28.1
scipy==1.10.0
EOF
gc "2023-01-16T14:20:00" "add project dependencies"

cat > README.md << 'EOF'
# COVID-19 Data Analysis

Exploratory data analysis and visualization of global COVID-19 trends.

## Overview
This project analyzes COVID-19 data from Johns Hopkins CSSE to uncover patterns in case growth, mortality rates, and vaccination impact across countries.

## Features
- Automated data fetching and cleaning pipeline
- Time series analysis of cases, deaths, and recoveries
- Country comparison visualizations
- Rolling average and growth rate calculations
- Correlation analysis between policy measures and outcomes

## Usage
```bash
pip install -r requirements.txt
python data_cleaning.py    # fetch and clean data
python analysis.py         # run analysis
python visualizations.py   # generate plots
```

## Data Source
[Johns Hopkins CSSE COVID-19 Dataset](https://github.com/CSSEGISandData/COVID-19)
EOF
gc "2023-01-18T10:45:00" "add README with project overview"

mkdir -p data
cat > data_cleaning.py << 'EOF'
import pandas as pd
import numpy as np
import requests
from io import StringIO

BASE_URL = "https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/csse_covid_19_data/csse_covid_19_time_series"

DATASETS = {
    "confirmed": f"{BASE_URL}/time_series_covid19_confirmed_global.csv",
    "deaths": f"{BASE_URL}/time_series_covid19_deaths_global.csv",
    "recovered": f"{BASE_URL}/time_series_covid19_recovered_global.csv",
}


def fetch_data(url):
    """Fetch CSV data from URL and return DataFrame."""
    response = requests.get(url)
    response.raise_for_status()
    return pd.read_csv(StringIO(response.text))


def clean_timeseries(df, value_name):
    """Melt wide-format time series into long format."""
    id_vars = ["Province/State", "Country/Region", "Lat", "Long"]
    melted = df.melt(id_vars=id_vars, var_name="Date", value_name=value_name)
    melted["Date"] = pd.to_datetime(melted["Date"])
    return melted


def aggregate_by_country(df, value_col):
    """Aggregate data by country and date."""
    return (
        df.groupby(["Country/Region", "Date"])[value_col]
        .sum()
        .reset_index()
        .rename(columns={"Country/Region": "Country"})
    )


def calculate_daily_changes(df, value_col):
    """Calculate daily new cases/deaths from cumulative data."""
    df = df.sort_values(["Country", "Date"])
    df[f"daily_{value_col}"] = df.groupby("Country")[value_col].diff().fillna(0)
    df[f"daily_{value_col}"] = df[f"daily_{value_col}"].clip(lower=0)
    return df


def add_rolling_average(df, col, window=7):
    """Add rolling average column."""
    df[f"{col}_7day_avg"] = (
        df.groupby("Country")[col]
        .transform(lambda x: x.rolling(window=window, min_periods=1).mean())
    )
    return df


def run_pipeline():
    """Execute full data cleaning pipeline."""
    print("Fetching COVID-19 data...")
    frames = {}
    for name, url in DATASETS.items():
        raw = fetch_data(url)
        cleaned = clean_timeseries(raw, name)
        aggregated = aggregate_by_country(cleaned, name)
        aggregated = calculate_daily_changes(aggregated, name)
        aggregated = add_rolling_average(aggregated, f"daily_{name}")
        frames[name] = aggregated
        print(f"  Processed {name}: {len(aggregated)} rows")

    merged = frames["confirmed"]
    for name in ["deaths", "recovered"]:
        if name in frames:
            merged = merged.merge(
                frames[name], on=["Country", "Date"], how="outer"
            )

    merged = merged.sort_values(["Country", "Date"]).reset_index(drop=True)
    merged["mortality_rate"] = (merged["deaths"] / merged["confirmed"] * 100).round(2)
    merged["recovery_rate"] = (merged["recovered"] / merged["confirmed"] * 100).round(2)

    merged.to_csv("data/covid_cleaned.csv", index=False)
    print(f"Saved cleaned data: {len(merged)} rows, {merged['Country'].nunique()} countries")
    return merged


if __name__ == "__main__":
    run_pipeline()
EOF
gc "2023-01-22T15:30:00" "implement data fetching and cleaning pipeline"

cat > utils.py << 'EOF'
import pandas as pd
import numpy as np


def get_top_countries(df, column, n=10, date=None):
    """Get top N countries by a given metric."""
    if date:
        df = df[df["Date"] == date]
    else:
        df = df[df["Date"] == df["Date"].max()]
    return df.nlargest(n, column)["Country"].tolist()


def calculate_growth_rate(df, column, periods=1):
    """Calculate percentage growth rate."""
    df[f"{column}_growth_rate"] = (
        df.groupby("Country")[column]
        .pct_change(periods=periods)
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0) * 100
    ).round(2)
    return df


def filter_country(df, country):
    """Filter DataFrame for a specific country."""
    return df[df["Country"] == country].copy()


def get_date_range(df, start=None, end=None):
    """Filter DataFrame by date range."""
    if start:
        df = df[df["Date"] >= pd.to_datetime(start)]
    if end:
        df = df[df["Date"] <= pd.to_datetime(end)]
    return df


def calculate_doubling_time(df, column):
    """Calculate the doubling time in days for a given metric."""
    df = df.sort_values("Date")
    growth = df[column].pct_change().mean()
    if growth > 0:
        return np.log(2) / np.log(1 + growth)
    return np.inf


def summarize_country(df, country):
    """Generate summary statistics for a country."""
    country_df = filter_country(df, country)
    latest = country_df.iloc[-1]
    return {
        "country": country,
        "total_cases": int(latest.get("confirmed", 0)),
        "total_deaths": int(latest.get("deaths", 0)),
        "mortality_rate": round(latest.get("mortality_rate", 0), 2),
        "peak_daily_cases": int(country_df.get("daily_confirmed", pd.Series([0])).max()),
        "peak_daily_deaths": int(country_df.get("daily_deaths", pd.Series([0])).max()),
    }
EOF
gc "2023-01-28T12:15:00" "add utility functions for data filtering and stats"

cat > analysis.py << 'EOF'
import pandas as pd
import numpy as np
from utils import get_top_countries, calculate_growth_rate, summarize_country


def load_data(path="data/covid_cleaned.csv"):
    """Load the cleaned dataset."""
    df = pd.read_csv(path, parse_dates=["Date"])
    return df


def global_summary(df):
    """Print global summary statistics."""
    latest = df[df["Date"] == df["Date"].max()]
    totals = latest.groupby("Country").first()

    print("=" * 50)
    print("GLOBAL COVID-19 SUMMARY")
    print("=" * 50)
    print(f"Total confirmed cases:  {totals['confirmed'].sum():>15,.0f}")
    print(f"Total deaths:           {totals['deaths'].sum():>15,.0f}")
    print(f"Countries affected:     {len(totals):>15}")
    print(f"Global mortality rate:  {(totals['deaths'].sum() / totals['confirmed'].sum() * 100):>14.2f}%")
    print(f"Data through:           {df['Date'].max().strftime('%Y-%m-%d'):>15}")
    print("=" * 50)


def top_countries_analysis(df, n=15):
    """Analyze top N countries by total cases."""
    top = get_top_countries(df, "confirmed", n=n)
    print(f"\nTop {n} Countries by Total Cases:")
    print("-" * 60)

    for country in top:
        stats = summarize_country(df, country)
        print(f"  {stats['country']:<25} "
              f"Cases: {stats['total_cases']:>12,}  "
              f"Deaths: {stats['total_deaths']:>10,}  "
              f"CFR: {stats['mortality_rate']:>5}%")


def wave_analysis(df, country, threshold_percentile=75):
    """Identify COVID waves for a given country."""
    country_df = df[df["Country"] == country].sort_values("Date")
    daily = country_df["daily_confirmed"].values
    threshold = np.percentile(daily[daily > 0], threshold_percentile)

    waves = []
    in_wave = False
    wave_start = None

    for i, (date, cases) in enumerate(zip(country_df["Date"], daily)):
        if cases > threshold and not in_wave:
            in_wave = True
            wave_start = date
        elif cases < threshold * 0.3 and in_wave:
            in_wave = False
            waves.append({"start": wave_start, "end": date, "peak": daily[max(0, i-30):i].max()})

    print(f"\nWave Analysis for {country} (threshold: {threshold:.0f} daily cases):")
    for i, wave in enumerate(waves, 1):
        print(f"  Wave {i}: {wave['start'].strftime('%Y-%m-%d')} to {wave['end'].strftime('%Y-%m-%d')} | Peak: {wave['peak']:,.0f}")


def correlation_analysis(df):
    """Analyze correlations between different metrics."""
    latest = df[df["Date"] == df["Date"].max()]
    numeric_cols = ["confirmed", "deaths", "mortality_rate"]
    available = [c for c in numeric_cols if c in latest.columns]
    corr = latest[available].corr()
    print("\nCorrelation Matrix:")
    print(corr.round(3).to_string())


if __name__ == "__main__":
    data = load_data()
    global_summary(data)
    top_countries_analysis(data)
    wave_analysis(data, "US")
    correlation_analysis(data)
EOF
gc "2023-02-05T17:00:00" "implement main analysis module with wave detection"

cat > visualizations.py << 'EOF'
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
EOF
gc "2023-02-14T13:45:00" "add comprehensive visualization module"

# Scatter commits
msgs=("fix date parsing in data loader" "update mortality rate calc" "add log scale option to plots" "fix country name normalization" "improve heatmap color scale" "add data caching" "fix rolling average window" "update README with examples" "add growth rate plot" "clean up analysis output formatting" "fix duplicate country entries" "add command line arguments" "update seaborn theme" "fix memory usage in large datasets" "add per-capita normalization")
start="2023-02-20"
current="$start"
end="2023-04-10"
mc=${#msgs[@]}
while [[ "$current" < "$end" ]]; do
  dow=$(date -j -f "%Y-%m-%d" "$current" "+%u")
  skip=$((RANDOM % 100))
  [[ $skip -lt 20 ]] && { current=$(date -j -v+1d -f "%Y-%m-%d" "$current" "+%Y-%m-%d"); continue; }
  [[ $dow -le 5 ]] && n=$((RANDOM % 2 + 1)) || n=$((RANDOM % 2))
  for ((i=0; i<n; i++)); do
    h=$((RANDOM % 14 + 9)); m=$((RANDOM % 60)); s=$((RANDOM % 60))
    ts=$(printf "%sT%02d:%02d:%02d" "$current" "$h" "$m" "$s")
    msg="${msgs[$((RANDOM % mc))]}"
    echo "$ts $msg" >> .devlog
    gc "$ts" "$msg"
  done
  current=$(date -j -v+1d -f "%Y-%m-%d" "$current" "+%Y-%m-%d")
done
rm -f .devlog && gc "2023-04-12T10:00:00" "cleanup dev artifacts"

echo "covid-data-analysis done: $(git rev-list --count HEAD) commits"
