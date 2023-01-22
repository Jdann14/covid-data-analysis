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
