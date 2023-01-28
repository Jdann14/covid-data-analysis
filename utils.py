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
