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
