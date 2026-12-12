"""
Bluebikes project - weather question (Kiersten)
How does weather affect daily Bluebikes ridership?

Inputs:
  logan_weather.csv  -> NOAA daily data for Boston Logan (TMAX, TMIN, PRCP, SNOW)
  trip data          -> either Jonathan's station-by-day file OR a folder of raw monthly trip CSVs
"""

import glob
import pandas as pd
import matplotlib.pyplot as plt

WEATHER_FILE = "logan_weather.csv"

# pick ONE of these depending on what you have
STATION_DAY_FILE = "station_daily_counts.csv"        # e.g. "station_day_counts.csv" once Jonathan sends it
TRIP_FOLDER = "trips"          # folder with raw monthly Bluebikes CSVs

# thresholds for the weather categories (inches / degrees F)
RAIN_MIN = 0.1
COLD_MAX = 40
NICE_LOW, NICE_HIGH = 60, 85

ORDER = ["snowy", "rainy", "cold", "mild", "nice", "hot"]


def load_weather(path):
    """Read the NOAA file and keep the columns we need."""
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["DATE"], format="%m/%d/%y").dt.date
    df = df[["date", "TMAX", "TMIN", "PRCP", "SNOW"]]

    print("missing values before cleaning:")
    print(df.isna().sum(), "\n")

    # NOAA leaves snow blank a lot in warm months, so treat blank snow as 0
    df["SNOW"] = df["SNOW"].fillna(0)
    # can't categorize a day without temp or rain, so drop those
    df = df.dropna(subset=["TMAX", "PRCP"])
    return df


def categorize(row):
    """
    Put each day in exactly one category. Checked in priority order so
    the categories never overlap (snow beats rain, rain beats cold, etc).
    """
    if row["SNOW"] > 0:
        return "snowy"
    if row["PRCP"] >= RAIN_MIN:
        return "rainy"
    if row["TMAX"] < COLD_MAX:
        return "cold"
    if row["TMAX"] > NICE_HIGH:
        return "hot"
    if NICE_LOW <= row["TMAX"] <= NICE_HIGH:
        return "nice"
    return "mild"  # dry, not cold, but not in the nice range either


def load_daily_rides():
    """Get total rides per day, from Jonathan's file or from raw trip CSVs."""
    if STATION_DAY_FILE:
        df = pd.read_csv(STATION_DAY_FILE)
        # assumes his file has a 'date' column and a count column called 'rides'
        # change the names here if his are different
        df["date"] = pd.to_datetime(df["date"]).dt.date
        return df.groupby("date")["pickups"].sum().reset_index(name="rides")

    counts = []
    for f in glob.glob(f"{TRIP_FOLDER}/**/*.csv", recursive=True):
        name = f.split("/")[-1]
        # skip mac junk files
        if "__MACOSX" in f or name.startswith("._"):
            continue

        cols = pd.read_csv(f, nrows=0).columns
        if "started_at" in cols:
            start_col = "started_at"
        elif "starttime" in cols:
            start_col = "starttime"
        else:
            print("skipping (no start time column):", name)
            continue

        trips = pd.read_csv(f, usecols=[start_col])
        dates = pd.to_datetime(trips[start_col], format="mixed").dt.date
        counts.append(dates.value_counts())
        print("read", name)

    daily = pd.concat(counts).groupby(level=0).sum()
    daily = daily.rename_axis("date").reset_index(name="rides")
    return daily


def summarize(df):
    """Mean / median / SD of daily rides for each weather category."""
    stats = df.groupby("weather")["rides"].agg(["count", "mean", "median", "std"])
    stats = stats.reindex([c for c in ORDER if c in stats.index]).round(1)
    print("daily rides by weather category:")
    print(stats, "\n")

    print("correlation between rides and high temp:",
          round(df["rides"].corr(df["TMAX"]), 3))
    print("correlation between rides and precipitation:",
          round(df["rides"].corr(df["PRCP"]), 3), "\n")
    return stats


def plot_temp_scatter(df):
    fig, ax = plt.subplots(figsize=(9, 5))
    for cat in ORDER:
        sub = df[df["weather"] == cat]
        ax.scatter(sub["TMAX"], sub["rides"], s=12, alpha=0.6, label=cat)
    ax.set_xlabel("Daily high temperature (°F)")
    ax.set_ylabel("Total Bluebikes rides")
    ax.set_title("Daily Bluebikes rides vs. high temperature, by weather type")
    ax.legend(title="Weather")
    plt.tight_layout()
    plt.savefig("rides_vs_temp.png", dpi=200)
    plt.show()


def plot_category_box(df):
    cats = [c for c in ORDER if c in df["weather"].unique()]
    data = [df.loc[df["weather"] == c, "rides"] for c in cats]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot(data)
    ax.set_xticks(range(1, len(cats) + 1))
    ax.set_xticklabels(cats)
    ax.set_xlabel("Weather category")
    ax.set_ylabel("Total Bluebikes rides per day")
    ax.set_title("Distribution of daily Bluebikes rides by weather category")
    plt.tight_layout()
    plt.savefig("rides_by_weather_box.png", dpi=200)
    plt.show()


def main():
    weather = load_weather(WEATHER_FILE)
    weather["weather"] = weather.apply(categorize, axis=1)
    print("number of days in each category:")
    print(weather["weather"].value_counts(), "\n")

    rides = load_daily_rides()

    # inner join so we only keep days that have both weather and trips
    df = pd.merge(rides, weather, on="date", how="inner")
    print(f"{len(df)} days after joining weather + rides\n")

    summarize(df)
    plot_temp_scatter(df)
    plot_category_box(df)

    # save the joined table in case teammates want it
    df.to_csv("daily_rides_weather.csv", index=False)


if __name__ == "__main__":
    main()
