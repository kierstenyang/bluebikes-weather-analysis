"""
Bluebikes project - weather question (Kiersten), part 2
Separate weather from season: within-month comparison + regression.

Input: daily_rides_weather.csv (made by weather_eda.py)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

DATA_FILE = "daily_rides_weather.csv"
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def load_data(path):
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.dayofweek
    df["year"] = df["date"].dt.year
    # wet/dry label using the same rules as the weather categories
    df["wet"] = np.where(df["SNOW"] > 0, "snow",
                         np.where(df["PRCP"] >= 0.1, "rain", "dry"))
    return df


def month_comparison(df):
    """Rainy vs. dry days within the same month, so season is held fixed."""
    table = df.pivot_table(index="month", columns="wet",
                           values="rides", aggfunc="mean").round(0)
    table["rain_vs_dry_pct"] = ((table["rain"] / table["dry"] - 1) * 100).round(0)
    print("average daily rides by month, dry vs. rain vs. snow:")
    print(table, "\n")
    print("average within-month drop on rainy days:",
          round(table["rain_vs_dry_pct"].mean(), 1), "%\n")
    return table


def plot_month_comparison(table):
    x = np.arange(12)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - 0.2, table["dry"], width=0.4, label="Dry days")
    ax.bar(x + 0.2, table["rain"], width=0.4, label="Rainy days (>= 0.1 in)")
    ax.set_xticks(x)
    ax.set_xticklabels(MONTH_NAMES)
    ax.set_xlabel("Month")
    ax.set_ylabel("Average Bluebikes rides per day")
    ax.set_title("Rainy days have fewer rides than dry days in every month")
    ax.legend()
    plt.tight_layout()
    plt.savefig("rain_vs_dry_by_month.png", dpi=200)
    plt.show()


def run_regression(df, features, label):
    """Fit a linear regression and report test-set R^2 and RMSE."""
    categorical = [c for c in ["month", "day_of_week", "year"] if c in features]
    X = pd.get_dummies(df[features], columns=categorical,
                       drop_first=True).astype(float)
    y = df["rides"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    model = LinearRegression().fit(X_train, y_train)
    pred = model.predict(X_test)
    r2 = r2_score(y_test, pred)
    rmse = mean_squared_error(y_test, pred) ** 0.5
    print(f"{label:35s} R^2 = {r2:.3f}   RMSE = {rmse:,.0f} rides/day")

    coefs = pd.Series(model.coef_, index=X.columns)
    return model, coefs, y_test, pred


def plot_predicted_vs_actual(y_test, pred):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test, pred, s=12, alpha=0.6)
    top = max(y_test.max(), pred.max())
    ax.plot([0, top], [0, top], linestyle="--", color="gray", label="Perfect prediction")
    ax.set_xlabel("Actual rides per day")
    ax.set_ylabel("Predicted rides per day")
    ax.set_title("Weather + season model: predicted vs. actual daily rides")
    ax.legend()
    plt.tight_layout()
    plt.savefig("predicted_vs_actual.png", dpi=200)
    plt.show()


def main():
    df = load_data(DATA_FILE)

    table = month_comparison(df)
    plot_month_comparison(table)

    print("test-set results (80/20 split):")
    run_regression(df, ["TMAX"], "temperature only")
    run_regression(df, ["month"], "month only")
    _, coefs, _, _ = run_regression(
        df, ["TMAX", "PRCP", "SNOW", "month"], "temp + rain + snow + month")
    _, full_coefs, y_test, pred = run_regression(
        df, ["TMAX", "PRCP", "SNOW", "month", "day_of_week", "year"],
        "+ day of week + year")

    print("\nweather effects in the full model (holding month, day, year fixed):")
    print(f"  each +1°F of daily high: {full_coefs['TMAX']:+,.0f} rides")
    print(f"  each +1 in of rain:      {full_coefs['PRCP']:+,.0f} rides")
    print(f"  each +1 in of snow:      {full_coefs['SNOW']:+,.0f} rides")

    plot_predicted_vs_actual(y_test, pred)


if __name__ == "__main__":
    main()
