# Weather and Bluebikes Ridership

How much does weather drive bike-share demand in Boston? This repo is my part of a
4-person DS 2500 project (Fall 2026) analyzing 13M Bluebikes rides from 2023–2025.
I collected the weather data and led the weather analysis.

## Key findings
- Snowy days averaged ~4,000 rides vs. ~16,500 on nice days (about 76% fewer)
- Hot days were just as busy as nice days (~16,700 rides), so heat didn't reduce ridership
- A regression on weather and month explained **88% of the variation in daily rides
  (R² = 0.88)** on 220 test days the model never saw, with a typical error of ~1,900 rides/day
- Month mattered most, then temperature. Month was included so cold weather wasn't
  confused with winter in general

![Predicted vs actual daily rides](predicted_vs_actual.png)
![Rides by weather type](rides_by_weather_box.png)

## Data
- **Bluebikes trip history:** https://bluebikes.com/system-data (raw trips not
  included because of file size)
- **NOAA daily weather**, Boston Logan Airport station: `logan_weather.csv`
- `daily_rides_weather.csv`: daily ride totals joined with temperature,
  precipitation, snow, and a weather category

## Files
- `weather_eda.py`: exploratory analysis and charts
- `weather_regression.py`: regression model and evaluation (R², RMSE)

## Limits
One weather station covers the whole city, and the data only reflects existing
riders at existing stations.

## Team project
Teammates covered time of day, the school calendar, and neighborhood income.
Team: Jonathan Gazit, Kiersten Yang, Aydan Breen, Lasya Pamarthy