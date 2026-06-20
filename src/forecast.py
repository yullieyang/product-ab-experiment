"""
forecast.py
-----------
Forecasts a key product metric (Daily Active Users) with a hold-out backtest —
the kind of forecast used for goal-setting and anomaly monitoring.

Approach: hold out the last 28 days, fit ARIMA on the rest, forecast forward,
and report backtest error (MAPE) with a 95% prediction interval.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data", "dau.csv")
FIG = os.path.join(HERE, "figures")
RES = os.path.join(HERE, "results")

HOLDOUT = 28


def main():
    df = pd.read_csv(DATA, parse_dates=["date"]).set_index("date")
    y = df["dau"].astype(float)
    train, test = y.iloc[:-HOLDOUT], y.iloc[-HOLDOUT:]

    # ARIMA with weekly-ish differencing; (2,1,2) is a reasonable default for
    # trended daily data with short seasonality captured via AR/MA terms.
    model = ARIMA(train, order=(2, 1, 2)).fit()
    fc = model.get_forecast(steps=HOLDOUT)
    mean = fc.predicted_mean
    ci = fc.conf_int(alpha=0.05)

    mape = np.mean(np.abs((test.values - mean.values) / test.values)) * 100

    lines = ["# DAU Forecast — 28-day hold-out backtest\n",
             f"- Train: {len(train)} days | Hold-out: {HOLDOUT} days",
             f"- Model: ARIMA(2,1,2)",
             f"- **Backtest MAPE: {mape:.2f}%**",
             "- *Use:* powers goal-setting and anomaly monitoring — a forecast band "
             "tells you when an observed metric move is real vs. noise.\n"]
    with open(os.path.join(RES, "forecast_results.md"), "w") as f:
        f.write("\n".join(lines))

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(train.index, train.values, color="#9aa0a6", label="train")
    ax.plot(test.index, test.values, color="#0b8043", label="actual (hold-out)")
    ax.plot(mean.index, mean.values, color="#1a73e8", label="forecast")
    ax.fill_between(ci.index, ci.iloc[:, 0], ci.iloc[:, 1], color="#1a73e8", alpha=0.15,
                    label="95% PI")
    ax.set_title(f"DAU forecast vs. actual — backtest MAPE {mape:.2f}%")
    ax.set_ylabel("daily active users")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "dau_forecast.png"), dpi=130)
    plt.close(fig)

    print(f"Backtest MAPE: {mape:.2f}%  ->  wrote results/forecast_results.md + figure")


if __name__ == "__main__":
    main()
