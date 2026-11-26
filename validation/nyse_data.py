"""Load the Kaggle NYSE data and build the two problem framings that are compared.

* `original_frame`  - the coursework set-up: same-day close from same-day prices and
                      fundamentals, on the data as merged in LFD_Assessment_LR.py
* `next_day_frame`  - a forecasting set-up: next day's close from information known
                      at today's close, compared against "tomorrow equals today"
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

FUNDAMENTAL_FEATURES = ["After Tax ROE", "Gross Profit", "Gross Margin", "Profit Margin",
                        "Total Revenue", "Earnings Per Share"]
ORIGINAL_FEATURES = ["open", "low", "high", "volume"] + FUNDAMENTAL_FEATURES


def load_prices(assets: str | Path) -> pd.DataFrame:
    prices = pd.read_csv(Path(assets) / "prices-split-adjusted.csv")
    prices["date"] = pd.to_datetime(prices["date"])
    return prices


def load_original_merge(assets: str | Path) -> pd.DataFrame:
    """Reproduce the data preparation in LFD_Assessment_LR.py, including its joins."""
    assets = Path(assets)
    prices = load_prices(assets)
    securities = pd.read_csv(assets / "securities.csv").rename(columns={"Ticker symbol": "symbol"})
    fundamentals = pd.read_csv(assets / "fundamentals.csv").rename(columns={"Ticker Symbol": "symbol"})

    df = prices.merge(securities, on="symbol", how="left").merge(fundamentals, on="symbol", how="left")
    df = df[["date", "symbol", "open", "close", "high", "low", "volume", "GICS Sector", "GICS Sub Industry"]
            + FUNDAMENTAL_FEATURES].copy()
    df = df.dropna(subset=FUNDAMENTAL_FEATURES, how="all")

    for keys in (["GICS Sector", "GICS Sub Industry"], ["GICS Sector"]):
        mean_eps = df.groupby(keys)["Earnings Per Share"].transform("mean")
        df["Earnings Per Share"] = df["Earnings Per Share"].fillna(mean_eps)
    return df


def original_frame(merged: pd.DataFrame, symbol: str):
    """X, y, order for the coursework set-up (same-day close)."""
    d = merged[merged["symbol"].eq(symbol)].dropna(subset=ORIGINAL_FEATURES + ["close"]).sort_values("date")
    return d[ORIGINAL_FEATURES].reset_index(drop=True), d["close"].to_numpy(), d["date"].to_numpy()


def next_day_frame(prices: pd.DataFrame, symbol: str):
    """X, y, order, baseline for next-day forecasting, one row per trading day.

    Features are today's open, high, low, close and volume, all known at today's
    close. The target is tomorrow's close; the baseline forecast is today's close.
    """
    d = (prices[prices["symbol"].eq(symbol)]
         .drop_duplicates(subset="date").sort_values("date").reset_index(drop=True))
    d["target"] = d["close"].shift(-1)
    d = d.dropna(subset=["target"])
    X = d[["open", "high", "low", "close", "volume"]].reset_index(drop=True)
    return X, d["target"].to_numpy(), d["date"].to_numpy(), d["close"].to_numpy()
