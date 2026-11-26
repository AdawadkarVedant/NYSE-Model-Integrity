"""Run the integrity checks on the original coursework model and on a next-day forecast.

Usage:
    python run_validation.py --assets Assets --symbols MSFT ATVI EA

Writes a markdown summary to validation/results.md and prints the full reports.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from sklearn.feature_selection import RFE
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from validation import run_integrity_checks
from validation.nyse_data import load_original_merge, load_prices, next_day_frame, original_frame


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", default="Assets", help="folder holding the Kaggle CSV files")
    p.add_argument("--symbols", nargs="+", default=["MSFT", "ATVI", "EA"])
    p.add_argument("--out", default="validation/results.md")
    args = p.parse_args()

    merged = load_original_merge(args.assets)
    prices = load_prices(args.assets)

    rows = []
    for symbol in args.symbols:
        X, y, order = original_frame(merged, symbol)
        rep = run_integrity_checks(make_pipeline(StandardScaler(), RFE(LinearRegression(), n_features_to_select=3)),
                                   X, y, order,
                                   baseline=X["open"].to_numpy(), baseline_name="'close equals open' baseline")
        print(f"\n=== {symbol}: original set-up (same-day close, RFE + linear regression) ===\n{rep}")
        rows += [(symbol, "original", r) for r in rep.results]

        X, y, order, base = next_day_frame(prices, symbol)
        rep = run_integrity_checks(make_pipeline(StandardScaler(), LinearRegression()), X, y, order, baseline=base,
                                   baseline_name="'tomorrow equals today' baseline")
        print(f"\n=== {symbol}: next-day forecast (linear regression) ===\n{rep}")
        rows += [(symbol, "next-day", r) for r in rep.results]

    lines = ["| Security | Set-up | Check | Result | Detail |", "| --- | --- | --- | --- | --- |"]
    lines += [f"| {s} | {setup} | {r.name} | {r.label if r.passed else f"**{r.label}**"} | {r.detail} |"
              for s, setup, r in rows]
    Path(args.out).write_text("# Integrity check results\n\n" + "\n".join(lines) + "\n")
    print(f"\nSummary written to {args.out}")


if __name__ == "__main__":
    main()
