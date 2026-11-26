# Predicting NYSE Closing Prices with Linear Regression

MSc Data Science coursework for the *Learning from Data* module, University of Exeter (December 2023).

## What this project does

Uses supervised regression to predict a stock's closing price from New York Stock Exchange data (Kaggle, about 500 companies, 2010–2016), and evaluates how far the results can be trusted.

1. **Data preparation:** merges the split-adjusted prices, securities and fundamentals tables, converts dates, and fills missing earnings per share with the sub-industry mean, then the sector mean.
2. **Modelling:** for three securities in the same sector (Microsoft, Activision Blizzard and Electronic Arts), fits a linear regression to predict the same day's close. Recursive Feature Elimination (RFE) picks 3 of 10 candidate features. It chose `open`, `low` and `high` for all three securities.
3. **Evaluation:** compares training and test error using MAE, squared error and R², and checks the predictions against the next day's actual close.
4. **Extension:** `LFD_Assessment_PR.py` tries polynomial regression on single price features.

## Results

Typical results on the test set (the split is random, so the numbers change slightly from run to run):

| Security | Test MAE ($) | Test R² |
| --- | --- | --- |
| MSFT | 0.143 | 0.9997 |
| ATVI | 0.098 | 0.9998 |
| EA | 0.200 | 0.9998 |

## A note on the results

An R² of 0.9997 is too good to be true for stock prices, and the reason is data leakage, not predictive skill:

- The model is given the same day's `high` and `low`. The close always lies between them, so the target is largely contained in the inputs.
- The train/test split is random, not by date, so the test days sit inside the training period.
- The fundamentals table has one row per company per year, and the merge joins every year onto every trading day. Each day therefore appears four times, so a random split puts copies of the same day in both training and test sets.

Training and test errors are almost identical, which also rules out ordinary overfitting. The original presentation put the result down to overfitting. Leakage is the better explanation, and it fits the presentation's own finding that the model does badly against the next day's close.

A sound version would predict the next day's close using only information available beforehand, split the data by date, and compare against a naive "tomorrow's close equals today's close" baseline. The validation framework below does exactly that.

The values labelled "Root Mean Squared Error" in the scripts are mean squared error; no square root is taken.

## Validation framework (added November 2026)

Added after the coursework, to catch these problems automatically before a model is trusted. `validation/model_integrity.py` runs six checks and stops any model that fails one:

| Check | What it catches |
| --- | --- |
| Duplicate timestamps | The same day in several rows, so copies leak across a random split |
| Target bounds | Two inputs that tightly bracket the target, such as a day's high and low around its close |
| Single-feature dominance | One input explaining almost all of the target (a warning, not a fail) |
| Temporal split | A random split giving much better results than a split by date |
| Naive baseline | A model that does not beat a trivial forecast on later, unseen data |
| Generalisation gap | Test error much worse than training error |

When a baseline is supplied, the last two checks measure error relative to it, so a share price that rises over time is not mistaken for a model that fails to generalise. `tests/` covers each check on simulated data with known properties.

### Results on this dataset

Test period: the last 30% of trading days (late November 2014 to the end of 2016). Features are standardised before fitting.

| Security | Set-up | Verdict | Why |
| --- | --- | --- | --- |
| MSFT | Original (same-day close) | Not deployable | Duplicate days; high/low bracket the close |
| ATVI | Original (same-day close) | Not deployable | Duplicate days; high/low bracket the close |
| EA | Original (same-day close) | Not deployable | Duplicate days; high/low bracket the close |
| MSFT | Next-day forecast | Not deployable | No skill: −1.1% against "tomorrow equals today" |
| ATVI | Next-day forecast | Not deployable | No skill: 0.0% against "tomorrow equals today" |
| EA | Next-day forecast | Not deployable | No skill: −0.4% against "tomorrow equals today" |

What this shows:

- **The original model leaks, but it does not overfit.** Its errors on training and test data are within 8% of each other once price levels are accounted for, which confirms the leakage explanation above.
- **A baseline check alone is not enough.** The original model beats a "close equals open" baseline by more than 50%, but only because it can see the day's high and low. The bounds and duplicate checks are what catch it.
- **With leakage removed, linear regression has no edge.** The next-day model is clean (no duplicates, no bracketing, no overfitting) but cannot beat "tomorrow's close equals today's". That is the expected result for daily prices, and the framework correctly refuses to pass it.

Full details for each check are in `validation/results.md`.

## Repository contents

| File | What it is |
| --- | --- |
| `LFD_LR.ipynb` | Main notebook: data preparation, RFE and linear regression, with outputs |
| `LFD_Assessment_LR.py` | The same analysis as a script; also saves the figures |
| `LFD_Assessment_PR.py` | Polynomial regression experiment |
| `validation/` | Integrity checks, NYSE data preparation and the latest results (`results.md`) |
| `run_validation.py` | Runs the checks on the original set-up and on a next-day forecast |
| `tests/` | Tests for the checks on simulated data |
| `*.jpeg` | Figures: actual vs predicted close, next-day differences, MAE, RMSE and R² per security |
| `Learning From Data_Final.pdf` / `.pptx` | Final presentation |
| `LFD_NYSE_Project.zip`, `Vedant_Adawadkar_730042744.zip` | Archived submission, including the report and recorded presentation |

## How to run

1. Download the [New York Stock Exchange dataset from Kaggle](https://www.kaggle.com/datasets/dgawlik/nyse).
2. Put `prices-split-adjusted.csv`, `securities.csv` and `fundamentals.csv` in a folder called `Assets` next to the scripts.
3. Install Python 3 with `pandas`, `scikit-learn`, `matplotlib` and `seaborn`.
4. Run `python LFD_Assessment_LR.py` or open `LFD_LR.ipynb` in Jupyter.
5. Run the validation framework with `python run_validation.py --assets Assets`, and its tests with `python -m pytest tests` (needs `pytest`).

## Tools

Python, pandas, scikit-learn, Matplotlib, seaborn, Jupyter
