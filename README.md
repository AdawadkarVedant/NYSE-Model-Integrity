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

Training and test errors are almost identical, which also rules out ordinary overfitting. The original presentation put the result down to overfitting. Leakage is the better explanation, and it fits the presentation's own finding that the model does badly against the next day's close.

A sound version would predict the next day's close using only information available beforehand, split the data by date, and compare against a naive "tomorrow's close equals today's close" baseline.

The values labelled "Root Mean Squared Error" in the scripts are mean squared error; no square root is taken.

## Repository contents

| File | What it is |
| --- | --- |
| `LFD_LR.ipynb` | Main notebook: data preparation, RFE and linear regression, with outputs |
| `LFD_Assessment_LR.py` | The same analysis as a script; also saves the figures |
| `LFD_Assessment_PR.py` | Polynomial regression experiment |
| `*.jpeg` | Figures: actual vs predicted close, next-day differences, MAE, RMSE and R² per security |
| `Learning From Data_Final.pdf` / `.pptx` | Final presentation |
| `LFD_NYSE_Project.zip`, `Vedant_Adawadkar_730042744.zip` | Archived submission, including the report and recorded presentation |

## How to run

1. Download the [New York Stock Exchange dataset from Kaggle](https://www.kaggle.com/datasets/dgawlik/nyse).
2. Put `prices-split-adjusted.csv`, `securities.csv` and `fundamentals.csv` in a folder called `Assets` next to the scripts.
3. Install Python 3 with `pandas`, `scikit-learn`, `matplotlib` and `seaborn`.
4. Run `python LFD_Assessment_LR.py` or open `LFD_LR.ipynb` in Jupyter.

## Tools

Python, pandas, scikit-learn, Matplotlib, seaborn, Jupyter
