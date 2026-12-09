# COMP3106 Group 90 - AI Stock Trading Agent

## Project Overview

This project predicts weekly stock price movements for 10 US fast-food
companies and turns the predictions into Buy, Sell, or Hold decisions.
A $1,000 portfolio ($500 invested, $50 per company, plus $500 cash) is
simulated week by week and compared against a buy-and-hold strategy.

## Team Members

- Hoang Phu Xin (101346112)
- Jin Liu (101344075)

## AI Methods

Both trees are implemented from scratch with NumPy (no `sklearn.tree`).

- **Decision Tree Classifier:** predicts whether a stock rises (surge) or
  falls (dip) from Monday open to Friday close. Splits by entropy and
  information gain.
- **Decision Tree Regressor:** predicts the weekly percentage return.
  Splits by variance reduction.
- **Rule-Based Trading Agent:** combines both predictions into Buy, Sell,
  or Hold decisions.

## Dataset

10 companies (2 per category): MCD, WEN (burger), DPZ, PZZA (pizza),
CMG, YUM (Mexican), SBUX, BROS (coffee), WING, LOCO (chicken).

16 input features per company-week:
- Weekly market: previous week's return, 4-week average return,
  previous week's volatility, relative volume, previous week's S&P 500 return
- Quarterly financial: EPS, revenue growth, net profit margin, CapEx ratio
- Monthly economic: unemployment rate, real PCE growth
- Food category: 5 one-hot columns

Quarterly and monthly values are only used after their release dates.
Training: January-November 2025 (470 rows). Test: December 2025 (40 rows).

## Setup

    pip install -r requirements.txt

## How to Run

Run from the project root, in this order:

    python src/train_classifier_from_scratch.py
    python src/trainRegressor.py
    python src/simulate_trading.py

1. **Classifier:** tunes with 5-fold expanding-window cross-validation and
   saves results to `outputs/classifier_manual/`.
2. **Regressor:** same folds and grid; saves results to
   `outputs/regressor_manual/`.
3. **Trading simulation:** tunes the buy/sell threshold on the validation
   weeks, then compares strategies on December. Saves results to
   `outputs/trading/`.

## Project Structure

- `data/raw/`: original data (stock prices, financial reports, economic data)
- `data/processed/`: weekly datasets used by the models
- `src/`: source code
  - `manual_decision_tree.py`: entropy-based classification tree
  - `train_classifier_from_scratch.py`: classifier tuning and evaluation
  - `regressionTree.py`: variance-based regression tree
  - `trainRegressor.py`: regressor tuning and evaluation
  - `simulate_trading.py`: Buy/Sell/Hold simulation
- `outputs/`: cross-validation tables, predictions, trees, and results


## Key Results

| Metric | Validation (weeks 23–47) | December 2025 |
|---|---:|---:|
| Classifier Accuracy | 0.564 | 0.475 |
| Majority-Class Baseline Accuracy | 0.552 | 0.525 |
| Regressor MAE | 3.794 | 2.564 |
| Zero-Return Baseline MAE | 3.677 | 2.509 |
| Combined Strategy Final Value | $930.57 | $1,003.38 |
| Buy-and-Hold Final Value | $930.57 | $1,003.38 |

*MAE is measured in percentage points. Both portfolio simulations start with $1,000.*

Neither model consistently outperformed its prediction baseline. The selected combined trading strategy made no trades and therefore achieved the same portfolio return as buy-and-hold.

For detailed methodology, additional trading strategy comparisons, and discussion of limitations, see the final project report.
