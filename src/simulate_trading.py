"""Group 90: Buy/Sell/Hold trading simulation.

Run from the project root (after both models have been trained):
    python src/simulate_trading.py

Combines the classifier and regressor predictions into weekly decisions and
compares strategies. Thresholds are tuned on the cross-validation weeks only;
December is used once, at the end
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

START_CASH = 500.0
START_POSITION = 50.0
TRADE_SIZE = 50.0
THRESHOLDS = [0.0, 0.5, 1.0, 1.5, 2.0]
PROB_LEVELS = [0.55, 0.60, 0.65]


def load_predictions(classifier_file, regressor_file):
    """Join both models' predictions on ticker and week."""
    cls = pd.read_csv(classifier_file, parse_dates=["week_date"])
    reg = pd.read_csv(regressor_file, parse_dates=["week_date"])
    cls = cls[["ticker", "week_date", "predicted_surge_dip", "prob_up"]]
    reg = reg[["ticker", "week_date", "weekly_return_pct", "predicted_return_pct"]]
    merged = cls.merge(reg, on=["ticker", "week_date"], how="inner")
    if len(merged) != len(cls) or len(merged) != len(reg):
        raise ValueError("Classifier and regressor predictions do not line up")
    return merged.sort_values(["week_date", "ticker"]).reset_index(drop=True)


# Each rule takes one row and returns "Buy", "Sell" or "Hold".
def combined_rule(threshold):
    def rule(row):
        if row.predicted_surge_dip == 1 and row.predicted_return_pct > threshold:
            return "Buy"
        if row.predicted_surge_dip == 0 and row.predicted_return_pct < -threshold:
            return "Sell"
        return "Hold"
    return rule


def classifier_rule(row):
    return "Buy" if row.predicted_surge_dip == 1 else "Sell"


def regressor_rule(threshold):
    def rule(row):
        if row.predicted_return_pct > threshold:
            return "Buy"
        if row.predicted_return_pct < -threshold:
            return "Sell"
        return "Hold"
    return rule


def probability_rule(prob_level, threshold):
    # extra experiment: act only when the classifier's leaf is confident
    def rule(row):
        if row.prob_up >= prob_level and row.predicted_return_pct > threshold:
            return "Buy"
        if row.prob_up <= 1 - prob_level and row.predicted_return_pct < -threshold:
            return "Sell"
        return "Hold"
    return rule


def buy_and_hold_rule(row):
    return "Hold"


def simulate(predictions, rule):
    """Run one strategy week by week. Decisions are made on Monday,
    then every position moves by that week's actual return."""
    positions = {t: START_POSITION for t in predictions["ticker"].unique()}
    cash = START_CASH
    value_before = cash + sum(positions.values())
    weekly, decisions = [], []

    for week, rows in predictions.groupby("week_date"):
        for row in rows.itertuples():
            action = rule(row)
            if action == "Buy" and cash >= TRADE_SIZE:
                positions[row.ticker] += TRADE_SIZE
                cash -= TRADE_SIZE
            elif action == "Sell" and positions[row.ticker] > 0:
                amount = min(TRADE_SIZE, positions[row.ticker])
                positions[row.ticker] -= amount
                cash += amount
            else:
                action = "Hold"     # wanted to buy but no cash left
            decisions.append({"week_date": week, "ticker": row.ticker, "action": action})

        for row in rows.itertuples():
            positions[row.ticker] *= 1 + row.weekly_return_pct / 100

        value_after = cash + sum(positions.values())
        weekly.append({"week_date": week, "portfolio_value": value_after,
                       "weekly_change": value_after - value_before, "cash": cash})
        value_before = value_after

    return pd.DataFrame(weekly), pd.DataFrame(decisions)


def summarize(name, weekly, decisions, setting=""):
    final = weekly["portfolio_value"].iloc[-1]
    counts = decisions["action"].value_counts()
    return {
        "strategy": name,
        "setting": setting,
        "final_value": round(final, 2),
        "total_return_pct": round((final - 1000) / 10, 2),
        "largest_weekly_loss": round(min(weekly["weekly_change"].min(), 0), 2),
        "buys": int(counts.get("Buy", 0)),
        "sells": int(counts.get("Sell", 0)),
        "holds": int(counts.get("Hold", 0)),
    }


def tune(predictions, make_rule, options, names):
    """Pick the option with the highest final value on the validation weeks;
    ties go to the smaller weekly loss, then to the first option."""
    rows = []
    for option in options:
        weekly, decisions = simulate(predictions, make_rule(*option))
        rows.append({**dict(zip(names, option)), **summarize("", weekly, decisions)})
    table = pd.DataFrame(rows).drop(columns=["strategy", "setting"])
    table = table.sort_values(["final_value", "largest_weekly_loss"],
                              ascending=[False, False], kind="stable").reset_index(drop=True)
    best = tuple(table.loc[0, names])
    return best, table


def main():
    parser = argparse.ArgumentParser(description="Simulate Buy/Sell/Hold trading")
    parser.add_argument("--classifier-dir", default="outputs/classifier_manual")
    parser.add_argument("--regressor-dir", default="outputs/regressor_manual")
    parser.add_argument("--output-dir", default="outputs/trading")
    args = parser.parse_args()
    cls_dir, reg_dir = Path(args.classifier_dir), Path(args.regressor_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    validation = load_predictions(cls_dir / "classifier_oof_predictions.csv",
                                  reg_dir / "regressor_oof_predictions.csv")
    december = load_predictions(cls_dir / "classifier_december_predictions.csv",
                                reg_dir / "regressor_december_predictions.csv")
    print(f"Validation: {validation.week_date.nunique()} weeks, "
          f"December: {december.week_date.nunique()} weeks")

    #1.Tune thresholds on the validation weeks only
    threshold_options = [(t,) for t in THRESHOLDS]
    best_combined, combined_table = tune(validation, combined_rule, threshold_options,
                                         ["threshold"])
    best_regressor, regressor_table = tune(validation, regressor_rule, threshold_options,
                                           ["threshold"])
    prob_options = [(p, t) for p in PROB_LEVELS for t in THRESHOLDS]
    best_prob, prob_table = tune(validation, probability_rule, prob_options,
                                 ["prob_level", "threshold"])

    combined_table.to_csv(out / "tuning_combined.csv", index=False)
    regressor_table.to_csv(out / "tuning_regressor.csv", index=False)
    prob_table.to_csv(out / "tuning_probability.csv", index=False)

    strategies = [
        ("Combined (AI)", combined_rule(*best_combined), f"threshold={best_combined[0]}%"),
        ("Classifier only", classifier_rule, ""),
        ("Regressor only", regressor_rule(*best_regressor), f"threshold={best_regressor[0]}%"),
        ("Buy and hold", buy_and_hold_rule, ""),
        ("Probability (extra)", probability_rule(*best_prob),
         f"P(up)>={best_prob[0]}, threshold={best_prob[1]}%"),
    ]

    #2. Compare strategies on validation weeks, then on December once
    for label, data in [("validation", validation), ("december", december)]:
        rows, values = [], {}
        for name, rule, setting in strategies:
            weekly, decisions = simulate(data, rule)
            rows.append(summarize(name, weekly, decisions, setting))
            values[name] = weekly.set_index("week_date")["portfolio_value"]
            if label == "december":
                slug = name.split(" (")[0].lower().replace(" ", "_")
                decisions.to_csv(out / f"december_decisions_{slug}.csv", index=False)
        results = pd.DataFrame(rows)
        results.to_csv(out / f"{label}_results.csv", index=False)
        pd.DataFrame(values).to_csv(out / f"{label}_weekly_values.csv")
        print(f"\n{label.upper()} RESULTS (start $1,000)")
        print(results.to_string(index=False))

    #3. December portfolio value chart for the report
    december_values = pd.read_csv(out / "december_weekly_values.csv", parse_dates=["week_date"])
    fig, ax = plt.subplots(figsize=(7, 4))
    for name in december_values.columns[1:]:
        ax.plot(december_values["week_date"], december_values[name], marker="o", label=name)
    ax.axhline(1000, color="grey", linestyle="--", linewidth=1)
    ax.set_title("Portfolio value in December 2025")
    ax.set_ylabel("Portfolio value ($)")
    ax.legend(fontsize=8)
    fig.autofmt_xdate()
    fig.savefig(out / "december_portfolio.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("\nOutputs:", out.resolve())


if __name__ == "__main__":
    main()