"""Group 90: entropy-based decision tree implemented from scratch.

Run from the project root:
    python src/train_classifier_from_scratch.py --input data/processed/merged_dataset.csv

Tree learning (entropy, information gain, thresholds, recursion, leaf probabilities)
is implemented in manual_decision_tree.py using NumPy. Scikit-learn is used for evaluation metrics and ParameterGrid,
NOT for training a DecisionTreeClassifier.
"""

import argparse
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # Save figures without opening a GUI window.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import ParameterGrid

FEATURES = [
    "burger", "pizza", "mexican", "coffee", "chicken",
    "prev_week_return_pct", "avg_4week_return_pct",
    "prev_week_volatility", "relative_volume", "prev_sp500_return_pct",
    "eps", "revenue_growth_pct", "net_profit_margin_pct",
    "capex_ratio_pct", "unemployment_rate_pct", "pce_mom_growth_pct",
]
TARGET = "surge_dip"


from manual_decision_tree import ManualDecisionTreeClassifier


def week_splits(train, n_splits=5, val_weeks=5):
    """Expanding windows: all tickers in the same week stay in one fold."""
    weeks = np.array(sorted(train["week_date"].unique()))
    first_val = len(weeks) - n_splits * val_weeks
    if first_val < 1:
        raise ValueError("Not enough training weeks for requested folds")
    for fold in range(n_splits):
        start = first_val + fold * val_weeks
        end = start + val_weeks
        tr_idx = np.flatnonzero(train["week_date"].isin(weeks[:start]).to_numpy())
        va_idx = np.flatnonzero(train["week_date"].isin(weeks[start:end]).to_numpy())
        yield fold + 1, tr_idx, va_idx


def draw_tree(tree, filename, max_draw_depth=4):
    """Draw a compact illustration; collapse nodes deeper than max_draw_depth."""
    entries, edges = [], []
    def walk(node, depth, xmin, xmax, parent=None):
        x = (xmin + xmax) / 2
        index = len(entries)
        entries.append((x, depth, node, depth >= max_draw_depth and not node.is_leaf))
        if parent is not None:
            edges.append((parent, index))
        if not node.is_leaf and depth < max_draw_depth:
            walk(node.left, depth + 1, xmin, x, index)
            walk(node.right, depth + 1, x, xmax, index)
    walk(tree.root_, 0, 0, 1)
    deepest = max(e[1] for e in entries)
    fig, ax = plt.subplots(figsize=(21, max(5, 2.5 * (deepest + 1))))
    for parent, child in edges:
        px, py = entries[parent][:2]
        cx, cy = entries[child][:2]
        ax.plot([px, cx], [-py, -cy], color="#718096", linewidth=1.5, zorder=1)
    for x, depth, node, truncated in entries:
        label = (f"{tree.feature_names_[node.feature_index]} <= {node.threshold:.3g}"
                 if not node.is_leaf and not truncated else
                 "More splits..." if truncated else "Leaf")
        label += f"\nSamples: {node.samples} | Up: {node.up_count}"
        label += f"\nEntropy: {node.entropy:.3f} | P(Up): {node.prob_up:.2f}"
        ax.text(x, -depth, label, ha="center", va="center", fontsize=7,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#e3efff" if node.prob_up > .5 else "#fff0dc",
                          edgecolor="#64748b"), zorder=2)
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-deepest - .35, .35)
    ax.axis("off")
    ax.set_title("Manual Entropy-Based Decision Tree (training data only)")
    fig.savefig(filename, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train a manually implemented decision tree classifier")
    parser.add_argument("--input", default="data/processed/merged_dataset.csv")
    parser.add_argument("--test-input", default="data/processed/december_test_data.csv")
    parser.add_argument("--output-dir", default="outputs/classifier_manual")
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.input, parse_dates=["week_date"])
    # December rows live in a separate file that mixes date formats
    test_df = pd.read_csv(args.test_input)
    test_df["week_date"] = test_df["week_date"].map(pd.Timestamp)
    test_df = test_df[(test_df["week_date"] >= "2025-12-01") & (test_df["week_date"] < "2026-01-01")]
    df = pd.concat([df[df["week_date"] < "2025-12-01"], test_df], ignore_index=True)
    required = ["ticker", "week_date", TARGET] + FEATURES
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if df.duplicated(["ticker", "week_date"]).any():
        raise ValueError("Duplicate (ticker, week_date) records")
    if df[required].isna().any().any():
        raise ValueError("Missing input values or labels")
    if not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError("surge_dip labels must be 0/1")
    df = df.sort_values(["week_date", "ticker"]).reset_index(drop=True)
    train = df[df["week_date"] < "2025-12-01"].reset_index(drop=True)
    december = df[(df["week_date"] >= "2025-12-01") & (df["week_date"] < "2026-01-01")].copy()
    X, y = train[FEATURES], train[TARGET]
    folds = list(week_splits(train))
    search_space = ParameterGrid({
        "max_depth": [2, 3, 4, 5, None],
        "min_samples_leaf": [5, 10, 20],
        "min_samples_split": [10, 20],
    })
    print(f"Train: {len(train)} rows / {train.week_date.nunique()} weeks")
    print(f"December held out: {len(december)} rows")

    # Choose tree complexity using validation performance on later weeks.
    records = []
    for params in search_space:
        fold_metrics = []
        for _, tr_idx, va_idx in folds:
            model = ManualDecisionTreeClassifier(**params).fit(X.iloc[tr_idx], y.iloc[tr_idx])
            pred = model.predict(X.iloc[va_idx])
            fold_metrics.append((
                accuracy_score(y.iloc[va_idx], pred),
                precision_score(y.iloc[va_idx], pred, zero_division=0),
                recall_score(y.iloc[va_idx], pred, zero_division=0),
            ))
        records.append({
            **params,
            "max_depth": str(params["max_depth"]),
            "mean_accuracy": float(np.mean([m[0] for m in fold_metrics])),
            "mean_precision": float(np.mean([m[1] for m in fold_metrics])),
            "mean_recall": float(np.mean([m[2] for m in fold_metrics])),
        })
    results = pd.DataFrame(records).sort_values(
        ["mean_accuracy", "mean_precision", "mean_recall"],
        ascending=[False, False, False], kind="stable").reset_index(drop=True)
    results.to_csv(out / "classifier_cv_results.csv", index=False)
    best = results.iloc[0]
    best_params = {
        "max_depth": None if best.max_depth == "None" else int(best.max_depth),
        "min_samples_leaf": int(best.min_samples_leaf),
        "min_samples_split": int(best.min_samples_split),
    }

    # Collect validation predictions made by models trained on earlier weeks.
    oof = []
    for fold, tr_idx, va_idx in folds:
        model = ManualDecisionTreeClassifier(**best_params).fit(X.iloc[tr_idx], y.iloc[tr_idx])
        current = train.iloc[va_idx][["ticker", "week_date", TARGET]].copy()
        current["cv_fold"] = fold
        current["predicted_surge_dip"] = model.predict(X.iloc[va_idx])
        current["prob_up"] = model.predict_proba(X.iloc[va_idx])[:, 1]
        oof.append(current)
    oof_df = pd.concat(oof, ignore_index=True)
    oof_df.to_csv(out / "classifier_oof_predictions.csv", index=False)

    # Fit on all Jan-Nov rows once tuning is complete; never use December labels.
    final_model = ManualDecisionTreeClassifier(**best_params).fit(X, y)
    joblib.dump(final_model, out / "decision_tree_classifier.joblib")
    draw_tree(final_model, out / "classifier_tree_entropy.png")
    pd.DataFrame({"feature": FEATURES, "importance": final_model.feature_importances_}).sort_values(
        "importance", ascending=False).to_csv(out / "classifier_feature_importance.csv", index=False)

    # Export unseen December predictions without using December outcomes.
    if len(december):
        dec_output = december[["ticker", "week_date"]].copy()
        dec_output["predicted_surge_dip"] = final_model.predict(december[FEATURES])
        dec_output["prob_up"] = final_model.predict_proba(december[FEATURES])[:, 1]
        dec_output.to_csv(out / "classifier_december_predictions.csv", index=False)

    cm = confusion_matrix(oof_df[TARGET], oof_df.predicted_surge_dip, labels=[0, 1])
    summary = (
        "Manual entropy-based Decision Tree Classifier\n"
        "Best split: maximum weighted information gain\n"
        f"Jan-Nov training rows: {len(train)}\n"
        f"December held-out rows: {len(december)}\n"
        f"Best params: {best_params}\n"
        f"Mean CV accuracy: {best.mean_accuracy:.4f}\n"
        f"Mean CV precision: {best.mean_precision:.4f}\n"
        f"Mean CV recall: {best.mean_recall:.4f}\n"
        f"Pooled OOF accuracy: {accuracy_score(oof_df[TARGET], oof_df.predicted_surge_dip):.4f}\n"
        f"Confusion matrix [[TN, FP], [FN, TP]]: {cm.tolist()}\n"
        "December labels were not used in fitting or tuning.\n"
    )
    (out / "classifier_summary.txt").write_text(summary, encoding="utf-8")
    print(summary)
    print("Outputs:", out.resolve())


if __name__ == "__main__":
    main()
