"""Group 90: decision tree regressor implemented from scratch.

Run from the project root:
    python src/trainRegressor.py

Uses the same features, folds and hyperparameter grid as the classifier.
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid

from regressionTree import RegressionTree

features = [
    "burger", "pizza", "mexican", "coffee", "chicken",
    "prev_week_return_pct", "avg_4week_return_pct",
    "prev_week_volatility", "relative_volume", "prev_sp500_return_pct",
    "eps", "revenue_growth_pct", "net_profit_margin_pct",
    "capex_ratio_pct", "unemployment_rate_pct", "pce_mom_growth_pct",
]
target = "weekly_return_pct"


def weekSplits(train, nSplits=5, valWeeks=5):
    # expanding window, same as the classifier: train 1-22 -> val 23-27, ...
    weeks = np.array(sorted(train["week_date"].unique()))
    firstVal = len(weeks) - nSplits * valWeeks
    if firstVal < 1:
        raise ValueError("Not enough training weeks for requested folds")
    for fold in range(nSplits):
        start = firstVal + fold * valWeeks
        end = start + valWeeks
        trIdx = np.flatnonzero(train["week_date"].isin(weeks[:start]).to_numpy())
        vaIdx = np.flatnonzero(train["week_date"].isin(weeks[start:end]).to_numpy())
        yield fold + 1, trIdx, vaIdx


def loadCsv(path):
    df = pd.read_csv(path)
    # the December file mixes date formats, so parse each value on its own
    df["week_date"] = df["week_date"].map(pd.Timestamp)
    required = ["ticker", "week_date", target] + features
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Missing columns in {path}: {missing}")
    if df[required].isna().any().any():
        raise ValueError(f"Missing values in {path}")
    return df


def meanAbsError(actual, predicted):
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(predicted))))


def toTreeParams(params):
    return {"maxDepth": params["max_depth"],
            "minSamplesLeaf": params["min_samples_leaf"],
            "minSamplesSplit": params["min_samples_split"]}


def main():
    parser = argparse.ArgumentParser(description="Train a manually implemented decision tree regressor")
    parser.add_argument("--input", default="data/processed/merged_dataset.csv")
    parser.add_argument("--testInput", default="data/processed/december_test_data.csv")
    parser.add_argument("--outputDir", default="outputs/regressor_manual")
    args = parser.parse_args()
    out = Path(args.outputDir)
    out.mkdir(parents=True, exist_ok=True)

    train = loadCsv(args.input)
    train = train[train["week_date"] < "2025-12-01"]
    train = train.sort_values(["week_date", "ticker"]).reset_index(drop=True)
    december = loadCsv(args.testInput)
    december = december[(december["week_date"] >= "2025-12-01")
                        & (december["week_date"] < "2026-01-01")]
    december = december.sort_values(["week_date", "ticker"]).reset_index(drop=True)
    if train.duplicated(["ticker", "week_date"]).any():
        raise ValueError("Duplicate (ticker, week_date) records")

    X, y = train[features], train[target]
    folds = list(weekSplits(train))
    searchSpace = ParameterGrid({
        "max_depth": [2, 3, 4, 5, None],
        "min_samples_leaf": [5, 10, 20],
        "min_samples_split": [10, 20],
    })
    print(f"Train: {len(train)} rows / {train.week_date.nunique()} weeks")
    print(f"December held out: {len(december)} rows")

    records = []
    for params in searchSpace:
        foldErrors = []
        for _, trIdx, vaIdx in folds:
            model = RegressionTree(**toTreeParams(params)).fit(X.iloc[trIdx], y.iloc[trIdx])
            foldErrors.append(meanAbsError(y.iloc[vaIdx], model.predict(X.iloc[vaIdx])))
        records.append({**params, "max_depth": str(params["max_depth"]),
                        "mean_mae": float(np.mean(foldErrors)),
                        "std_mae": float(np.std(foldErrors))})
    results = pd.DataFrame(records).sort_values("mean_mae", kind="stable").reset_index(drop=True)
    results.to_csv(out / "regressor_cv_results.csv", index=False)
    best = results.iloc[0]
    bestParams = {
        "max_depth": None if best.max_depth == "None" else int(best.max_depth),
        "min_samples_leaf": int(best.min_samples_leaf),
        "min_samples_split": int(best.min_samples_split),
    }

    # out-of-fold predictions, used later to tune the buy/sell threshold
    oof = []
    for fold, trIdx, vaIdx in folds:
        model = RegressionTree(**toTreeParams(bestParams)).fit(X.iloc[trIdx], y.iloc[trIdx])
        current = train.iloc[vaIdx][["ticker", "week_date", target]].copy()
        current["cv_fold"] = fold
        current["predicted_return_pct"] = model.predict(X.iloc[vaIdx])
        oof.append(current)
    oofDf = pd.concat(oof, ignore_index=True)
    oofDf.to_csv(out / "regressor_oof_predictions.csv", index=False)
    oofMae = meanAbsError(oofDf[target], oofDf["predicted_return_pct"])
    oofBaseline = meanAbsError(oofDf[target], np.zeros(len(oofDf)))

    finalModel = RegressionTree(**toTreeParams(bestParams)).fit(X, y, features)
    joblib.dump(finalModel, out / "decision_tree_regressor.joblib")
    (out / "regressor_tree.txt").write_text(finalModel.treeText(), encoding="utf-8")
    pd.DataFrame({"feature": features, "importance": finalModel.featureImportance}).sort_values(
        "importance", ascending=False).to_csv(out / "regressor_feature_importance.csv", index=False)

    decText = "No December rows found\n"
    if len(december):
        decPred = finalModel.predict(december[features])
        decOutput = december[["ticker", "week_date", target]].copy()
        decOutput["predicted_return_pct"] = decPred
        decOutput["leaf_std"] = finalModel.predictStd(december[features])
        decOutput.to_csv(out / "regressor_december_predictions.csv", index=False)
        decMae = meanAbsError(december[target], decPred)
        decBaseline = meanAbsError(december[target], np.zeros(len(december)))
        decDirection = float(np.mean((decPred > 0) == (december[target] > 0)))
        decText = (f"December MAE: {decMae:.4f}\n"
                   f"December baseline MAE (always 0%): {decBaseline:.4f}\n"
                   f"December direction accuracy: {decDirection:.4f}\n")

    summary = (
        "Manual variance-based Decision Tree Regressor\n"
        "Best split: maximum weighted variance reduction\n"
        f"Jan-Nov training rows: {len(train)}\n"
        f"December held-out rows: {len(december)}\n"
        f"Best params: {bestParams}\n"
        f"Mean CV MAE: {best.mean_mae:.4f}\n"
        f"Pooled OOF MAE: {oofMae:.4f} (baseline always 0%: {oofBaseline:.4f})\n"
        + decText +
        "December targets were not used in fitting or tuning.\n"
    )
    (out / "regressor_summary.txt").write_text(summary, encoding="utf-8")
    print(summary)
    print("Tree:")
    print(finalModel.treeText())
    print("Outputs:", out.resolve())


if __name__ == "__main__":
    main()