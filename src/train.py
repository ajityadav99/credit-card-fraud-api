"""Train, compare and save a credit card fraud model with a cost-based alert threshold.

Run:  python -m src.train   (downloads the data first if needed)

The split follows time: train on the earliest 60% of transactions, choose the model and
threshold on the next 20%, and report on the final 20%, which is used once.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.costs import REVIEW_COST, best_threshold, cost_curve, total_cost
from src.download_data import main as download

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "model.joblib"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
SEED = 42
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"


def style(ax, grid_axis="y") -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK_2)
    ax.tick_params(colors=INK_2)
    ax.title.set_color(INK)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=150)
    plt.close(fig)


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(download())
    # Exact duplicates could land on both sides of a split, so keep one copy
    df = df.drop_duplicates().sort_values("Time", kind="stable").reset_index(drop=True)
    a, b = int(len(df) * 0.6), int(len(df) * 0.8)
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


def candidate_models() -> dict[str, Pipeline]:
    def prep():
        return ColumnTransformer(
            [("log_amount", FunctionTransformer(np.log1p, feature_names_out="one-to-one"), ["Amount"])],
            remainder="passthrough")
    return {
        "logistic_regression": Pipeline([
            ("prep", prep()), ("scale", StandardScaler()),
            ("clf", LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000))]),
        "random_forest": Pipeline([
            ("prep", prep()),
            ("clf", RandomForestClassifier(n_estimators=200, max_samples=0.5, min_samples_leaf=2,
                                           n_jobs=-1, random_state=SEED))]),
        "hist_gradient_boosting": Pipeline([
            ("prep", prep()),
            ("clf", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_leaf_nodes=15,
                                                   min_samples_leaf=50, l2_regularization=10.0,
                                                   early_stopping=False, random_state=SEED))]),
    }


def bootstrap_ci(y, score, n: int = 300) -> list[float]:
    """95% interval for average precision; resamples fraud and legitimate rows separately."""
    rng = np.random.default_rng(SEED)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    vals = []
    for _ in range(n):
        i = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        vals.append(average_precision_score(y[i], score[i]))
    return [round(float(v), 3) for v in np.quantile(vals, [0.025, 0.975])]


def decision_metrics(y, score, amount, threshold: float) -> dict:
    flag = score >= threshold
    tp = int((flag & (y == 1)).sum())
    return {"threshold": round(float(threshold), 4), "alerts": int(flag.sum()), "fraud_caught": tp,
            "fraud_missed": int((y == 1).sum()) - tp, "false_alarms": int(flag.sum()) - tp,
            "precision": round(tp / max(int(flag.sum()), 1), 3),
            "recall": round(tp / int((y == 1).sum()), 3),
            "cost_eur": round(total_cost(y, flag, amount))}


def main() -> dict:
    train, val, test = load_splits()
    for name, d in [("train", train), ("validation", val), ("test", test)]:
        print(f"{name:11s} {len(d):7,} rows  {d.Class.sum():3d} fraud")

    results, fitted = {}, {}
    for name, model in candidate_models().items():
        start = time.perf_counter()
        fitted[name] = model.fit(train[FEATURES], train.Class)
        s = model.predict_proba(val[FEATURES])[:, 1]
        results[name] = {"average_precision": round(float(average_precision_score(val.Class, s)), 4),
                         "roc_auc": round(float(roc_auc_score(val.Class, s)), 4)}
        print(f"{name:24s} {results[name]}  {time.perf_counter() - start:.0f}s")

    best_name = max(results, key=lambda n: results[n]["average_precision"])
    best = fitted[best_name]
    val_score = best.predict_proba(val[FEATURES])[:, 1]
    threshold = best_threshold(val.Class, val_score, val.Amount)

    y, amount = test.Class.to_numpy(), test.Amount.to_numpy()
    score = best.predict_proba(test[FEATURES])[:, 1]
    metrics = {
        "selected_model": best_name, "review_cost_eur": REVIEW_COST, "validation": results,
        "rows": {"train": len(train), "validation": len(val), "test": len(test)},
        "fraud": {"train": int(train.Class.sum()), "validation": int(val.Class.sum()), "test": int(y.sum())},
        "test": {"average_precision": round(float(average_precision_score(y, score)), 4),
                 "average_precision_ci95": bootstrap_ci(y, score),
                 "roc_auc": round(float(roc_auc_score(y, score)), 4),
                 "cost_threshold": decision_metrics(y, score, amount, threshold),
                 "default_threshold": decision_metrics(y, score, amount, 0.5),
                 "cost_if_no_model_eur": round(float(amount[y == 1].sum()))},
    }
    print(json.dumps(metrics["test"], indent=1))

    FIGURES.mkdir(parents=True, exist_ok=True)
    prec, rec, _ = precision_recall_curve(y, score)
    chosen = metrics["test"]["cost_threshold"]
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.plot(rec, prec, color=BLUE, lw=2)
    ax.plot(chosen["recall"], chosen["precision"], "o", color=ORANGE, ms=9, mec="white", mew=2)
    ax.annotate("chosen threshold", (chosen["recall"], chosen["precision"]), xytext=(-10, -14),
                textcoords="offset points", ha="right", fontsize=8, color=INK)
    ax.set(xlim=(0, 1.02), ylim=(0, 1.05), xlabel="Recall (share of fraud caught)",
           ylabel="Precision (share of alerts that are fraud)", title="Precision-recall curve, test period")
    style(ax, "both")
    save(fig, "precision_recall.png")

    t, c = cost_curve(val.Class, val_score, val.Amount)
    keep = np.isfinite(t) & (t > 1e-4)
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.plot(t[keep], c[keep], color=BLUE, lw=2)
    ax.axvline(threshold, color=INK_2, ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_ylim(0, val.Amount[val.Class == 1].sum() * 1.5)
    ax.text(threshold, ax.get_ylim()[1] * 0.93, f" chosen: {threshold:.3f}", fontsize=8, color=INK)
    ax.set(xlabel="Alert threshold (log scale)", ylabel="Total cost (EUR)",
           title="Cost by threshold, validation period")
    style(ax)
    save(fig, "cost_curve.png")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": best, "model_name": best_name, "threshold": threshold,
                 "features": FEATURES, "test_metrics": metrics["test"]}, MODEL_PATH, compress=3)
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    examples = ROOT / "examples"
    examples.mkdir(exist_ok=True)
    flag = score >= threshold
    for name, mask in [("fraud", flag & (y == 1)), ("legitimate", ~flag & (y == 0))]:
        row = test[mask].iloc[0][FEATURES].round(6).to_dict()
        (examples / f"{name}.json").write_text(json.dumps(row, indent=2))
    return metrics


if __name__ == "__main__":
    main()
