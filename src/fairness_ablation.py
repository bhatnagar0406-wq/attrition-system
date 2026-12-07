"""Does removing protected attributes (Gender, Age, MaritalStatus) hurt accuracy or change group gaps?
Run: python -m src.fairness_ablation"""
import json
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

from .config import ROOT, load_config
from .data import load_data
from .features import build_preprocessor
from .fairness import GROUPS, group_metrics
from .train import best_f1_threshold

PROTECTED = ["Gender", "Age", "MaritalStatus"]


def fit_eval(X_tr, X_te, y_tr, y_te, cols, cfg):
    seed = cfg["model"]["random_state"]
    cv = StratifiedKFold(cfg["model"]["cv_folds"], shuffle=True, random_state=seed)
    model = CalibratedClassifierCV(
        Pipeline([("prep", build_preprocessor(X_tr[cols])),
                  ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
        method="sigmoid", cv=cv)
    oof = cross_val_predict(model, X_tr[cols], y_tr, cv=cv, method="predict_proba")[:, 1]
    thr = best_f1_threshold(y_tr, oof)
    model.fit(X_tr[cols], y_tr)
    p = model.predict_proba(X_te[cols])[:, 1]
    fl = (p >= thr).astype(int)
    perf = {"pr_auc": round(average_precision_score(y_te, p), 3), "roc_auc": round(roc_auc_score(y_te, p), 3),
            "recall": round(recall_score(y_te, fl), 3), "precision": round(precision_score(y_te, fl), 3),
            "f1": round(f1_score(y_te, fl), 3)}
    gaps = {}
    for name, fn in GROUPS.items():
        t = group_metrics(X_te, y_te, fl, fn(X_te))
        t = t[t["n"] >= 30]
        gaps[name] = {"flag_rate_ratio": round(t["flagged_rate"].min() / max(t["flagged_rate"].max(), 1e-9), 2),
                      "recall_gap": round(t["recall_TPR"].max() - t["recall_TPR"].min(), 3)}
    return perf, gaps


def main():
    cfg = load_config()
    X, y = load_data(cfg)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=cfg["model"]["test_size"], stratify=y, random_state=cfg["model"]["random_state"])
    all_cols = list(X.columns)
    reduced = [c for c in all_cols if c not in PROTECTED]
    res = {}
    for label, cols in [("with_protected", all_cols), ("without_protected", reduced)]:
        perf, gaps = fit_eval(X_tr, X_te, y_tr, y_te, cols, cfg)
        res[label] = {"performance": perf, "gaps": gaps}
        print(f"\n--- {label} ---\nperformance: {perf}")
        for k, v in gaps.items():
            print(f"  {k:14s} {v}")
    (ROOT / "reports" / "fairness_ablation.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
