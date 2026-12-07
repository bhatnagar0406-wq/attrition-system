"""Train and compare baseline models. Run: python -m src.train"""
import json
import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from .config import ROOT, load_config
from .data import load_data
from .features import build_preprocessor


def evaluate(y_true, proba, threshold=0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "pr_auc": round(average_precision_score(y_true, proba), 4),
        "roc_auc": round(roc_auc_score(y_true, proba), 4),
        "recall": round(recall_score(y_true, pred), 4),
        "precision": round(precision_score(y_true, pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, pred), 4),
    }


def best_f1_threshold(y_true, proba) -> float:
    """Pick threshold on out-of-fold predictions (never on the test set)."""
    grid = np.linspace(0.05, 0.95, 91)
    return float(grid[np.argmax([f1_score(y_true, proba >= t) for t in grid])])


def get_models(pos_weight: float, seed: int) -> dict:
    return {
        "logreg": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, class_weight="balanced",
            random_state=seed, n_jobs=-1),
        "xgboost": XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=pos_weight,
            eval_metric="logloss", random_state=seed),
    }


def main():
    cfg = load_config()
    seed, folds = cfg["model"]["random_state"], cfg["model"]["cv_folds"]
    X, y = load_data(cfg)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=cfg["model"]["test_size"], stratify=y, random_state=seed)
    pos_weight = (y_tr == 0).sum() / (y_tr == 1).sum()
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)

    results, fitted = {}, {}
    for name, clf in get_models(pos_weight, seed).items():
        pipe = Pipeline([("prep", build_preprocessor(X_tr)), ("clf", clf)])
        oof = cross_val_predict(pipe, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
        thr = best_f1_threshold(y_tr, oof)
        pipe.fit(X_tr, y_tr)
        test_proba = pipe.predict_proba(X_te)[:, 1]
        results[name] = {"cv_pr_auc": round(average_precision_score(y_tr, oof), 4),
                         "threshold": round(thr, 2),
                         "test": evaluate(y_te, test_proba, thr)}
        fitted[name] = pipe
        print(f"{name:14s} {results[name]}")

    # Pick the best model by CV PR-AUC, then calibrate probabilities (ROI needs them)
    best = max(results, key=lambda k: results[k]["cv_pr_auc"])
    calibrated = CalibratedClassifierCV(
        Pipeline([("prep", build_preprocessor(X_tr)),
                  ("clf", get_models(pos_weight, seed)[best])]),
        method="sigmoid", cv=cv)  # smooth; isotonic gave exact 0/1 on small data
    # Threshold must be tuned on the calibrated model's own out-of-fold probabilities
    cal_oof = cross_val_predict(calibrated, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    cal_thr = best_f1_threshold(y_tr, cal_oof)
    calibrated.fit(X_tr, y_tr)
    cal_proba = calibrated.predict_proba(X_te)[:, 1]
    results["best_model"] = best
    results["calibrated_threshold"] = round(cal_thr, 2)
    results["best_calibrated_test"] = evaluate(y_te, cal_proba, cal_thr)
    print("best:", best, results["best_calibrated_test"])

    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(calibrated, ROOT / "models" / "risk_model.joblib")
    joblib.dump(fitted[best], ROOT / "models" / "explain_model.joblib")  # uncalibrated, for SHAP
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "baseline_results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
