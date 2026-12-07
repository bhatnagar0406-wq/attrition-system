"""Fairness check by group. Run: python -m src.fairness
Uses the SAME train/test split as train.py, so the test rows were never seen in training."""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import ROOT, load_config
from .data import load_data

GROUPS = {
    "Gender": lambda d: d["Gender"],
    "AgeGroup": lambda d: pd.cut(d["Age"], [0, 29, 39, 49, 100], labels=["<30", "30-39", "40-49", "50+"]),
    "MaritalStatus": lambda d: d["MaritalStatus"],
}


def group_metrics(X: pd.DataFrame, y: pd.Series, flagged: np.ndarray, groups: pd.Series) -> pd.DataFrame:
    rows = []
    for g in groups.dropna().unique():
        m = (groups == g).values
        yt, fl = y.values[m], flagged[m]
        pos, neg = (yt == 1).sum(), (yt == 0).sum()
        rows.append({
            "group": str(g), "n": int(m.sum()), "actual_leavers": int(pos),
            "flagged_rate": round(fl.mean(), 3),                                  # demographic parity
            "recall_TPR": round(((fl == 1) & (yt == 1)).sum() / pos, 3) if pos else None,   # equal opportunity
            "false_pos_rate": round(((fl == 1) & (yt == 0)).sum() / neg, 3) if neg else None,
        })
    return pd.DataFrame(rows).sort_values("group")


def main():
    cfg = load_config()
    X, y = load_data(cfg)
    _, X_te, _, y_te = train_test_split(
        X, y, test_size=cfg["model"]["test_size"], stratify=y,
        random_state=cfg["model"]["random_state"])
    model = joblib.load(ROOT / "models" / "risk_model.joblib")
    thr = json.loads((ROOT / "reports" / "baseline_results.json").read_text())["calibrated_threshold"]
    flagged = (model.predict_proba(X_te)[:, 1] >= thr).astype(int)

    out, summary = {}, []
    for name, fn in GROUPS.items():
        tbl = group_metrics(X_te, y_te, flagged, fn(X_te))
        out[name] = tbl.to_dict("records")
        print(f"\n=== {name} (threshold {thr}) ===\n{tbl.to_string(index=False)}")
        ok = tbl[tbl["n"] >= 30]  # ignore tiny groups when computing gaps
        summary.append({"attribute": name,
                        "flag_rate_ratio_min/max": round(ok["flagged_rate"].min() / max(ok["flagged_rate"].max(), 1e-9), 2),
                        "recall_gap": round(ok["recall_TPR"].max() - ok["recall_TPR"].min(), 3),
                        "fpr_gap": round(ok["false_pos_rate"].max() - ok["false_pos_rate"].min(), 3)})
    print("\n=== Summary of gaps (groups with n>=30) ===")
    print(pd.DataFrame(summary).to_string(index=False))
    print(f"\nTest set size: {len(y_te)}. Small groups -> gaps are noisy; treat as indicators, not proof.")
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "fairness.json").write_text(json.dumps({"groups": out, "summary": summary}, indent=2, default=str))


if __name__ == "__main__":
    main()
