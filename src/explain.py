"""SHAP explainability: top risk drivers per employee. Run: python -m src.explain"""
import json
import joblib
import numpy as np
import pandas as pd
import shap

from .config import ROOT, load_config
from .data import load_data


def _group_to_original(feature_names: list[str], original_cols: list[str]) -> dict[str, str]:
    """Map transformed names (e.g. 'OverTime_Yes') back to the original column ('OverTime')."""
    mapping = {}
    for f in feature_names:
        if f in original_cols:
            mapping[f] = f
        else:
            # longest original column name that prefixes the one-hot name
            matches = [c for c in original_cols if f.startswith(c + "_")]
            mapping[f] = max(matches, key=len) if matches else f
    return mapping


class Explainer:
    def __init__(self, pipeline, background: pd.DataFrame):
        self.prep = pipeline.named_steps["prep"]
        self.clf = pipeline.named_steps["clf"]
        self.original_cols = list(background.columns)
        bg = self.prep.transform(background)
        self.feature_names = list(bg.columns)
        self.groups = _group_to_original(self.feature_names, self.original_cols)
        if hasattr(self.clf, "coef_"):
            self.explainer = shap.LinearExplainer(self.clf, bg)
        else:
            self.explainer = shap.TreeExplainer(self.clf)

    def shap_values(self, X: pd.DataFrame) -> pd.DataFrame:
        Xt = self.prep.transform(X)
        vals = self.explainer.shap_values(Xt)
        if isinstance(vals, list):  # some versions return one array per class
            vals = vals[1]
        vals = np.asarray(vals)
        if vals.ndim == 3:
            vals = vals[:, :, 1]
        return pd.DataFrame(vals, columns=self.feature_names, index=X.index)

    def top_drivers(self, X: pd.DataFrame, k: int = 3) -> list[list[dict]]:
        """For each row, the k original features with the largest impact on risk."""
        sv = self.shap_values(X)
        # sum one-hot pieces back into their original feature
        grouped = sv.T.groupby(self.groups).sum().T
        out = []
        for idx in X.index:
            row = grouped.loc[idx]
            top = row.reindex(row.abs().sort_values(ascending=False).index)[:k]
            out.append([{
                "feature": f,
                "value": X.loc[idx, f].item() if hasattr(X.loc[idx, f], "item") else X.loc[idx, f],
                "impact": round(float(v), 4),
                "direction": "increases_risk" if v > 0 else "decreases_risk",
            } for f, v in top.items()])
        return out

    def global_importance(self, X: pd.DataFrame) -> pd.Series:
        sv = self.shap_values(X)
        return sv.T.groupby(self.groups).sum().T.abs().mean().sort_values(ascending=False)


def load_explainer() -> tuple["Explainer", pd.DataFrame, pd.Series]:
    cfg = load_config()
    X, y = load_data(cfg)
    pipe = joblib.load(ROOT / "models" / "explain_model.joblib")
    return Explainer(pipe, X), X, y


def main():
    ex, X, y = load_explainer()
    imp = ex.global_importance(X)
    print("Top 10 overall drivers of attrition (mean |SHAP|):")
    print(imp.head(10).round(3).to_string())

    sample = X.iloc[:5]
    drivers = ex.top_drivers(sample, k=3)
    report = [{"employee_index": int(i), "actual_left": int(y.loc[i]), "top_drivers": d}
              for i, d in zip(sample.index, drivers)]
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "sample_explanations.json").write_text(json.dumps(report, indent=2, default=str))
    imp.head(15).to_csv(ROOT / "reports" / "global_importance.csv", header=["mean_abs_shap"])
    print("\nExample (employee 0):")
    print(json.dumps(report[0], indent=2, default=str))


if __name__ == "__main__":
    main()
