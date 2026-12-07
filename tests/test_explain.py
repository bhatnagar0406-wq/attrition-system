import pytest
from pathlib import Path
from src.config import ROOT

pytestmark = pytest.mark.skipif(
    not (ROOT / "models" / "explain_model.joblib").exists(),
    reason="run `python -m src.train` first")


def test_top_drivers_shape_and_fields():
    from src.explain import load_explainer
    ex, X, _ = load_explainer()
    out = ex.top_drivers(X.iloc[:10], k=3)
    assert len(out) == 10
    for drivers in out:
        assert len(drivers) == 3
        assert {"feature", "value", "impact", "direction"} <= set(drivers[0])
        assert all(d["feature"] in X.columns for d in drivers)  # grouped back to real columns


def test_drivers_sorted_by_absolute_impact():
    from src.explain import load_explainer
    ex, X, _ = load_explainer()
    d = ex.top_drivers(X.iloc[:1], k=5)[0]
    impacts = [abs(x["impact"]) for x in d]
    assert impacts == sorted(impacts, reverse=True)
