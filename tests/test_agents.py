import pytest
from src.config import ROOT

pytestmark = pytest.mark.skipif(
    not (ROOT / "models" / "risk_model.joblib").exists(),
    reason="run `python -m src.train` first")


@pytest.fixture(scope="module")
def setup():
    from src.agents.context import Context
    from src.agents.orchestrator import build_graph
    ctx = Context()
    return ctx, build_graph(ctx)


def test_report_has_all_parts(setup):
    from src.agents.orchestrator import analyze_employee
    ctx, g = setup
    r = analyze_employee(g, ctx.X.loc[[0]])
    assert 0 <= r["p_leave"] <= 1
    assert r["risk_level"] in {"low", "medium", "high"}
    assert len(r["drivers"]) == 3 and r["roi_table"] and r["recommendation"]


def test_roi_table_sorted_and_uses_only_candidates(setup):
    from src.agents.orchestrator import analyze_employee
    ctx, g = setup
    r = analyze_employee(g, ctx.X.loc[[0]])
    nets = [x["net_benefit"] for x in r["roi_table"]]
    assert nets == sorted(nets, reverse=True)
    assert all(x["intervention"] in ctx.cfg["interventions"] for x in r["roi_table"])


def test_overtime_driver_leads_to_reduce_overtime(setup):
    from src.agents.intervention_agent import intervention_agent
    ctx, _ = setup
    state = {"drivers": [{"feature": "OverTime", "direction": "increases_risk"}]}
    assert intervention_agent(state, ctx)["candidates"] == ["reduce_overtime"]
