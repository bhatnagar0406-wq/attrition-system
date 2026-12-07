"""Orchestrator: wires the agents into a graph and builds the HR report.
Run: python -m src.agents.orchestrator --employee 0"""
import argparse
import json
from functools import partial

import pandas as pd
from langgraph.graph import StateGraph, START, END

from .context import Context
from .explainer_agent import explainer_agent
from .intervention_agent import intervention_agent
from .risk_agent import risk_agent
from .roi_agent import roi_agent
from .state import AgentState


def build_report_node(state: AgentState, ctx) -> dict:
    best = next((r for r in state["roi_table"] if r["net_benefit"] > 0), None)
    if state["risk_level"] == "low":
        rec = "No action needed: risk is low."
    elif best:
        rec = (f"Recommend '{best['intervention']}': cost {best['cost']:,.0f}, "
               f"expected savings {best['expected_savings']:,.0f}, ROI {best['roi']:.0%}.")
    else:
        rec = "No intervention has a positive expected ROI under current assumptions."
    return {"report": {
        "p_leave": state["p_leave"], "risk_level": state["risk_level"],
        "why": state["driver_text"], "drivers": state["drivers"],
        "roi_table": state["roi_table"], "recommendation": rec}}


def build_graph(ctx: Context):
    g = StateGraph(AgentState)
    g.add_node("risk", partial(risk_agent, ctx=ctx))
    g.add_node("explain", partial(explainer_agent, ctx=ctx))
    g.add_node("intervene", partial(intervention_agent, ctx=ctx))
    g.add_node("roi", partial(roi_agent, ctx=ctx))
    g.add_node("report", partial(build_report_node, ctx=ctx))
    g.add_edge(START, "risk")
    g.add_edge("risk", "explain")
    g.add_edge("explain", "intervene")
    g.add_edge("intervene", "roi")
    g.add_edge("roi", "report")
    g.add_edge("report", END)
    return g.compile()


def analyze_employee(graph, employee_row: pd.DataFrame) -> dict:
    return graph.invoke({"employee": employee_row})["report"]


def analyze_team(ctx: Context, X: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Batch version: score everyone at once, explain only the top_n riskiest (fast)."""
    from ..roi import rank_interventions
    p = pd.Series(ctx.risk_model.predict_proba(X)[:, 1], index=X.index)
    top_idx = p.sort_values(ascending=False).head(top_n).index
    drivers = ctx.explainer.top_drivers(X.loc[top_idx], k=3)
    bands = ctx.cfg["risk_bands"]
    mapping = ctx.cfg["driver_to_interventions"]
    rows = []
    for i, ds in zip(top_idx, drivers):
        cands = []
        for d in ds:
            if d["direction"] == "increases_risk":
                cands += [c for c in mapping.get(d["feature"], []) if c not in cands]
        ranked = rank_interventions(float(p[i]), float(X.loc[i, "MonthlyIncome"]),
                                    ctx.cfg, cands or None)
        best = next((r for r in ranked if r.net_benefit > 0), None)
        level = "high" if p[i] >= bands["high"] else "medium" if p[i] >= bands["medium"] else "low"
        rows.append({"employee": i, "p_leave": round(float(p[i]), 4), "risk_level": level,
                     "top_driver": ds[0]["feature"],
                     "best_action": best.intervention if best else None,
                     "net_benefit": best.net_benefit if best else 0.0})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--employee", type=int, default=0)
    args = ap.parse_args()
    ctx = Context()
    graph = build_graph(ctx)
    report = analyze_employee(graph, ctx.X.loc[[args.employee]])
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
