"""Run: streamlit run app/streamlit_app.py   (from the project root)"""
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from src.agents.context import Context
from src.agents.orchestrator import analyze_employee, analyze_team, build_graph
from src.roi import rank_interventions, sensitivity

st.set_page_config(page_title="Attrition Risk & Retention ROI", layout="wide")


@st.cache_resource
def load():
    ctx = Context()
    return ctx, build_graph(ctx)


@st.cache_data(show_spinner="Scoring all employees...")
def team_table(n):
    return analyze_team(ctx, X, top_n=n)


ctx, graph = load()
X = ctx.X

st.title("Employee Attrition Risk & Retention ROI")
st.caption("Demo on the IBM HR dataset (synthetic). Costs and success rates are "
           "illustrative assumptions, not measured effects.")

# ---- sidebar: assumptions you can change live ----
st.sidebar.header("Assumptions")
mult = st.sidebar.slider("Replacement cost (x annual salary)", 0.5, 2.0,
                         float(ctx.cfg["business"]["replacement_cost_multiplier"]), 0.1)
success_scale = st.sidebar.slider("Intervention effectiveness (x assumed)", 0.25, 2.0, 1.0, 0.25)
cfg = copy.deepcopy(ctx.cfg)
cfg["business"]["replacement_cost_multiplier"] = mult
for spec in cfg["interventions"].values():
    spec["success_rate"] = min(1.0, spec["success_rate"] * success_scale)

page = st.sidebar.radio("View", ["Employee", "Team dashboard"])

# ================= Employee page =================
if page == "Employee":
    emp = st.selectbox("Choose employee (row number)", list(X.index), index=0)
    row = X.loc[[emp]]
    report = analyze_employee(graph, row)
    candidates = [r["intervention"] for r in report["roi_table"]]
    income = float(row["MonthlyIncome"].iloc[0])
    roi = pd.DataFrame([vars(r) for r in rank_interventions(report["p_leave"], income, cfg, candidates)])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Chance of leaving", f"{report['p_leave']:.0%}")
    c2.metric("Risk level", report["risk_level"].upper())
    c3.metric("Monthly income", f"{income:,.0f}")
    c4.metric("Actually left? (dataset)", "Yes" if ctx.y.loc[emp] == 1 else "No")

    left, right = st.columns(2)
    with left:
        st.subheader("Why is the risk this high?")
        for t in report["why"]:
            st.write("•", t)
        st.dataframe(pd.DataFrame(report["drivers"]), hide_index=True, width="stretch")
    with right:
        st.subheader("What should we do? (ROI per action)")
        st.dataframe(roi, hide_index=True, width="stretch")
        best = roi[roi["net_benefit"] > 0].head(1)
        if report["risk_level"] == "low":
            st.info("Risk is low: no action needed.")
        elif len(best):
            b = best.iloc[0]
            st.success(f"Recommended: **{b['intervention']}**  |  cost {b['cost']:,.0f}  |  "
                       f"expected savings {b['expected_savings']:,.0f}  |  ROI {b['roi']:.0%}")
        else:
            st.warning("No action has a positive ROI under the current assumptions.")

    if len(roi):
        st.subheader("Sensitivity: how does ROI change if my assumptions are wrong?")
        top = roi.iloc[0]["intervention"]
        grid = pd.DataFrame(sensitivity(report["p_leave"], income, top, ctx.cfg))
        st.caption(f"Action: {top}")
        st.dataframe(grid.pivot(index="replacement_multiplier", columns="success_scale", values="roi")
                     .style.format("{:.0%}"), width="stretch")

# ================= Team page =================
else:
    n = st.slider("Show top N highest-risk employees", 5, 50, 15)
    df = team_table(n)
    c1, c2, c3 = st.columns(3)
    c1.metric("High-risk employees shown", int((df["risk_level"] == "high").sum()))
    c2.metric("Avg chance of leaving", f"{df['p_leave'].mean():.0%}")
    c3.metric("Total expected net benefit (default assumptions)", f"{df['net_benefit'].sum():,.0f}")
    st.dataframe(df, hide_index=True, width="stretch")
    st.bar_chart(df.set_index("employee")["p_leave"])
    st.caption("Team figures use the default assumptions in config.yaml; "
               "use the Employee page to explore the sliders.")
