from dataclasses import asdict
from ..roi import rank_interventions
from .state import AgentState


def roi_agent(state: AgentState, ctx) -> dict:
    """Job: candidates + risk + salary -> ROI table (plain math, no LLM)."""
    income = float(state["employee"]["MonthlyIncome"].iloc[0])
    ranked = rank_interventions(state["p_leave"], income, ctx.cfg, state["candidates"])
    return {"roi_table": [asdict(r) for r in ranked]}
