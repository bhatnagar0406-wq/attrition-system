from .state import AgentState


def risk_agent(state: AgentState, ctx) -> dict:
    """Job: employee record -> probability of leaving + risk level."""
    p = float(ctx.risk_model.predict_proba(state["employee"])[0, 1])
    bands = ctx.cfg["risk_bands"]
    level = "high" if p >= bands["high"] else "medium" if p >= bands["medium"] else "low"
    return {"p_leave": round(p, 4), "risk_level": level}
