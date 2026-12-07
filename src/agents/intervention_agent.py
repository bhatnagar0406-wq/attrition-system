from .state import AgentState


def intervention_agent(state: AgentState, ctx) -> dict:
    """Job: risk drivers -> list of candidate interventions that address them.
    Only drivers that INCREASE risk are used. Falls back to all interventions."""
    mapping = ctx.cfg["driver_to_interventions"]
    cands: list[str] = []
    for d in state["drivers"]:
        if d["direction"] == "increases_risk":
            for name in mapping.get(d["feature"], []):
                if name not in cands:
                    cands.append(name)
    return {"candidates": cands or list(ctx.cfg["interventions"])}
