from .state import AgentState

PHRASES = {
    "OverTime": "works overtime",
    "WorkLifeBalance": "has a poor work-life balance rating",
    "NumCompaniesWorked": "has changed employers often",
    "YearsSinceLastPromotion": "has waited a long time since their last promotion",
    "JobSatisfaction": "reports low job satisfaction",
    "EnvironmentSatisfaction": "reports low satisfaction with the work environment",
    "MonthlyIncome": "has a relatively low income",
    "DistanceFromHome": "lives far from work",
    "BusinessTravel": "travels frequently for work",
    "JobLevel": "is at a junior job level",
    "YearsWithCurrManager": "has spent little time with their current manager",
    "TotalWorkingYears": "has a short overall career so far",
    "MaritalStatus": "has a marital status associated with higher turnover in this data",
}


def explainer_agent(state: AgentState, ctx, k: int = 3) -> dict:
    """Job: employee -> top-k drivers (SHAP) + plain-language sentences."""
    drivers = ctx.explainer.top_drivers(state["employee"], k=k)[0]
    text = []
    for d in drivers:
        if d["direction"] == "increases_risk":
            text.append(f"{d['feature']}: this employee {PHRASES.get(d['feature'], 'has a value (' + str(d['value']) + ') that')} "
                        f"{'(raises risk)' if d['feature'] in PHRASES else 'raises risk'}")
        else:
            text.append(f"{d['feature']} = {d['value']} lowers their risk")
    return {"drivers": drivers, "driver_text": text}
