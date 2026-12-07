from typing import TypedDict
import pandas as pd


class AgentState(TypedDict, total=False):
    employee: pd.DataFrame      # one-row DataFrame (raw features)
    p_leave: float              # Risk Agent
    risk_level: str
    drivers: list[dict]         # Explainer Agent
    driver_text: list[str]
    candidates: list[str]       # Intervention Agent
    roi_table: list[dict]       # ROI Agent
    report: dict                # Orchestrator
