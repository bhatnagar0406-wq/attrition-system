"""Retention ROI logic. Pure functions, no LLM, fully testable."""
from dataclasses import dataclass


@dataclass
class ROIResult:
    intervention: str
    cost: float
    expected_savings: float
    net_benefit: float
    roi: float  # (savings - cost) / cost


def replacement_cost(monthly_income: float, cfg: dict) -> float:
    annual = monthly_income * cfg["business"]["months_per_year"]
    return annual * cfg["business"]["replacement_cost_multiplier"]


def intervention_roi(p_leave: float, monthly_income: float, name: str, cfg: dict) -> ROIResult:
    """Expected savings = P(leave) x replacement cost x success_rate.
    success_rate is the assumed *relative* reduction in leaving probability."""
    spec = cfg["interventions"][name]
    annual = monthly_income * cfg["business"]["months_per_year"]
    cost = annual * spec["cost_pct_salary"]
    savings = p_leave * replacement_cost(monthly_income, cfg) * spec["success_rate"]
    net = savings - cost
    return ROIResult(name, round(cost, 2), round(savings, 2), round(net, 2),
                     round(net / cost, 3) if cost else float("inf"))


def rank_interventions(p_leave: float, monthly_income: float, cfg: dict,
                       candidates: list[str] | None = None) -> list[ROIResult]:
    names = candidates or list(cfg["interventions"])
    results = [intervention_roi(p_leave, monthly_income, n, cfg) for n in names]
    return sorted(results, key=lambda r: r.net_benefit, reverse=True)


def sensitivity(p_leave: float, monthly_income: float, name: str, cfg: dict,
                multipliers=(0.5, 1.0, 1.5, 2.0), success_scales=(0.5, 1.0, 1.5)) -> list[dict]:
    """ROI grid over replacement-cost multiplier x intervention success-rate scale."""
    import copy
    rows = []
    for m in multipliers:
        for s in success_scales:
            c = copy.deepcopy(cfg)
            c["business"]["replacement_cost_multiplier"] = m
            c["interventions"][name]["success_rate"] *= s
            r = intervention_roi(p_leave, monthly_income, name, c)
            rows.append({"replacement_multiplier": m, "success_scale": s, "roi": r.roi})
    return rows
