import copy
import pytest
from src.config import load_config
from src.roi import intervention_roi, rank_interventions, sensitivity, replacement_cost

CFG = load_config()


def test_replacement_cost_is_annual_salary_times_multiplier():
    assert replacement_cost(5000, CFG) == 5000 * 12 * CFG["business"]["replacement_cost_multiplier"]


def test_known_value():
    cfg = copy.deepcopy(CFG)
    cfg["business"]["replacement_cost_multiplier"] = 1.0
    cfg["interventions"]["x"] = {"cost_pct_salary": 0.10, "success_rate": 0.5}
    r = intervention_roi(0.4, 5000, "x", cfg)  # annual 60k
    assert r.cost == 6000
    assert r.expected_savings == pytest.approx(0.4 * 60000 * 0.5)  # 12000
    assert r.roi == pytest.approx((12000 - 6000) / 6000)


def test_zero_risk_gives_negative_roi():
    assert intervention_roi(0.0, 5000, "training_program", CFG).roi == -1.0


def test_ranking_is_sorted_by_net_benefit():
    ranked = rank_interventions(0.6, 6000, CFG)
    nets = [r.net_benefit for r in ranked]
    assert nets == sorted(nets, reverse=True)


def test_roi_monotonic_in_replacement_multiplier():
    rows = [r for r in sensitivity(0.5, 5000, "flexible_work", CFG) if r["success_scale"] == 1.0]
    rois = [r["roi"] for r in sorted(rows, key=lambda r: r["replacement_multiplier"])]
    assert rois == sorted(rois)
