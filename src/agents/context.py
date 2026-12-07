"""Loads models once and shares them with all agents."""
import joblib
from ..config import ROOT, load_config
from ..explain import Explainer
from ..data import load_data


class Context:
    def __init__(self):
        self.cfg = load_config()
        self.X, self.y = load_data(self.cfg)
        self.risk_model = joblib.load(ROOT / "models" / "risk_model.joblib")
        explain_pipe = joblib.load(ROOT / "models" / "explain_model.joblib")
        self.explainer = Explainer(explain_pipe, self.X)
