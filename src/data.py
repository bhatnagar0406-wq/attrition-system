import pandas as pd
from .config import ROOT, load_config


def load_data(cfg: dict | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Load the raw dataset and return (X, y) with y as 0/1."""
    cfg = cfg or load_config()
    df = pd.read_csv(ROOT / cfg["data"]["path"], encoding="utf-8-sig")
    target = cfg["data"]["target"]
    y = (df[target] == "Yes").astype(int)
    X = df.drop(columns=[target] + cfg["data"]["drop_columns"])
    return X, y
