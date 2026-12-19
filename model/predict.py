"""Load the saved pipeline and predict churn for one customer."""
from functools import lru_cache
from pathlib import Path

import joblib

from .preprocess import build_input_frame

MODEL_PATH = Path(__file__).with_name("churn_model.joblib")


@lru_cache(maxsize=1)
def load_artifact() -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"{MODEL_PATH.name} not found. Run the notebook's last cell to train and save the model."
        )
    return joblib.load(MODEL_PATH)


def risk_level(probability: float, threshold: float) -> str:
    if probability >= max(0.65, threshold + 0.2):
        return "High"
    if probability >= threshold:
        return "Medium"
    return "Low"


def predict_churn(inputs: dict) -> dict:
    art = load_artifact()
    frame = build_input_frame(inputs, art["feature_columns"])
    probability = float(art["pipeline"].predict_proba(frame)[0, 1])
    threshold = float(art["threshold"])
    return {
        "probability": probability,
        "will_churn": probability >= threshold,
        "threshold": threshold,
        "risk": risk_level(probability, threshold),
        "model_name": art.get("model_name", ""),
    }
