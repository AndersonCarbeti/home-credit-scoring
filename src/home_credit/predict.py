"""Inference shared by the API, the dashboard and the notebook.

A scoring model is two files written by ``src.home_credit.train``:

- ``model.joblib``: the scikit-learn pipeline (preprocessing + classifier);
- ``model_card.json``: model name, decision threshold, business costs, the
  ordered list of features and the holdout metrics.

Loading both through :class:`ScoringModel` guarantees that every consumer uses
the same model, the same threshold and the same features.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"


@dataclass
class ScoringModel:
    """A fitted pipeline with its decision threshold and feature list."""

    pipeline: object
    name: str
    threshold: float
    features: list[str]
    card: dict = field(repr=False)

    @classmethod
    def load(cls, model_dir: Path | str = DEFAULT_MODEL_DIR) -> ScoringModel:
        """Load ``model.joblib`` and ``model_card.json`` from ``model_dir``."""
        model_dir = Path(model_dir)
        card = json.loads((model_dir / "model_card.json").read_text())
        pipeline = joblib.load(model_dir / "model.joblib")
        return cls(
            pipeline=pipeline,
            name=card["model"],
            threshold=float(card["threshold"]),
            features=list(card["features"]),
            card=card,
        )

    def to_frame(self, records: list[dict]) -> pd.DataFrame:
        """Build the model input from feature dictionaries.

        Missing features become NaN (the pipeline handles them); unknown feature
        names raise ``ValueError`` so that typos do not go unnoticed.
        """
        known = set(self.features)
        for i, record in enumerate(records):
            unknown = sorted(set(record) - known)
            if unknown:
                shown = ", ".join(unknown[:10]) + (" ..." if len(unknown) > 10 else "")
                raise ValueError(f"Record {i}: unknown features: {shown}")
        frame = pd.DataFrame.from_records(records, columns=self.features)
        return frame.apply(pd.to_numeric, errors="coerce").astype(np.float32)

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        """Probability of default for each row of a frame with the model features."""
        return self.pipeline.predict_proba(frame[self.features])[:, 1]

    def decide(self, proba: float) -> dict:
        """Turn a probability into the credit decision."""
        refused = proba >= self.threshold
        return {
            "probability_of_default": round(float(proba), 4),
            "threshold": self.threshold,
            "decision": "REFUSED" if refused else "APPROVED",
            "predicted_default": int(refused),
        }

    def explain(self, frame: pd.DataFrame, top_n: int = 10) -> list[dict]:
        """Main contributions to the score of the first row (log-odds scale).

        Uses the native SHAP values of LightGBM and XGBoost, and coefficient x
        standardised value for the logistic regression. Positive = towards default.
        """
        X = frame[self.features].iloc[[0]]
        model = self.pipeline[-1]
        if hasattr(model, "booster_"):  # LightGBM
            contrib = model.booster_.predict(X, pred_contrib=True)[0][:-1]
        elif hasattr(model, "get_booster"):  # XGBoost
            import xgboost

            contrib = model.get_booster().predict(xgboost.DMatrix(X), pred_contribs=True)[0][:-1]
        elif hasattr(model, "coef_"):  # logistic regression
            contrib = model.coef_[0] * self.pipeline[:-1].transform(X)[0]
        else:
            raise NotImplementedError(f"No explanation for {type(model).__name__}")
        order = np.argsort(-np.abs(contrib))[:top_n]
        values = X.iloc[0]
        return [
            {
                "feature": self.features[i],
                "value": None if pd.isna(values.iloc[i]) else float(values.iloc[i]),
                "contribution": round(float(contrib[i]), 4),
            }
            for i in order
        ]

    def score(self, records: list[dict]) -> list[dict]:
        """Probabilities and decisions for a list of feature dictionaries."""
        proba = self.predict_proba(self.to_frame(records))
        return [self.decide(p) for p in proba]


@lru_cache(maxsize=1)
def get_model() -> ScoringModel:
    """Model of the directory given by ``MODEL_DIR`` (default: ``models/``), loaded once."""
    return ScoringModel.load(os.getenv("MODEL_DIR", str(DEFAULT_MODEL_DIR)))


def clean_record(record: dict) -> dict:
    """Replace NaN by ``None`` so that a record can be sent as JSON."""
    return {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in record.items()}
