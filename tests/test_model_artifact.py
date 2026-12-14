"""Checks on the versioned model: the API serves the model the comparison selected."""

from __future__ import annotations

import pandas as pd
import pytest

from src.home_credit.predict import DEFAULT_MODEL_DIR, PROJECT_ROOT, ScoringModel

COMPARISON = PROJECT_ROOT / "reports" / "model_comparison.csv"

pytestmark = pytest.mark.skipif(
    not (DEFAULT_MODEL_DIR / "model.joblib").exists(), reason="model not trained yet"
)


@pytest.fixture(scope="module")
def model():
    return ScoringModel.load()


def test_served_model_is_the_selected_one(model):
    comparison = pd.read_csv(COMPARISON, index_col=0)
    candidates = comparison.drop(index="Baseline: approve everyone")
    best = candidates["cost_per_client"].idxmin()
    assert model.name == best
    assert model.threshold == pytest.approx(candidates.loc[best, "threshold"], abs=1e-3)


def test_model_uses_the_card_features(model):
    assert list(model.pipeline.feature_names_in_) == model.features


def test_scores_an_application_with_unknown_values(model):
    result = model.score([{}])[0]
    assert 0 <= result["probability_of_default"] <= 1
    assert result["decision"] in {"APPROVED", "REFUSED"}
