"""CreditScorer input checks, on a tiny model fitted to synthetic data.

The real model lives in models/, which is not committed, so these tests build
their own small scorer with the same classes.
"""

import numpy as np
import pandas as pd
import pytest

from src import evaluate, models
from src.scoring import CreditScorer
from src.split import LABEL

SEED = 42
N = 3_000


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(SEED)
    frame = pd.DataFrame({
        "income": rng.lognormal(10, 0.5, N),
        "ext_score": rng.random(N),
        "city": rng.choice(["north", "south", "east"], N),
    })
    risk = 1 / (1 + np.exp(-(-2 + 3 * (0.5 - frame["ext_score"]))))
    frame[LABEL] = (rng.random(N) < risk).astype(int)
    frame.loc[frame.sample(frac=0.1, random_state=SEED).index, "income"] = np.nan
    return frame


@pytest.fixture(scope="module")
def scorer(data):
    model = models.fit_lightgbm_final(data, n_trees=30, min_child_samples=20)
    calibrator = evaluate.PlattCalibrator().fit(model.predict_proba(data), data[LABEL])
    return CreditScorer(model, calibrator, version="test")


def test_probabilities_are_valid(scorer, data):
    prob = scorer.predict_proba(data)
    assert len(prob) == len(data)
    assert np.all((prob >= 0) & (prob <= 1))


def test_column_order_does_not_matter(scorer, data):
    shuffled = data[list(reversed(data.columns))]
    np.testing.assert_array_equal(scorer.predict_proba(shuffled), scorer.predict_proba(data))


def test_extra_columns_are_ignored(scorer, data):
    extra = data.assign(SK_ID_CURR=np.arange(N), unrelated="x")
    np.testing.assert_array_equal(scorer.predict_proba(extra), scorer.predict_proba(data))


def test_missing_column_is_rejected(scorer, data):
    with pytest.raises(ValueError, match="ext_score"):
        scorer.predict_proba(data.drop(columns="ext_score"))


def test_empty_input_is_rejected(scorer, data):
    with pytest.raises(ValueError, match="no rows"):
        scorer.predict_proba(data.head(0))


def test_calibration_is_applied(scorer, data):
    raw = scorer.raw_probability(data)
    np.testing.assert_allclose(scorer.predict_proba(data), scorer.calibrator.transform(raw))


def test_save_and_load_give_the_same_scores(scorer, data, tmp_path):
    path = scorer.save(tmp_path / "scorer.joblib")
    reloaded = CreditScorer.load(path)
    assert reloaded.version == "test" and reloaded.features == scorer.features
    np.testing.assert_array_equal(reloaded.predict_proba(data), scorer.predict_proba(data))
