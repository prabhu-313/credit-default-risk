"""Regression tests against the frozen artifacts and the saved holdout run.

These need models/ and data/processed/, which are not committed; without them
the whole module is skipped. With them, they prove that the code as it is now
still reproduces exactly what the single holdout run recorded, from files
whose SHA-256 still matches the run record. Nothing here writes a file.
"""

import json

import numpy as np
import pandas as pd
import pytest

from src import explain, models, scoring
from src.scoring import CreditScorer
from src.split import ID, load_holdout_set

REQUIRED = [scoring.SCORER_PATH, scoring.SCORECARD_SCORER_PATH, scoring.HOLDOUT_PREDICTIONS_PATH,
            scoring.HOLDOUT_RUN_PATH, scoring.SCORING_EXAMPLES_PATH]
pytestmark = pytest.mark.skipif(not all(path.exists() for path in REQUIRED),
                                reason="frozen artifacts or saved holdout results not present")

SAMPLE = 500
SEED = 42
REASONS = ["reason_1", "reason_2", "reason_3"]


@pytest.fixture(scope="module")
def saved():
    # load_holdout_results re-hashes both artifacts and refuses if either changed.
    predictions, run = scoring.load_holdout_results()
    return predictions.set_index(ID), run


@pytest.fixture(scope="module")
def holdout(saved):
    rows = load_holdout_set().set_index(ID)
    return rows.loc[saved[0].index]   # same order as the saved predictions


@pytest.fixture(scope="module")
def lightgbm():
    return CreditScorer.load(scoring.SCORER_PATH)


@pytest.fixture(scope="module")
def scorecard():
    return CreditScorer.load(scoring.SCORECARD_SCORER_PATH)


@pytest.fixture(scope="module")
def sample(holdout):
    return holdout.sample(SAMPLE, random_state=SEED)


def test_artifact_hashes_match_the_holdout_run():
    run = json.loads(scoring.HOLDOUT_RUN_PATH.read_text(encoding="utf-8"))
    for name, path in scoring.FROZEN_ARTIFACTS.items():
        assert scoring.file_sha256(path) == run["artifacts"][name]["sha256"], name


def test_frozen_scorers_match_the_run_record(saved, lightgbm, scorecard):
    _, run = saved
    for name, scorer in [("lightgbm", lightgbm), ("scorecard", scorecard)]:
        assert scorer.version == run["artifacts"][name]["version"]
        assert scorer.cutoff == run["artifacts"][name]["cutoff"]


@pytest.mark.parametrize("name", ["lightgbm", "scorecard"])
def test_scorer_reproduces_every_saved_holdout_prediction_exactly(name, saved, holdout, lightgbm, scorecard):
    predictions, run = saved
    scorer = {"lightgbm": lightgbm, "scorecard": scorecard}[name]
    assert len(holdout) == run["rows"]
    np.testing.assert_array_equal(scorer.raw_probability(holdout), predictions[f"prob_raw_{name}"])
    np.testing.assert_array_equal(scorer.predict_proba(holdout), predictions[f"prob_{name}"])
    np.testing.assert_array_equal(scorer.approve(holdout), predictions[f"approve_{name}"])


def test_score_matches_saved_decisions(saved, sample, lightgbm):
    scored = lightgbm.score(sample)
    expected = saved[0].loc[sample.index]
    np.testing.assert_array_equal(scored["probability"], expected["prob_lightgbm"])
    np.testing.assert_array_equal(scored["decision"] == scoring.APPROVE, expected["approve_lightgbm"])


def test_scorecard_name_restoration_reproduces_its_saved_predictions(saved, holdout, scorecard):
    coefficients = models.scorecard_coefficients(scorecard.model)
    assert coefficients.index[0] == "const" and list(coefficients.index[1:]) == scorecard.features
    rebuilt = models.scorecard_probability_from_coefficients(scorecard.model, holdout)
    # Summed in a different order from statsmodels, so equal to rounding error, not bit for bit.
    np.testing.assert_allclose(rebuilt, saved[0]["prob_raw_scorecard"], rtol=0, atol=1e-12)


def test_wrongly_ordered_names_would_be_caught(sample, scorecard):
    # Guard that the check above has teeth: swapping two names changes the probabilities.
    card = scorecard.model
    swapped = models.Scorecard(card.binner, [card.features[1], card.features[0]] + card.features[2:],
                               card.model, card.screening)
    rebuilt = models.scorecard_probability_from_coefficients(swapped, sample)
    assert np.abs(rebuilt - card.predict_proba(sample)).max() > 1e-6


def test_every_frozen_feature_has_exactly_one_reason_group(lightgbm):
    for feature in lightgbm.features:
        assert len(explain.matching_groups(feature)) == 1, feature


def test_grouped_shap_adds_up_to_the_raw_score(sample, lightgbm):
    contributions, base, inputs = explain.shap_values(lightgbm, sample)
    grouped = explain.group_contributions(contributions)
    raw_score = lightgbm.model.classifier.predict(inputs, raw_score=True)
    np.testing.assert_allclose(base + grouped.sum(axis=1), raw_score, rtol=0, atol=1e-6)


def test_rejection_reasons_only_raise_risk(sample, lightgbm):
    scored = lightgbm.score(sample)
    rejected = scored["decision"] == scoring.REJECT
    assert rejected.any()
    contributions, _, _ = explain.shap_values(lightgbm, sample[rejected.to_numpy()])
    grouped = explain.group_contributions(contributions)
    for row_id, row in scored[rejected].iterrows():
        for label in [r for r in row[REASONS] if r is not None]:
            assert grouped.at[row_id, label] > 0
    assert scored.loc[~rejected, REASONS].isna().all().all()


def test_real_scorer_ignores_column_order(sample, lightgbm):
    shuffled = sample[list(reversed(sample.columns))]
    pd.testing.assert_frame_equal(lightgbm.score(shuffled.head(100)), lightgbm.score(sample.head(100)))


def test_saved_scoring_examples_are_reproduced(lightgbm):
    rows, expected = scoring.load_scoring_examples()
    scored = lightgbm.score(rows)
    np.testing.assert_array_equal(scored["probability"], expected["probability"])
    assert scored["decision"].tolist() == expected["decision"].tolist()
    pd.testing.assert_frame_equal(scored[REASONS], expected[REASONS])
    assert set(expected["decision"]) == {scoring.APPROVE, scoring.REJECT}
