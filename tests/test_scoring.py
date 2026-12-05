"""CreditScorer behaviour, on a tiny model fitted to synthetic data.

The real model lives in models/, which is not committed, so these tests build
their own small scorer with the same classes. The synthetic columns reuse
real feature names so that reason groups apply to them. Tests against the
frozen model are in test_frozen_artifacts.py.
"""

import numpy as np
import pandas as pd
import pytest

from src import evaluate, explain, models, scoring
from src.scoring import CreditScorer
from src.split import LABEL

SEED = 42
N = 3_000


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(SEED)
    frame = pd.DataFrame({
        "AMT_INCOME_TOTAL": rng.lognormal(10, 0.5, N),
        "AMT_CREDIT": rng.lognormal(12, 0.5, N),
        "EXT_SOURCE_2": rng.random(N),
        "ORGANIZATION_TYPE": rng.choice(["Bank", "School", "Construction"], N),
    })
    log_odds = -2 + 3 * (0.5 - frame["EXT_SOURCE_2"]) + 0.5 * (np.log(frame["AMT_CREDIT"]) - 12)
    frame[LABEL] = (rng.random(N) < 1 / (1 + np.exp(-log_odds))).astype(int)
    frame.loc[frame.sample(frac=0.1, random_state=SEED).index, "AMT_INCOME_TOTAL"] = np.nan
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
    with pytest.raises(ValueError, match="EXT_SOURCE_2"):
        scorer.predict_proba(data.drop(columns="EXT_SOURCE_2"))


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


def test_decision_flips_at_the_cutoff(scorer, data):
    prob = scorer.predict_proba(data)
    frozen = CreditScorer(scorer.model, scorer.calibrator, "test", cutoff=float(np.median(prob)))
    approve = frozen.approve(data)
    np.testing.assert_array_equal(approve, prob < frozen.cutoff)
    assert approve.any() and not approve.all()


def test_approve_needs_a_cutoff(scorer, data):
    with pytest.raises(ValueError, match="cutoff"):
        scorer.approve(data)


def _frozen(scorer, cutoff=0.2):
    return CreditScorer(scorer.model, scorer.calibrator, "test", cutoff=cutoff)


def test_freeze_writes_once_and_never_overwrites(scorer, data, tmp_path):
    path = tmp_path / "frozen.joblib"
    first = scoring.freeze_scorer(_frozen(scorer), path, data.head(100))
    assert scoring.freeze_scorer(_frozen(scorer), path, data.head(100)) == first
    with pytest.raises(ValueError, match="frozen"):
        scoring.freeze_scorer(_frozen(scorer, cutoff=0.3), path, data.head(100))
    assert scoring.file_sha256(path) == first


def _run_holdout(scorer, data, tmp_path, calls):
    path = tmp_path / "frozen.joblib"
    if not path.exists():
        scoring.freeze_scorer(_frozen(scorer), path, data.head(100))

    def load_rows():
        calls.append(1)
        return data.assign(SK_ID_CURR=np.arange(N))   # AMT_CREDIT, needed for profit, is already a column

    files = dict(artifacts={"m": path}, predictions_path=tmp_path / "pred.csv", run_path=tmp_path / "run.json")
    scoring.run_holdout_once(0.1, 0.6, load_rows=load_rows, **files)
    return path, files


def test_holdout_is_scored_only_once(scorer, data, tmp_path):
    calls = []
    _run_holdout(scorer, data, tmp_path, calls)
    _run_holdout(scorer, data, tmp_path, calls)
    assert len(calls) == 1


def test_holdout_results_refused_after_artifact_change(scorer, data, tmp_path):
    path, files = _run_holdout(scorer, data, tmp_path, [])
    predictions, run = scoring.load_holdout_results(**files)
    assert len(predictions) == N and run["artifacts"]["m"]["cutoff"] == 0.2
    np.testing.assert_allclose(predictions["prob_m"], scorer.predict_proba(data))

    _frozen(scorer, cutoff=0.25).save(path)   # the artifact changes after the run
    with pytest.raises(ValueError, match="changed since the holdout run"):
        scoring.load_holdout_results(**files)


def test_numeric_column_given_as_text_is_rejected(scorer, data):
    text = data.assign(AMT_CREDIT=data["AMT_CREDIT"].map("{:,.0f}".format))
    with pytest.raises(TypeError, match="AMT_CREDIT"):
        scorer.predict_proba(text)


def test_category_column_may_be_text_and_unseen_levels_are_scored(scorer, data):
    unseen = data.head(50).assign(ORGANIZATION_TYPE="Spaceport")
    prob = scorer.predict_proba(unseen)
    assert np.all((prob >= 0) & (prob <= 1))


# ---------------------------------------------------------------------------
# score(): probability, decision and reasons
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def frozen(scorer, data):
    # Cutoff at the 70th percentile, so both decisions occur often.
    return _frozen(scorer, cutoff=float(np.quantile(scorer.predict_proba(data), 0.7)))


@pytest.fixture(scope="module")
def scored(frozen, data):
    return frozen.score(data.head(400))


def test_score_columns_and_values(frozen, data, scored):
    rows = data.head(400)
    assert list(scored.columns) == ["probability", "decision", "reason_1", "reason_2", "reason_3"]
    assert scored.index.equals(rows.index)
    np.testing.assert_array_equal(scored["probability"], frozen.predict_proba(rows))
    assert scored["probability"].between(0, 1).all()
    np.testing.assert_array_equal(scored["decision"] == scoring.APPROVE, frozen.approve(rows))
    np.testing.assert_array_equal(scored["decision"], frozen.decide(rows))


def test_score_decision_flips_at_the_cutoff(frozen, scored):
    approved = scored["decision"] == scoring.APPROVE
    assert approved.any() and (~approved).any()
    assert (scored.loc[approved, "probability"] < frozen.cutoff).all()
    assert (scored.loc[~approved, "probability"] >= frozen.cutoff).all()


def test_approved_applicants_get_no_reasons(scored):
    approved = scored[scored["decision"] == scoring.APPROVE]
    assert approved[["reason_1", "reason_2", "reason_3"]].isna().all().all()
    assert approved["reason_1"].map(lambda value: value is None).all()


def test_rejected_applicants_get_up_to_three_known_reasons(scored):
    rejected = scored[scored["decision"] == scoring.REJECT]
    assert rejected["reason_1"].notna().all()
    for _, row in rejected.iterrows():
        given = [r for r in row[["reason_1", "reason_2", "reason_3"]] if r is not None]
        assert set(given) <= set(explain.REASON_LABELS)
        assert len(given) == len(set(given))
        # Empty slots only at the end.
        assert row[["reason_1", "reason_2", "reason_3"]].tolist() == given + [None] * (3 - len(given))


def test_score_reasons_match_reasons_for_the_same_rows(frozen, data, scored):
    rejected = scored["decision"] == scoring.REJECT
    direct = frozen.reasons(data.head(400)[rejected.to_numpy()])
    pd.testing.assert_frame_equal(scored.loc[rejected, ["reason_1", "reason_2", "reason_3"]], direct)


def test_score_does_not_depend_on_column_order(frozen, data, scored):
    shuffled = data.head(400)[list(reversed(data.columns))]
    pd.testing.assert_frame_equal(frozen.score(shuffled), scored)


def test_score_without_reasons(frozen, data):
    assert list(frozen.score(data.head(20), n_reasons=0).columns) == ["probability", "decision"]


def test_score_handles_a_repeated_index(frozen, data):
    rows = data.head(30)
    repeated = pd.concat([rows, rows])
    once, twice = frozen.score(rows), frozen.score(repeated)
    assert len(twice) == 60
    pd.testing.assert_frame_equal(twice.iloc[:30], once)
    pd.testing.assert_frame_equal(twice.iloc[30:], once)


def test_score_needs_a_cutoff(scorer, data):
    with pytest.raises(ValueError, match="cutoff"):
        scorer.score(data.head(10))


class _NoTreeModel:
    """Stands in for the scorecard: probabilities but no tree classifier to explain."""
    features = ["EXT_SOURCE_2"]

    def predict_proba(self, frame):
        return 1 - frame["EXT_SOURCE_2"].to_numpy()


def test_reasons_need_a_tree_model(data):
    no_tree = CreditScorer(_NoTreeModel(), evaluate.PlattCalibrator().fit(data["EXT_SOURCE_2"], data[LABEL]),
                           "no-tree", cutoff=0.0)
    assert (no_tree.score(data.head(10), n_reasons=0)["decision"] == scoring.REJECT).all()
    with pytest.raises(TypeError, match="tree model"):
        no_tree.score(data.head(10))
