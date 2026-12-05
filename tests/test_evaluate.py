"""Metrics, calibrators and the bootstrap on small cases with a known answer."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src import evaluate
from src.split import LABEL

SEED = 42


@pytest.fixture
def calibrated_sample():
    """Labels drawn from the stated probabilities, so those probabilities are calibrated."""
    rng = np.random.default_rng(SEED)
    prob = rng.beta(1, 10, size=50_000)
    y = (rng.random(prob.size) < prob).astype(int)
    return y, prob


def test_perfect_and_reversed_ranking():
    y = np.array([0, 0, 0, 1, 1])
    prob = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    perfect = evaluate.metrics(y, prob)
    assert perfect["roc_auc"] == 1 and perfect["gini"] == 1 and perfect["ks"] == 1
    assert evaluate.metrics(y, 1 - prob)["roc_auc"] == 0


def test_gini_is_twice_auc_minus_one(calibrated_sample):
    result = evaluate.metrics(*calibrated_sample)
    assert result["gini"] == pytest.approx(2 * result["roc_auc"] - 1)


def test_decile_table_adds_up(calibrated_sample):
    y, prob = calibrated_sample
    table = evaluate.decile_table(y, prob)
    assert len(table) == 10
    assert table["applicants"].sum() == len(y) and table["defaults"].sum() == y.sum()
    assert table["cumulative_capture"].iloc[-1] == pytest.approx(1.0)
    # Riskiest group first: its predictions are all above those of the safest group.
    assert table["min_predicted"].iloc[0] >= table["max_predicted"].iloc[-1]


def test_platt_leaves_calibrated_scores_almost_unchanged(calibrated_sample):
    y, prob = calibrated_sample
    adjusted = evaluate.PlattCalibrator().fit(prob, y).transform(prob)
    assert np.abs(adjusted - prob).mean() < 0.01
    assert roc_auc_score(y, adjusted) == pytest.approx(roc_auc_score(y, prob))


def test_platt_fixes_a_shifted_score(calibrated_sample):
    y, prob = calibrated_sample
    doubled = np.clip(prob * 2, 0, 1)   # every probability overstated
    adjusted = evaluate.PlattCalibrator().fit(doubled, y).transform(doubled)
    assert adjusted.mean() == pytest.approx(y.mean(), abs=0.002)


def test_isotonic_is_monotone_and_bounded(calibrated_sample):
    y, prob = calibrated_sample
    calibrator = evaluate.IsotonicCalibrator().fit(prob, y)
    grid = np.linspace(-0.5, 1.5, 200)   # includes values outside the training range
    out = calibrator.transform(grid)
    assert np.all(np.diff(out) >= 0)
    assert out.min() >= 0 and out.max() <= 1


def test_cross_fit_never_uses_the_rows_it_scores(calibrated_sample):
    y, prob = calibrated_sample
    oof = pd.DataFrame({LABEL: y, "prob": prob, "fold": np.arange(len(y)) % 5})
    calibrated = evaluate.cross_fit_calibration(oof, evaluate.PlattCalibrator)

    fold_0 = oof["fold"] == 0
    by_hand = evaluate.PlattCalibrator().fit(prob[~fold_0], y[~fold_0]).transform(prob[fold_0])
    np.testing.assert_allclose(calibrated[fold_0], by_hand)


def test_choose_calibrator_prefers_platt_on_near_ties():
    table = pd.DataFrame({"brier": [0.07, 0.06900, 0.06895]}, index=["raw", "platt", "isotonic"])
    assert evaluate.choose_calibrator(table) == "platt"
    table.loc["isotonic", "brier"] = 0.0685
    assert evaluate.choose_calibrator(table) == "isotonic"


def test_bootstrap_interval_contains_estimate_and_is_reproducible(calibrated_sample):
    y, prob = calibrated_sample
    first = evaluate.bootstrap_ci(y, prob, roc_auc_score, n=200)
    second = evaluate.bootstrap_ci(y, prob, roc_auc_score, n=200)
    assert first == second
    assert first["ci_low"] < first["estimate"] < first["ci_high"]
    assert first["ci_high"] - first["ci_low"] < 0.05


def test_paired_bootstrap_matches_direct_metrics(calibrated_sample):
    y, prob = calibrated_sample
    noisy = np.clip(prob + np.random.default_rng(SEED).normal(0, 0.05, prob.size), 0, 1)
    table = evaluate.paired_bootstrap(y, {"good": prob, "noisy": noisy}, n=50)
    assert table.loc[("good", "roc_auc"), "estimate"] == pytest.approx(roc_auc_score(y, prob))
    assert table.loc[("good", "ks"), "estimate"] == pytest.approx(evaluate.ks_statistic(y, prob))
    gap = table.loc[("difference", "roc_auc")]
    assert gap["estimate"] == pytest.approx(roc_auc_score(y, prob) - roc_auc_score(y, noisy))
    assert (table["ci_low"] <= table["estimate"]).all() and (table["estimate"] <= table["ci_high"]).all()


def test_breakeven_cutoff():
    assert evaluate.breakeven_cutoff(0.10, 0.60) == pytest.approx(1 / 7)
    # At the break-even probability, expected profit per unit of credit is zero.
    p = evaluate.breakeven_cutoff(0.12, 0.70)
    assert (1 - p) * 0.12 - p * 0.70 == pytest.approx(0)


def test_loan_profit_by_hand():
    y = np.array([0, 1, 0, 1])
    credit = np.array([100.0, 200.0, 300.0, 400.0])
    approve = np.array([True, True, False, False])
    profit = evaluate.loan_profit(y, credit, approve, margin=0.1, loss=0.6)
    np.testing.assert_allclose(profit, [10.0, -120.0, 0.0, 0.0])
    summary = evaluate.policy_summary(y, credit, approve, 0.1, 0.6)
    assert summary["approval_rate"] == 0.5 and summary["default_rate_approved"] == 0.5
    assert summary["profit"] == pytest.approx(-110.0)
    assert summary["profit_per_loan"] == pytest.approx(0.1 - 0.6)


def test_formula_cutoff_is_near_profit_maximum_for_calibrated_scores(calibrated_sample):
    y, prob = calibrated_sample
    credit = np.ones(len(y))
    cutoffs = np.round(np.arange(0.02, 0.40, 0.005), 3)
    curve = evaluate.profit_curve(y, prob, credit, 0.1, 0.6, cutoffs)
    assert abs(curve["profit"].idxmax() - 1 / 7) < 0.03


def test_random_approval_uses_the_given_count(calibrated_sample):
    y, _ = calibrated_sample
    draws = evaluate.random_approval(y, np.ones(len(y)), 1_000, 0.1, 0.6, draws=20)
    assert np.allclose(draws["approval_rate"], 1_000 / len(y))
    # Random approval keeps roughly the overall default rate.
    assert draws["default_rate_approved"].mean() == pytest.approx(y.mean(), abs=0.01)
