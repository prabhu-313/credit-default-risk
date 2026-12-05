"""The app's input edits, and the app itself running on the frozen scorer.

apply_edits is tested on synthetic rows. The app tests need the frozen scorer
and the saved scoring examples (not committed) and are skipped without them.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import scoring
from src.scoring import apply_edits

APP_PATH = str(Path(__file__).resolve().parents[1] / "app" / "app.py")


def one_row(**overrides):
    values = {"AMT_INCOME_TOTAL": 100_000.0, "AMT_CREDIT": 400_000.0, "AMT_ANNUITY": 20_000.0,
              "AMT_GOODS_PRICE": 360_000.0, "credit_to_income": 4.0, "annuity_to_income": 0.2,
              "credit_to_goods_price": 400_000 / 360_000, "annuity_to_credit": 0.05, "OTHER": 7.0}
    values.update(overrides)
    return pd.DataFrame([values])


def test_edits_recompute_every_ratio():
    edited = apply_edits(one_row(), income=200_000, credit=600_000).iloc[0]
    assert edited["AMT_ANNUITY"] == pytest.approx(30_000)        # scaled with the credit amount
    assert edited["AMT_GOODS_PRICE"] == 360_000                    # unchanged
    assert edited["credit_to_income"] == pytest.approx(3.0)
    assert edited["annuity_to_income"] == pytest.approx(0.15)
    assert edited["credit_to_goods_price"] == pytest.approx(600_000 / 360_000)
    assert edited["annuity_to_credit"] == pytest.approx(0.05)     # same term and rate
    assert edited["OTHER"] == 7.0


def test_unchanged_amounts_leave_the_row_identical():
    row = one_row()
    assert apply_edits(row, 100_000, 400_000).equals(row)


def test_zero_income_gives_missing_ratios_not_an_error():
    edited = apply_edits(one_row(), income=0, credit=400_000).iloc[0]
    assert np.isnan(edited["credit_to_income"]) and np.isnan(edited["annuity_to_income"])


def test_missing_goods_price_keeps_its_ratio_missing():
    edited = apply_edits(one_row(AMT_GOODS_PRICE=np.nan), 100_000, 500_000).iloc[0]
    assert np.isnan(edited["credit_to_goods_price"])


def test_input_row_is_not_changed():
    row = one_row()
    apply_edits(row, 1, 2)
    assert row["AMT_INCOME_TOTAL"].iloc[0] == 100_000


# ---------------------------------------------------------------------------
# The app on the frozen scorer
# ---------------------------------------------------------------------------

needs_artifacts = pytest.mark.skipif(
    not (scoring.SCORER_PATH.exists() and scoring.SCORING_EXAMPLES_PATH.exists()),
    reason="frozen scorer or scoring examples not present")


def run_app(applicant=None, income=None):
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(APP_PATH, default_timeout=120).run()
    if applicant is not None:
        app.selectbox[0].set_value(applicant).run()
    if income is not None:
        app.number_input[0].set_value(income).run()
    assert not app.exception
    return app


@needs_artifacts
@pytest.mark.parametrize("applicant", [394169, 190625])
def test_app_gives_the_saved_holdout_score(applicant):
    """Notebook and app agree: the unedited row shows the probability and decision saved by the holdout run."""
    _, expected = scoring.load_scoring_examples()
    app = run_app(applicant)
    probability = expected.loc[applicant, "probability"]
    assert app.metric[0].value == f"{probability:.1%}"
    assert app.metric[1].value == expected.loc[applicant, "decision"].capitalize()
    assert any("Same probability as the saved holdout run." in c.value for c in app.caption)
    if expected.loc[applicant, "decision"] == scoring.REJECT:
        listed = " ".join(m.value for m in app.main.markdown)
        assert all(expected.loc[applicant, f"reason_{k}"] in listed for k in (1, 2, 3))


@needs_artifacts
def test_editing_income_rescores_without_error():
    app = run_app(190625, income=1_000_000.0)
    assert not any("Same probability" in c.value for c in app.caption)
    assert app.metric[0].value.endswith("%")


@needs_artifacts
def test_sidebar_costs_do_not_change_the_deployed_decision():
    app = run_app(190625)
    decision = app.metric[1].value
    app.sidebar.slider[0].set_value(0.30).run()    # a much higher margin lowers the bar to approve
    assert app.metric[1].value == decision
    assert "approved" in app.sidebar.markdown[0].value
