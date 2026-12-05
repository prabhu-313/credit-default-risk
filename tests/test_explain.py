"""Grouped reason codes, on hand-made SHAP contributions.

The SHAP values themselves are checked against the real model in
test_frozen_artifacts.py; here the grouping and ranking rules are tested on
numbers chosen so the right answer is obvious.
"""

import numpy as np
import pandas as pd
import pytest

from src import explain

EXTERNAL = "External credit scores"
LOAN = "Loan size and terms"
INSTALMENTS = "Instalment repayment record"
AGE = "Age"
INCOME = "Repayments relative to income"


@pytest.fixture
def contributions():
    # One row per applicant, one column per feature, values in log-odds.
    return pd.DataFrame(
        {
            "EXT_SOURCE_1": [0.30, -0.20, 0.05, -0.10],
            "ext_source_mean": [0.20, -0.10, 0.05, -0.10],
            "AMT_CREDIT": [0.10, 0.40, 0.05, -0.05],
            "annuity_to_credit": [0.05, -0.10, 0.05, -0.05],
            "inst_late_share": [0.15, 0.10, 0.05, -0.20],
            "DAYS_BIRTH": [0.12, 0.30, -0.30, -0.01],
            "age_years": [-0.02, 0.0, 0.25, -0.01],        # pushes up while the Age group total is negative
            "credit_to_income": [0.08, -0.05, 0.05, -0.30],
        },
        index=pd.Index([101, 102, 103, 104], name="SK_ID_CURR"),
    )


def test_external_score_variants_share_one_group():
    for feature in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
                    "ext_source_mean", "ext_source_min", "ext_source_product"]:
        assert explain.reason_group(feature) == EXTERNAL


def test_pattern_rules_pick_up_whole_families():
    assert explain.reason_group("FLAG_DOCUMENT_7") == "Documents provided"
    assert explain.reason_group("LIVINGAREA_MEDI") == "Residence building details"
    assert explain.reason_group("inst_max_days_late_6m") == INSTALMENTS
    assert explain.reason_group("bur_max_days_overdue") == "Credit bureau: overdue history"
    assert explain.reason_group("bur_total_debt") == "Credit bureau: existing loans and debt"


def test_unmapped_feature_is_an_error():
    with pytest.raises(KeyError, match="brand_new_feature"):
        explain.reason_group("brand_new_feature")


def test_feature_in_two_groups_is_an_error():
    overlapping = explain.REASON_GROUPS + [("Duplicate", explain._rule(["AMT_CREDIT"]))]
    with pytest.raises(KeyError, match="matches 2"):
        explain.reason_group("AMT_CREDIT", overlapping)


def test_labels_are_unique():
    assert len(explain.REASON_LABELS) == len(set(explain.REASON_LABELS))


def test_group_contributions_sum_their_members(contributions):
    grouped = explain.group_contributions(contributions)
    np.testing.assert_allclose(grouped[EXTERNAL], contributions["EXT_SOURCE_1"] + contributions["ext_source_mean"])
    np.testing.assert_allclose(grouped[AGE], contributions["DAYS_BIRTH"] + contributions["age_years"])
    assert set(grouped.columns) == {EXTERNAL, LOAN, INSTALMENTS, AGE, INCOME}


def test_grouped_contributions_add_up_to_the_feature_total(contributions):
    grouped = explain.group_contributions(contributions)
    np.testing.assert_allclose(grouped.sum(axis=1), contributions.sum(axis=1), rtol=0, atol=1e-12)


def test_grouping_that_counts_a_feature_twice_is_caught(contributions):
    # Two groups with the same label would put that label's total in the result twice.
    doubled = [(EXTERNAL if label == LOAN else label, rule) for label, rule in explain.REASON_GROUPS]
    with pytest.raises(ValueError, match="do not add up"):
        explain.group_contributions(contributions, doubled)


def test_at_most_three_reasons_largest_first(contributions):
    reasons = explain.top_reasons(explain.group_contributions(contributions))
    assert list(reasons.columns) == ["reason_1", "reason_2", "reason_3"]
    # Applicant 101: external 0.50, loan 0.15, instalments 0.15, income 0.08, age 0.10.
    # Loan and instalments tie; the tie keeps the REASON_GROUPS order (loan first).
    assert reasons.loc[101].tolist() == [EXTERNAL, LOAN, INSTALMENTS]


def test_only_risk_raising_groups_are_reasons(contributions):
    grouped = explain.group_contributions(contributions)
    reasons = explain.top_reasons(grouped)
    for row_id, row in reasons.iterrows():
        for label in row.dropna():
            assert grouped.at[row_id, label] > 0


def test_a_group_with_a_negative_total_is_not_a_reason(contributions):
    # Applicant 103: age_years +0.25 but DAYS_BIRTH -0.30, so Age lowers the risk overall.
    reasons = explain.top_reasons(explain.group_contributions(contributions))
    assert AGE not in reasons.loc[103].tolist()
    # Instalments and income tie at 0.05; income comes first in REASON_GROUPS.
    assert reasons.loc[103].tolist() == [EXTERNAL, LOAN, INCOME]


def test_fewer_reasons_when_fewer_groups_raise_risk(contributions):
    reasons = explain.top_reasons(explain.group_contributions(contributions))
    # Applicant 102: only loan (0.30), age (0.30) and instalments (0.10) push up, external is negative.
    assert reasons.loc[102].tolist() == [LOAN, AGE, INSTALMENTS]
    # Applicant 104: nothing pushes up.
    assert reasons.loc[104].tolist() == [None, None, None]


def test_number_of_reasons_can_be_changed(contributions):
    reasons = explain.top_reasons(explain.group_contributions(contributions), n=1)
    assert list(reasons.columns) == ["reason_1"]
    assert reasons.loc[101, "reason_1"] == EXTERNAL
