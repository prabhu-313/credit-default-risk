"""The SQL feature builder, run end to end on tiny hand-made CSV files.

The real CSVs are not committed, so these tests write a few rows per table
into a temporary folder and point the same SQL at it. Each history table has
several rows for some applicants, so a missing GROUP BY would show up as
duplicate applicants.
"""

import numpy as np
import pandas as pd
import pytest

from src import features

# Four applicants with different stories:
# 1 ordinary, 2 has the 365243 employment placeholder,
# 3 has zero income, goods price and credit, 4 has no history in any table.
APPLICANTS = [1, 2, 3, 4]


def _application():
    rows = pd.DataFrame({
        "SK_ID_CURR": APPLICANTS,
        "TARGET": [0, 1, 0, 0],
        "AMT_INCOME_TOTAL": [100_000.0, 50_000.0, 0.0, 80_000.0],
        "AMT_CREDIT": [200_000.0, 150_000.0, 0.0, 120_000.0],
        "AMT_ANNUITY": [10_000.0, 7_500.0, 1_000.0, 6_000.0],
        "AMT_GOODS_PRICE": [180_000.0, 150_000.0, 0.0, 120_000.0],
        "DAYS_BIRTH": [-10_957, -21_915, -14_610, -9_000],
        "DAYS_EMPLOYED": [-1_461, 365_243, -400, -2_000],
        "EXT_SOURCE_1": [0.5, 0.2, 0.3, 0.6],
        "EXT_SOURCE_2": [0.6, 0.4, 0.5, 0.7],
        "EXT_SOURCE_3": [0.7, 0.3, 0.1, 0.8],
        "CODE_GENDER": ["F", "M", "F", "XNA"],
    })
    for number in range(2, 22):
        rows[f"FLAG_DOCUMENT_{number}"] = [1 if number == 3 else 0] * len(rows)
    for flag in ["FLAG_MOBIL", "FLAG_EMP_PHONE", "FLAG_WORK_PHONE", "FLAG_CONT_MOBILE", "FLAG_PHONE", "FLAG_EMAIL"]:
        rows[flag] = 1
    return rows


def _history_tables():
    bureau = pd.DataFrame({
        "SK_ID_CURR": [1, 1, 2, 3],
        "SK_ID_BUREAU": [11, 12, 21, 31],
        "CREDIT_ACTIVE": ["Active", "Closed", "Active", "Active"],
        "CREDIT_DAY_OVERDUE": [0, 5, 0, 0],
        "AMT_CREDIT_SUM_DEBT": [500.0, 0.0, 100.0, 0.0],
        "AMT_CREDIT_SUM": [1_000.0, 2_000.0, 400.0, 0.0],   # applicant 3: zero active credit
        "AMT_CREDIT_SUM_OVERDUE": [0.0, 0.0, 10.0, 0.0],
        "DAYS_CREDIT": [-100, -800, -50, -30],
    })
    bureau_balance = pd.DataFrame({
        "SK_ID_BUREAU": [11, 11, 11, 12, 21, 21, 31],
        "MONTHS_BALANCE": [0, -1, -2, 0, 0, -1, 0],
        "STATUS": ["0", "1", "X", "C", "0", "2", "0"],
    })
    previous = pd.DataFrame({
        "SK_ID_CURR": [1, 1, 2, 3],
        "SK_ID_PREV": [101, 102, 201, 301],
        "DAYS_DECISION": [-10, -400, -30, -60],
        "NAME_CONTRACT_STATUS": ["Approved", "Refused", "Approved", "Canceled"],
        "AMT_APPLICATION": [5_000.0, 7_000.0, 3_000.0, 1_000.0],
        "AMT_CREDIT": [5_000.0, 0.0, 3_000.0, 0.0],
    })
    installments = pd.DataFrame({
        "SK_ID_CURR": [1, 1, 1, 2, 3],
        "SK_ID_PREV": [101, 101, 101, 201, 301],
        "NUM_INSTALMENT_VERSION": [1, 1, 1, 1, 1],
        "NUM_INSTALMENT_NUMBER": [1, 1, 2, 1, 1],          # installment 1 of applicant 1 paid in two parts
        "DAYS_INSTALMENT": [-60, -60, -30, -100, -20],
        "DAYS_ENTRY_PAYMENT": [-62, -61, -25, -100, -20],
        "AMT_INSTALMENT": [100.0, 100.0, 100.0, 50.0, 0.0],  # applicant 3: nothing due
        "AMT_PAYMENT": [60.0, 40.0, 100.0, 50.0, 0.0],
    })
    pos_cash = pd.DataFrame({
        "SK_ID_CURR": [1, 1, 2, 3],
        "SK_ID_PREV": [101, 101, 201, 301],
        "MONTHS_BALANCE": [-1, -2, -1, -1],
        "SK_DPD": [0, 3, 0, 0],
    })
    credit_card = pd.DataFrame({
        "SK_ID_CURR": [1, 1, 2, 3],
        "AMT_BALANCE": [500.0, 300.0, 0.0, 100.0],
        "AMT_CREDIT_LIMIT_ACTUAL": [1_000.0, 1_000.0, 500.0, 0.0],   # applicant 3: zero limit
        "AMT_PAYMENT_CURRENT": [50.0, 0.0, 10.0, 0.0],
        "AMT_INST_MIN_REGULARITY": [20.0, 20.0, 0.0, 0.0],
        "CNT_DRAWINGS_CURRENT": [1, 2, 0, 0],
    })
    return {
        "bureau": bureau,
        "bureau_balance": bureau_balance,
        "previous_application": previous,
        "installments_payments": installments,
        "POS_CASH_balance": pos_cash,
        "credit_card_balance": credit_card,
    }


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    raw_dir = tmp_path_factory.mktemp("raw")
    _application().to_csv(raw_dir / "application_train.csv", index=False)
    for name, table in _history_tables().items():
        table.to_csv(raw_dir / f"{name}.csv", index=False)
    con = features.build_features(raw_dir=raw_dir)
    return con.sql("SELECT * FROM features").df().set_index("SK_ID_CURR")


def test_one_row_per_applicant(built):
    assert sorted(built.index) == APPLICANTS
    assert built.index.is_unique


def test_label_is_unchanged(built):
    assert built["TARGET"].tolist() == [0, 1, 0, 0]


def test_applicant_without_history_keeps_counts_at_zero_and_rates_missing(built):
    row = built.loc[4]
    assert row["bur_loan_count"] == 0 and row["prev_count"] == 0 and row["pos_months_history"] == 0
    assert pd.isna(row["bur_closed_share"]) and pd.isna(row["inst_late_share"])


def test_days_employed_placeholder_becomes_missing_with_flag(built):
    placeholder = built.loc[2]
    assert pd.isna(placeholder["DAYS_EMPLOYED"]) and pd.isna(placeholder["years_employed"])
    assert placeholder["days_employed_anomaly_flag"] == 1


def test_real_days_employed_is_kept(built):
    ordinary = built.loc[1]
    assert ordinary["DAYS_EMPLOYED"] == -1_461
    assert ordinary["years_employed"] == pytest.approx(4.0)
    assert ordinary["days_employed_anomaly_flag"] == 0


@pytest.mark.parametrize("ratio", [
    "credit_to_income", "annuity_to_income", "credit_to_goods_price", "annuity_to_credit",
    "bur_active_utilization", "inst_paid_to_due_ratio", "cc_mean_utilization",
])
def test_zero_denominator_gives_missing_not_infinity(built, ratio):
    assert pd.isna(built.loc[3, ratio])


def test_ratios_with_real_denominators(built):
    ordinary = built.loc[1]
    assert ordinary["credit_to_income"] == pytest.approx(2.0)
    assert ordinary["annuity_to_credit"] == pytest.approx(0.05)
    assert ordinary["bur_active_utilization"] == pytest.approx(0.5)   # only the active loan counts
    assert ordinary["inst_paid_to_due_ratio"] == pytest.approx(1.0)   # a split payment adds up
    assert ordinary["cc_mean_utilization"] == pytest.approx(0.4)


def test_no_infinite_values_anywhere(built):
    numeric = built.select_dtypes("number")
    assert not np.isinf(numeric.to_numpy(dtype=float)).any()
