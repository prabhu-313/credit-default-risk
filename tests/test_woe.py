"""Behaviour of WOEBinner on small synthetic data with a known answer."""

import numpy as np
import pandas as pd
import pytest

from src.woe import MISSING, OTHER, WOEBinner

SEED = 42
N = 20_000


@pytest.fixture
def data():
    rng = np.random.default_rng(SEED)
    strong = rng.normal(size=N)
    # Probability of default rises steeply with `strong`; `noise` is unrelated to it.
    default_probability = 1 / (1 + np.exp(-(-2.5 + 1.5 * strong)))
    y = (rng.random(N) < default_probability).astype(int)
    frame = pd.DataFrame({
        "strong": strong,
        "noise": rng.normal(size=N),
        "constant": 7.0,
        "all_missing": np.nan,
        "city": rng.choice(["north", "south", "east", "tiny"], size=N, p=[0.5, 0.3, 0.195, 0.005]),
    })
    return frame, pd.Series(y)


def fit(frame, y):
    return WOEBinner().fit(frame, y, numeric=["strong", "noise", "constant", "all_missing"],
                           categorical=["city"])


def test_random_feature_has_iv_near_zero(data):
    binner = fit(*data)
    assert binner.iv_["noise"] < 0.01


def test_strong_feature_has_clearly_positive_iv_and_rising_woe(data):
    binner = fit(*data)
    assert binner.iv_["strong"] > 0.3
    woe = binner.tables_["strong"].drop(index=MISSING)["woe"]
    # Higher values carry more risk, so WOE (risk-oriented) rises bin by bin.
    assert woe.is_monotonic_increasing
    assert binner.bad_rate_trend(["strong"]).loc["strong", "trend"] == "increasing"


def test_at_most_eight_bins_per_numeric_feature(data):
    binner = fit(*data)
    assert len(binner.edges_["strong"]) + 1 <= 8


def test_stored_bins_are_reused_on_new_data(data):
    frame, y = data
    binner = fit(frame, y)
    edges_before = binner.edges_["strong"].copy()
    woe_before = binner.tables_["strong"]["woe"].copy()

    # New data from a shifted distribution, with values beyond the training range.
    new = frame.head(5).copy()
    new["strong"] = [-100.0, -1.0, 0.0, 1.0, 100.0]
    labels = binner.bin_labels(new, ["strong"])["strong"]
    names = binner._bin_names("strong")

    np.testing.assert_array_equal(binner.edges_["strong"], edges_before)
    pd.testing.assert_series_equal(binner.tables_["strong"]["woe"], woe_before)
    assert labels.iloc[0] == names[0]          # far below: lowest bin
    assert labels.iloc[-1] == names[-2]        # far above: highest bin (last name is "missing")
    expected = labels.map(woe_before)
    pd.testing.assert_series_equal(binner.transform(new, ["strong"])["strong"], expected, check_names=False)


def test_rare_and_unseen_levels_go_to_other(data):
    frame, y = data
    binner = fit(frame, y)
    assert "tiny" not in binner.levels_["city"]          # 0.5% share, below the 1% rule

    new = pd.DataFrame({"city": ["north", "tiny", "atlantis"]})
    labels = binner.bin_labels(new, ["city"])["city"].tolist()
    assert labels == ["north", OTHER, OTHER]
    woe = binner.transform(new, ["city"])["city"]
    assert woe.iloc[1] == woe.iloc[2] == binner.tables_["city"].loc[OTHER, "woe"]


def test_missing_gets_its_own_bin(data):
    frame, y = data
    frame = frame.copy()
    # Make missing values strongly risky so their bin must differ from the others.
    missing_rows = y.index[y == 1][:500]
    frame.loc[missing_rows, "noise"] = np.nan
    binner = fit(frame, y)

    table = binner.tables_["noise"]
    assert table.loc[MISSING, "rows"] == 500
    assert table.loc[MISSING, "woe"] > table.drop(index=MISSING)["woe"].max()
    new = pd.DataFrame({"noise": [np.nan, 0.0]})
    assert binner.bin_labels(new, ["noise"])["noise"].iloc[0] == MISSING


def test_missing_bin_unseen_in_training_is_neutral(data):
    binner = fit(*data)
    # "strong" has no NULLs in training, so a NULL later must not push the score either way.
    assert binner.transform(pd.DataFrame({"strong": [np.nan]}), ["strong"])["strong"].iloc[0] == 0.0


def test_constant_and_all_missing_columns_are_skipped(data):
    binner = fit(*data)
    assert set(binner.skipped_) == {"constant", "all_missing"}
    output = binner.transform(data[0])
    assert "constant" not in output.columns and "all_missing" not in output.columns


def test_single_value_with_missing_rows_is_kept(data):
    frame, y = data
    frame = frame.assign(flag=np.where(np.arange(N) % 2 == 0, 1.0, np.nan))
    binner = WOEBinner().fit(frame, y, numeric=["flag"])
    assert "flag" in binner.features_
