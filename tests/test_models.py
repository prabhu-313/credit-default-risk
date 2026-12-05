"""Fold-safety of the challenger model building blocks, on small synthetic data."""

import numpy as np
import pandas as pd
import pytest

from src import models
from src.split import ID, LABEL

SEED = 42


def test_clipper_reuses_training_bounds():
    train = pd.DataFrame({"x": np.arange(1, 101, dtype=float)})
    clipper = models.QuantileClipper(lower=0.1, upper=0.9).fit(train)
    low, high = clipper.lower_[0], clipper.upper_[0]

    new = pd.DataFrame({"x": [-1_000.0, 50.0, 1_000.0, np.nan]})
    clipped = clipper.transform(new)[:, 0]
    assert clipped[0] == low and clipped[2] == high
    assert clipped[1] == 50.0
    assert np.isnan(clipped[3])          # missing is left for the imputer
    assert (clipper.lower_[0], clipper.upper_[0]) == (low, high)


def test_category_levels_are_fixed_and_unseen_becomes_missing():
    train = pd.DataFrame({"city": ["south", "north", None, "north"]})
    levels = models.CategoryLevels().fit(train, ["city"])
    assert levels.levels_["city"] == ["north", "south"]

    new = levels.transform(pd.DataFrame({"city": ["south", "atlantis", None]}))["city"]
    assert list(new.cat.categories) == ["north", "south"]
    assert new.iloc[0] == "south"
    assert new.isna().tolist() == [False, True, True]


def test_category_levels_treat_booleans_and_none_as_text_and_missing():
    train = pd.DataFrame({"flag": pd.Series([True, False, None], dtype=object)})
    levels = models.CategoryLevels().fit(train, ["flag"])
    assert levels.levels_["flag"] == ["False", "True"]
    assert levels.transform(train)["flag"].isna().tolist() == [False, False, True]


def test_early_stopping_slice_comes_from_training_rows_only():
    rng = np.random.default_rng(SEED)
    train = pd.DataFrame({ID: np.arange(1_000), LABEL: (rng.random(1_000) < 0.1).astype(int)})
    fit_rows, stop_rows = models.split_for_early_stopping(train)

    assert set(fit_rows[ID]) | set(stop_rows[ID]) == set(train[ID])
    assert not set(fit_rows[ID]) & set(stop_rows[ID])
    assert len(stop_rows) == pytest.approx(0.15 * len(train), abs=1)
    # Stratified: the default rate of the slice matches the training rows.
    assert stop_rows[LABEL].mean() == pytest.approx(train[LABEL].mean(), abs=0.01)


def test_model_inputs_exclude_key_label_fold_and_gender():
    frame = pd.DataFrame({
        "SK_ID_CURR": [1], "TARGET": [0], "fold": [0], "CODE_GENDER": ["F"],
        "HOUR_APPR_PROCESS_START": [10], "WEEKDAY_APPR_PROCESS_START": ["MONDAY"],
        "AMT_CREDIT": [1.0], "NAME_CONTRACT_TYPE": ["Cash loans"],
    })
    numeric, categorical = models.model_inputs(frame)
    assert numeric == ["AMT_CREDIT"]
    assert categorical == ["NAME_CONTRACT_TYPE"]
