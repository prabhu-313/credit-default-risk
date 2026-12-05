"""PSI behaviour on synthetic samples with known shifts."""

import numpy as np
import pandas as pd
import pytest

from src import monitor

SEED = 42
N = 20_000


@pytest.fixture(scope="module")
def reference():
    return pd.Series(np.random.default_rng(SEED).normal(0, 1, N))


def _blank(values, share, seed=SEED):
    """A copy with a random share of values set to missing."""
    blanked = values.copy()
    rows = np.random.default_rng(seed).choice(len(values), int(share * len(values)), replace=False)
    blanked.iloc[rows] = np.nan
    return blanked


def test_identical_samples_give_zero(reference):
    value, _ = monitor.psi(reference, reference)
    assert value == pytest.approx(0, abs=1e-12)


def test_new_sample_from_the_same_distribution_is_stable(reference):
    fresh = pd.Series(np.random.default_rng(SEED + 1).normal(0, 1, N))
    value, _ = monitor.psi(reference, fresh)
    assert value < 0.01
    assert monitor.psi_band(value) == "stable"


def test_psi_rises_with_the_size_of_a_shift(reference):
    values = [monitor.psi(reference, reference + shift)[0] for shift in (0.0, 0.1, 0.25, 0.5, 1.0)]
    assert values == sorted(values) and len(set(values)) == len(values)
    assert monitor.psi_band(values[-1]) == "major shift"


def test_psi_rises_with_the_share_of_blanked_values(reference):
    values = [monitor.psi(reference, _blank(reference, share))[0] for share in (0.0, 0.05, 0.15, 0.3)]
    assert values == sorted(values) and len(set(values)) == len(values)


def test_blanked_values_land_in_the_missing_bin(reference):
    _, table = monitor.psi(reference, _blank(reference, 0.3))
    assert table.at[monitor.MISSING_BIN, "reference"] == 0
    assert table.at[monitor.MISSING_BIN, "current"] == pytest.approx(0.3)
    # The missing bin carries most of the PSI: the other bins only shrink in proportion.
    assert table["psi"].idxmax() == monitor.MISSING_BIN


def test_empty_bins_keep_psi_finite(reference):
    # Every current value above the reference range: nine of ten bins are empty.
    value, table = monitor.psi(reference, pd.Series(np.full(1_000, 10.0)))
    assert np.isfinite(value) and value > 0.25
    assert np.isfinite(table["psi"]).all()


def test_bins_are_fixed_on_the_reference(reference):
    bins = monitor.psi_bins(reference)
    edges = bins.edges.copy()
    monitor.psi(reference, reference + 2, bins=bins)
    np.testing.assert_array_equal(bins.edges, edges)
    assert len(edges) == monitor.N_PSI_BINS - 1


def test_unseen_category_gets_its_own_bin():
    reference = pd.Series(["a", "b"] * 500)
    current = pd.Series(["a", "b", "c", "c"] * 250)
    value, table = monitor.psi(reference, current)
    assert table.at[monitor.UNSEEN_BIN, "current"] == pytest.approx(0.5)
    assert value > 0.25
