"""Weight of evidence (WOE) binning for the scorecard.

WOEBinner learns bins from training data only (quantile edges for numeric
columns, a list of common levels for categoricals) and stores them. transform()
reapplies the stored bins unchanged, so a held-out fold, the holdout or a
single applicant in the app are all binned exactly the way training data was.

Sign convention: WOE = ln(share of bads / share of goods). A positive WOE marks
a bin with more risk than average, so in the logistic regression every
coefficient should come out positive.
"""

import numpy as np
import pandas as pd

MISSING = "missing"
OTHER = "other"


class WOEBinner:
    def __init__(self, max_bins=8, rare_share=0.01, smoothing=0.5):
        self.max_bins = max_bins
        self.rare_share = rare_share
        # Added to the bad and good count of every bin, so a bin with no bads
        # (or no goods) gets a large but finite WOE instead of infinity.
        self.smoothing = smoothing

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, X, y, numeric=(), categorical=()):
        y = pd.Series(np.asarray(y), index=X.index)
        self.edges_ = {}
        self.levels_ = {}
        self.skipped_ = []

        for column in numeric:
            values = X[column].astype(float)
            if self._is_uninformative(values):
                self.skipped_.append(column)
            else:
                self.edges_[column] = self._quantile_edges(values)

        for column in categorical:
            values = X[column]
            if self._is_uninformative(values):
                self.skipped_.append(column)
            else:
                self.levels_[column] = self._common_levels(values)

        self.features_ = list(self.edges_) + list(self.levels_)
        self.tables_ = {column: self._woe_table(column, X[column], y) for column in self.features_}
        self.iv_ = pd.Series({column: table["iv"].sum() for column, table in self.tables_.items()},
                             name="iv", dtype=float)
        return self

    @staticmethod
    def _is_uninformative(values):
        """True for an all-missing column, or one value with no missing rows.

        A column with one value plus missing rows is kept: present versus
        missing can still separate risk.
        """
        distinct = values.nunique(dropna=True)
        return distinct == 0 or (distinct == 1 and values.notna().all())

    def _quantile_edges(self, values):
        """Inner bin edges at the 1/8, 2/8, ... quantiles of the training values.

        Repeated quantiles (common with counts and flags) collapse, which gives
        fewer bins. Edges at or above the maximum are dropped so the top bin is
        never empty. The outer bins are open-ended, so any future value,
        however extreme, falls into a stored bin.
        """
        present = values.dropna()
        quantiles = present.quantile(np.arange(1, self.max_bins) / self.max_bins).to_numpy()
        edges = np.unique(quantiles)
        return edges[edges < present.max()]

    def _common_levels(self, values):
        """Levels covering at least `rare_share` of training rows; the rest become "other"."""
        shares = values.dropna().astype(str).value_counts() / len(values)
        return sorted(shares[shares >= self.rare_share].index)

    # ------------------------------------------------------------------
    # Binning
    # ------------------------------------------------------------------

    def _bin_names(self, column):
        """Every bin a column can produce, in display order (missing last)."""
        if column in self.edges_:
            bounds = np.concatenate([[-np.inf], self.edges_[column], [np.inf]])
            names = [f"({lo:.4g}, {hi:.4g}]" for lo, hi in zip(bounds[:-1], bounds[1:])]
        else:
            names = list(self.levels_[column]) + [OTHER]
        return names + [MISSING]

    def _assign_bins(self, column, values):
        """Bin name for each value, using only the stored edges or levels."""
        names = self._bin_names(column)
        if column in self.edges_:
            values = values.astype(float)
            # side="left" puts a value equal to an edge in the bin that ends there: (lo, hi].
            index = np.searchsorted(self.edges_[column], values.to_numpy(), side="left")
            bins = pd.Series(np.array(names[:-1], dtype=object)[index], index=values.index)
        else:
            text = values.astype(str)
            bins = text.where(text.isin(self.levels_[column]), OTHER)
        return bins.where(values.notna(), MISSING)

    def _woe_table(self, column, values, y):
        """Rows, bads, goods, bad rate, WOE and IV contribution for each bin.

        Bins with no rows get WOE 0 (neutral): with nothing observed, the
        smoothing alone would otherwise invent a WOE for them.
        """
        bins = self._assign_bins(column, values)
        counts = pd.crosstab(bins, y).reindex(index=self._bin_names(column), columns=[0, 1], fill_value=0)
        table = pd.DataFrame({"rows": counts.sum(axis=1), "bads": counts[1], "goods": counts[0]})
        table.index.name = "bin"
        table["bad_rate"] = table["bads"] / table["rows"].replace(0, np.nan)

        used = table["rows"] > 0
        k = self.smoothing
        bad_share = (table["bads"] + k) / (table.loc[used, "bads"].sum() + k * used.sum())
        good_share = (table["goods"] + k) / (table.loc[used, "goods"].sum() + k * used.sum())
        table["woe"] = np.where(used, np.log(bad_share / good_share), 0.0)
        table["iv"] = np.where(used, (bad_share - good_share) * table["woe"], 0.0)
        return table

    # ------------------------------------------------------------------
    # Applying stored bins
    # ------------------------------------------------------------------

    def bin_labels(self, X, features=None):
        features = self.features_ if features is None else features
        return pd.DataFrame({c: self._assign_bins(c, X[c]) for c in features}, index=X.index)

    def transform(self, X, features=None):
        """WOE value for each row and feature, from the stored tables only."""
        features = self.features_ if features is None else features
        return pd.DataFrame(
            {c: self._assign_bins(c, X[c]).map(self.tables_[c]["woe"]).astype(float) for c in features},
            index=X.index,
        )

    def information_value(self, X, y, features=None):
        """IV of each feature on new data, binned with the stored bins.

        Used for the stability check: the bins stay fixed and only the counts
        come from the new sample.
        """
        features = self.features_ if features is None else features
        y = pd.Series(np.asarray(y), index=X.index)
        return pd.Series({c: self._woe_table(c, X[c], y)["iv"].sum() for c in features}, dtype=float)

    def bad_rate_trend(self, features=None):
        """Does the bad rate move steadily across ordered numeric bins?

        A diagnostic only. The missing bin and empty bins are left out, since
        they have no place in the order. Categorical bins have no order.
        """
        features = self.features_ if features is None else features
        rows = []
        for column in features:
            if column not in self.edges_:
                rows.append({"feature": column, "bins": len(self.levels_[column]) + 1,
                             "trend": "not applicable (categorical)", "direction_changes": np.nan})
                continue
            rates = self.tables_[column].drop(index=MISSING)["bad_rate"].dropna()
            steps = np.sign(np.diff(rates.to_numpy()))
            steps = steps[steps != 0]
            changes = int((steps[1:] != steps[:-1]).sum())
            if len(rates) < 2:
                trend = "single bin"
            elif len(steps) == 0:
                trend = "flat"
            elif changes == 0:
                trend = "increasing" if steps[0] > 0 else "decreasing"
            else:
                trend = "not monotonic"
            rows.append({"feature": column, "bins": len(rates), "trend": trend, "direction_changes": changes})
        return pd.DataFrame(rows).set_index("feature")
