"""Monitoring diagnostics: population stability (PSI), a drift demo and fairness.

These only describe the frozen model's inputs and decisions. Nothing here is
fed back into features, the model, the calibration or the cutoff.

PSI compares the distribution of one variable in a current population with a
reference population, over bins fixed on the reference:
    PSI = sum over bins of (current share - reference share) * ln(current share / reference share)
Rule of thumb: below 0.10 stable, 0.10 to 0.25 moderate shift, above 0.25 major shift.
"""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import explore

N_PSI_BINS = 10
# An empty bin would make ln(share) infinite; floor every share at this value instead.
PSI_SHARE_FLOOR = 1e-4
PSI_BANDS = [(0.10, "stable"), (0.25, "moderate shift"), (np.inf, "major shift")]
MISSING_BIN = "missing"
UNSEEN_BIN = "unseen level"

SEED = 42
N_BOOTSTRAP = 1_000


# ---------------------------------------------------------------------------
# PSI
# ---------------------------------------------------------------------------

@dataclass
class PSIBins:
    """Bins learned once on the reference data and reapplied unchanged."""
    edges: np.ndarray | None = None   # numeric: inner cut points
    levels: list | None = None        # categorical: reference levels

    def assign(self, values):
        """Bin label for every value; missing always gets its own bin."""
        values = pd.Series(values)
        missing = values.isna()
        if self.edges is not None:
            # Open outer bins, so values outside the reference range still land somewhere.
            codes = np.searchsorted(self.edges, values.to_numpy(dtype=float), side="right")
            labels = pd.Series([f"bin {c + 1:02d}" for c in codes], index=values.index)
        else:
            text = values.astype(str)
            labels = text.where(text.isin(self.levels), UNSEEN_BIN)
        return labels.where(~missing, MISSING_BIN)


def psi_bins(reference, n_bins=N_PSI_BINS):
    """Quantile bins for numeric data, one bin per level for anything else.

    Quantile edges are deduplicated, so a column with many ties gets fewer,
    not empty, bins.
    """
    reference = pd.Series(reference)
    if pd.api.types.is_numeric_dtype(reference) and not pd.api.types.is_bool_dtype(reference):
        present = reference.dropna().to_numpy(dtype=float)
        if len(present) == 0:
            return PSIBins(edges=np.array([]))
        inner = np.quantile(present, np.linspace(0, 1, n_bins + 1)[1:-1])
        return PSIBins(edges=np.unique(inner))
    return PSIBins(levels=sorted(reference.dropna().astype(str).unique()))


def psi(reference, current, bins=None):
    """(PSI, per-bin table) of current against reference, with bins fixed on reference."""
    bins = bins or psi_bins(reference)
    ref_share = bins.assign(reference).value_counts(normalize=True)
    cur_share = bins.assign(current).value_counts(normalize=True)
    table = pd.DataFrame({"reference": ref_share, "current": cur_share}).fillna(0.0).sort_index()
    floored = table.clip(lower=PSI_SHARE_FLOOR)
    table["psi"] = (floored["current"] - floored["reference"]) * np.log(floored["current"] / floored["reference"])
    return float(table["psi"].sum()), table


def psi_band(value):
    return next(label for limit, label in PSI_BANDS if value < limit)


def psi_table(reference, current, columns):
    """PSI, band and missing share in each population, one row per column."""
    rows = []
    for column in columns:
        value, _ = psi(reference[column], current[column])
        rows.append({"feature": column, "psi": value, "band": psi_band(value),
                     "missing_reference": reference[column].isna().mean(),
                     "missing_current": current[column].isna().mean()})
    return pd.DataFrame(rows).set_index("feature")


def plot_psi(table, title, name):
    """Horizontal bars of PSI per variable with the two rule-of-thumb lines."""
    shown = table.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(shown) + 1.6))
    ax.barh(shown.index, shown["psi"], height=0.7, color=explore.REPAID_COLOR)
    for limit, label in PSI_BANDS[:-1]:
        ax.axvline(limit, color=explore.MUTED_TEXT_COLOR, linestyle="--", linewidth=1)
        ax.text(limit, 1.0, f" {limit:.2f}", transform=ax.get_xaxis_transform(),
                color=explore.MUTED_TEXT_COLOR, va="bottom", fontsize=9)
    ax.set_xlim(0, max(0.3, shown["psi"].max() * 1.1))
    ax.set_xlabel("PSI (below 0.10 stable, 0.10 to 0.25 moderate, above 0.25 major)")
    ax.set_title(title, loc="left", color=explore.TEXT_COLOR, pad=18)
    explore._style_axes(ax)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=9)
    return explore._save(fig, name)


# ---------------------------------------------------------------------------
# Simulated drift
# ---------------------------------------------------------------------------

INCOME_SHIFT = 1.20
BLANKED_FEATURE = "EXT_SOURCE_3"
BLANKED_SHARE = 0.30


def simulate_drift(frame, seed=SEED):
    """A copy of frame with two made-up problems, for showing what PSI catches.

    1. Every income is 20% higher (for example a currency or reporting change).
       The two ratios built on income are recomputed so the copy stays consistent.
    2. EXT_SOURCE_3 is blanked for a random 30% of applicants (a failing data
       feed). The three combined external-score features are recomputed with
       the same rules as sql/application.sql.
    """
    drifted = frame.copy()
    drifted["AMT_INCOME_TOTAL"] = drifted["AMT_INCOME_TOTAL"] * INCOME_SHIFT
    income = drifted["AMT_INCOME_TOTAL"].replace(0, np.nan)   # NULLIF, as in the SQL
    drifted["credit_to_income"] = drifted["AMT_CREDIT"] / income
    drifted["annuity_to_income"] = drifted["AMT_ANNUITY"] / income

    rng = np.random.default_rng(seed)
    blank = rng.random(len(drifted)) < BLANKED_SHARE
    drifted.loc[blank, BLANKED_FEATURE] = np.nan
    sources = drifted[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    drifted["ext_source_mean"] = sources.mean(axis=1)                 # mean of the available sources
    drifted["ext_source_min"] = sources.min(axis=1)                   # min of the available sources
    drifted["ext_source_product"] = sources.prod(axis=1, min_count=3)  # NULL unless all three exist
    return drifted


# ---------------------------------------------------------------------------
# Fairness
# ---------------------------------------------------------------------------

# Fixed age bands, chosen before looking at results. Broader than the 5-year
# exploration bands so each fairness group has enough defaulters to measure.
AGE_BAND_EDGES = [0, 30, 40, 50, 60, 200]
AGE_BAND_LABELS = ["under 30", "30-39", "40-49", "50-59", "60 and over"]


def age_band(age_years):
    return pd.cut(age_years, bins=AGE_BAND_EDGES, labels=AGE_BAND_LABELS, right=False)


def decision_rates(y, approve):
    """Approval, default among approved, default capture and false rejection rates.

    - default capture rate: share of defaulters the policy rejects (higher is better);
    - false rejection rate: share of repayers the policy rejects (lower is better).
    """
    y, approve = np.asarray(y, dtype=bool), np.asarray(approve, dtype=bool)
    reject = ~approve
    safe_mean = lambda values: values.mean() if len(values) else np.nan
    return {"approval_rate": approve.mean(),
            "default_rate_approved": safe_mean(y[approve]),
            "default_capture_rate": safe_mean(reject[y]),
            "false_rejection_rate": safe_mean(reject[~y])}


def fairness_table(y, approve, groups, n_boot=N_BOOTSTRAP, seed=SEED, level=0.95):
    """Decision rates per group, with group sizes and bootstrap intervals.

    Rows are resampled within each group, so every interval reflects that
    group's own size: small groups get wide intervals.
    """
    frame = pd.DataFrame({"y": np.asarray(y, dtype=bool), "approve": np.asarray(approve, dtype=bool)})
    # .array keeps an ordered categorical (age bands) in its own order rather than alphabetical.
    frame["group"] = pd.Series(groups).array
    rng = np.random.default_rng(seed)
    tail = (1 - level) / 2
    rows = []
    for group, part in frame.groupby("group", sort=True, observed=True):
        y_part, approve_part = part["y"].to_numpy(), part["approve"].to_numpy()
        estimate = decision_rates(y_part, approve_part)
        draws = []
        for _ in range(n_boot):
            rows_drawn = rng.integers(0, len(part), len(part))
            draws.append(decision_rates(y_part[rows_drawn], approve_part[rows_drawn]))
        draws = pd.DataFrame(draws)
        row = {"group": group, "applicants": len(part), "defaults": int(y_part.sum())}
        for metric, value in estimate.items():
            row[metric] = value
            row[f"{metric}_low"] = draws[metric].quantile(tail)
            row[f"{metric}_high"] = draws[metric].quantile(1 - tail)
        rows.append(row)
    return pd.DataFrame(rows).set_index("group")


def plot_fairness(tables, metrics, name):
    """One panel per metric; groups of each attribute as dots with 95% intervals."""
    labels = {"approval_rate": "Approval rate", "default_rate_approved": "Default rate among approved",
              "default_capture_rate": "Default capture rate", "false_rejection_rate": "False rejection rate"}
    combined = pd.concat(tables, names=["attribute", "group"])
    positions = np.arange(len(combined))[::-1]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 0.42 * len(combined) + 1.6),
                             sharey=True)
    for ax, metric in zip(axes, metrics):
        values = combined[metric]
        errors = [values - combined[f"{metric}_low"], combined[f"{metric}_high"] - values]
        ax.errorbar(values, positions, xerr=errors, fmt="o", markersize=7, color=explore.REPAID_COLOR,
                    ecolor=explore.REPAID_COLOR, elinewidth=2, capsize=0)
        ax.set_title(labels[metric], loc="left", color=explore.TEXT_COLOR, fontsize=11)
        # Narrow ranges need a decimal, or neighbouring ticks round to the same label.
        span = combined[f"{metric}_high"].max() - combined[f"{metric}_low"].min()
        ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=1 if span < 0.05 else 0))
        explore._style_axes(ax)
        ax.grid(axis="y", visible=False)
    group_labels = [f"{group} ({attribute}, n={n:,})" for (attribute, group), n
                    in zip(combined.index, combined["applicants"])]
    axes[0].set_yticks(positions, group_labels, fontsize=9)
    fig.suptitle("Holdout decisions by group, with 95% bootstrap intervals",
                 x=0.01, ha="left", color=explore.TEXT_COLOR)
    fig.tight_layout()
    return explore._save(fig, name)
