"""Exploration and data quality checks on the development set.

Every function takes the development set (from src.split.load_development_set)
and only describes it. Nothing here changes the data or learns anything that
a model later uses.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

LABEL = "TARGET"
NOT_FEATURES = ["SK_ID_CURR", "TARGET", "fold"]
MISSING_LEVEL = "(missing)"

# Fixed age bands, chosen by hand rather than from the data, so they mean the
# same thing in every step (the fairness check in Step 7 reuses them).
AGE_BAND_EDGES = [20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70]

# Chart colours: one fixed colour per class, used the same way in every plot.
REPAID_COLOR = "#257de0"
DEFAULT_COLOR = "#f47230"
TEXT_COLOR = "#191919"
MUTED_TEXT_COLOR = "#666666"
GRID_COLOR = "#e7e7e7"
AXIS_COLOR = "#c2c2c2"


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def numeric_features(dev):
    """Numeric columns that are candidate predictors (no key, label or fold)."""
    return [c for c in dev.select_dtypes("number").columns if c not in NOT_FEATURES]


def categorical_features(dev):
    return [c for c in dev.columns if c not in NOT_FEATURES and c not in numeric_features(dev)]


def missing_share_table(dev):
    """Share of NULLs per column, largest first, with the row count behind it."""
    missing = dev.drop(columns=NOT_FEATURES).isna()
    table = pd.DataFrame({"missing_rows": missing.sum(), "missing_share": missing.mean()})
    return table.sort_values("missing_share", ascending=False)


def data_quality_checks(dev):
    """Count rows hit by each known sentinel, impossible or implausible value.

    Thresholds are round numbers chosen by reading the column definitions,
    not fitted to the data. They mark rows worth a decision, not rows to drop.
    """
    days_columns = [c for c in dev.columns if c.startswith("DAYS_")]
    checks = [
        ("DAYS_EMPLOYED was the 365243 placeholder (already set to NULL)",
         dev["days_employed_anomaly_flag"] == 1),
        ("A DAYS_* column is positive (after the application date)",
         (dev[days_columns] > 0).any(axis=1)),
        ("DAYS_LAST_PHONE_CHANGE is 0 (phone changed on application day)",
         dev["DAYS_LAST_PHONE_CHANGE"] == 0),
        ("CODE_GENDER is XNA (unknown)", dev["CODE_GENDER"] == "XNA"),
        ("NAME_FAMILY_STATUS is Unknown", dev["NAME_FAMILY_STATUS"] == "Unknown"),
        ("ORGANIZATION_TYPE is XNA (unknown)", dev["ORGANIZATION_TYPE"] == "XNA"),
        ("AMT_INCOME_TOTAL above 10 million", dev["AMT_INCOME_TOTAL"] > 10_000_000),
        ("CNT_CHILDREN above 6", dev["CNT_CHILDREN"] > 6),
        ("OWN_CAR_AGE above 60 years", dev["OWN_CAR_AGE"] > 60),
        ("OBS_30_CNT_SOCIAL_CIRCLE above 50", dev["OBS_30_CNT_SOCIAL_CIRCLE"] > 50),
        ("AMT_REQ_CREDIT_BUREAU_QRT above 20 enquiries", dev["AMT_REQ_CREDIT_BUREAU_QRT"] > 20),
        ("credit_to_goods_price above 2 (credit twice the goods price)",
         dev["credit_to_goods_price"] > 2),
        ("bur_total_debt below 0", dev["bur_total_debt"] < 0),
        ("bur_active_utilization below 0", dev["bur_active_utilization"] < 0),
        ("bur_active_utilization above 1.5", dev["bur_active_utilization"] > 1.5),
        ("bur_max_days_overdue above 365", dev["bur_max_days_overdue"] > 365),
        ("pos_max_dpd above 365", dev["pos_max_dpd"] > 365),
        ("pos_max_dpd above 1,000", dev["pos_max_dpd"] > 1000),
        ("inst_max_days_late above 365", dev["inst_max_days_late"] > 365),
        ("inst_paid_to_due_ratio above 2 (paid over twice what was due)",
         dev["inst_paid_to_due_ratio"] > 2),
        ("cc_mean_utilization below 0", dev["cc_mean_utilization"] < 0),
        ("cc_mean_utilization above 1.5", dev["cc_mean_utilization"] > 1.5),
    ]
    rows = [
        {"check": name, "rows": int(mask.sum()), "share": mask.mean(),
         "default_rate": dev.loc[mask, LABEL].mean() if mask.any() else np.nan}
        for name, mask in checks
    ]
    return pd.DataFrame(rows)


def outlier_table(dev, columns=None):
    """Percentiles and tail size per numeric column, heaviest right tail first.

    tail_ratio = max / p99 shows how far the largest value sits from the bulk;
    a large ratio means a long tail that linear models would need to handle.
    """
    columns = columns or numeric_features(dev)
    quantiles = dev[columns].quantile([0.0, 0.01, 0.5, 0.99, 1.0]).T
    quantiles.columns = ["min", "p1", "p50", "p99", "max"]
    quantiles["rows_above_p99"] = (dev[columns] > quantiles["p99"]).sum()
    # Columns whose p99 is 0 or negative would give a meaningless ratio.
    quantiles["tail_ratio"] = quantiles["max"] / quantiles["p99"].where(quantiles["p99"] > 0)
    return quantiles.sort_values("tail_ratio", ascending=False)


def near_constant_columns(dev, threshold=0.99):
    """Columns where one value (NULL counted as a value) covers at least `threshold` of rows."""
    rows = []
    for column in dev.columns.drop(NOT_FEATURES):
        top_share = dev[column].value_counts(dropna=False, normalize=True).iloc[0]
        if top_share >= threshold:
            rows.append({"column": column, "top_value_share": top_share})
    return pd.DataFrame(rows).sort_values("top_value_share", ascending=False)


def categorical_levels(dev, rare_share=0.01):
    """Number of levels, missing share and rare levels (below `rare_share`) per categorical."""
    rows = []
    for column in categorical_features(dev):
        shares = dev[column].value_counts(normalize=True)
        rare = shares[shares < rare_share]
        rows.append({
            "column": column,
            "levels": len(shares),
            "missing_share": dev[column].isna().mean(),
            "rare_levels": len(rare),
            "rare_rows": int((dev[column].isin(rare.index)).sum()),
            "smallest_level": f"{shares.index[-1]} ({int(shares.iloc[-1] * len(dev))})",
        })
    return pd.DataFrame(rows).sort_values("levels", ascending=False)


def age_band(dev):
    """Fixed age bands as an ordered categorical, e.g. '25-30'."""
    labels = [f"{lo}-{hi}" for lo, hi in zip(AGE_BAND_EDGES[:-1], AGE_BAND_EDGES[1:])]
    return pd.cut(dev["age_years"], bins=AGE_BAND_EDGES, labels=labels, right=False)


def default_rate_by_group(dev, group):
    """Applicants, defaults and default rate per level of a column or Series.

    Missing values get their own group, because "not reported" is often a
    different population from any reported level.
    """
    if isinstance(group, str):
        group = dev[group]
    if isinstance(group.dtype, pd.CategoricalDtype):
        keys = group.cat.add_categories([MISSING_LEVEL]).fillna(MISSING_LEVEL)
    else:
        keys = group.astype("object").where(group.notna(), MISSING_LEVEL)
    table = dev[LABEL].groupby(keys, observed=True).agg(applicants="size", defaults="sum")
    table["default_rate"] = table["defaults"] / table["applicants"]
    table["share_of_applicants"] = table["applicants"] / len(dev)
    return table


def target_correlations(dev, top=20):
    """Spearman correlation of each numeric feature with TARGET, strongest first.

    Spearman uses ranks, so the long tails found above do not dominate it.
    Each pair uses the rows where the feature is present.
    """
    correlations = dev[numeric_features(dev)].corrwith(dev[LABEL], method="spearman")
    table = correlations.to_frame("spearman_with_target")
    table["abs"] = table["spearman_with_target"].abs()
    return table.sort_values("abs", ascending=False).drop(columns="abs").head(top)


def high_correlation_pairs(dev, threshold=0.9):
    """Feature pairs with absolute rank correlation above `threshold`.

    Each column is ranked once over its present values, then pairs are
    correlated on the rows where both are present. This is a close and much
    faster stand-in for re-ranking every pair, which is enough to find
    near-duplicate columns.
    """
    ranks = dev[numeric_features(dev)].rank()
    matrix = ranks.corr()
    # Keep each pair once (upper triangle) and drop the diagonal.
    upper = matrix.where(np.triu(np.ones(matrix.shape, dtype=bool), k=1))
    pairs = upper.stack().rename("spearman").reset_index()
    pairs.columns = ["feature_a", "feature_b", "spearman"]
    pairs = pairs[pairs["spearman"].abs() > threshold]
    return pairs.reindex(pairs["spearman"].abs().sort_values(ascending=False).index)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _style_axes(ax):
    """Quiet axes: light grid behind the data, no top or right frame."""
    ax.grid(axis="both", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(AXIS_COLOR)
    ax.tick_params(colors=MUTED_TEXT_COLOR, labelcolor=TEXT_COLOR)
    ax.xaxis.label.set_color(MUTED_TEXT_COLOR)
    ax.yaxis.label.set_color(MUTED_TEXT_COLOR)


def _save(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / name, dpi=150, bbox_inches="tight", facecolor="white")
    return fig


def _overall_rate_line(ax, rate, vertical=False):
    """Dashed reference line at the overall default rate, labelled in plain text."""
    if vertical:
        ax.axvline(rate, color=MUTED_TEXT_COLOR, linestyle="--", linewidth=1)
    else:
        ax.axhline(rate, color=MUTED_TEXT_COLOR, linestyle="--", linewidth=1)


def _class_legend(ax):
    ax.legend(frameon=False, labelcolor=TEXT_COLOR)


def plot_default_rate_by_age_band(dev):
    table = default_rate_by_group(dev, age_band(dev))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    positions = np.arange(len(table))
    ax.bar(positions, table["default_rate"], width=0.7, color=REPAID_COLOR)
    for x, (rate, n) in enumerate(zip(table["default_rate"], table["applicants"])):
        ax.text(x, rate + 0.002, f"{rate:.1%}", ha="center", va="bottom", color=TEXT_COLOR, fontsize=9)
    ax.set_xticks(positions, [f"{band}\nn={n:,}" for band, n in zip(table.index, table["applicants"])],
                  fontsize=8)
    _overall_rate_line(ax, dev[LABEL].mean())
    ax.text(len(table) - 0.5, dev[LABEL].mean(), f"overall {dev[LABEL].mean():.1%}",
            ha="right", va="bottom", color=MUTED_TEXT_COLOR, fontsize=9)
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Age band (years)")
    ax.set_ylabel("Default rate")
    ax.set_title("Default rate falls steadily with age", loc="left", color=TEXT_COLOR)
    _style_axes(ax)
    ax.grid(axis="x", visible=False)
    return _save(fig, "default_rate_by_age_band.png")


def _class_histograms(ax, dev, column, bins):
    """Density histograms of one column for repaid and defaulted applicants."""
    for label, name, color in [(0, "Repaid", REPAID_COLOR), (1, "Defaulted", DEFAULT_COLOR)]:
        values = dev.loc[dev[LABEL] == label, column].dropna()
        ax.hist(values, bins=bins, density=True, histtype="step", linewidth=2,
                color=color, label=f"{name} (median {values.median():.2f})")


def plot_ext_sources_by_target(dev):
    columns = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    bins = np.linspace(0, 1, 41)
    for ax, column in zip(axes, columns):
        _class_histograms(ax, dev, column, bins)
        missing = dev[column].isna().mean()
        ax.set_title(f"{column} ({missing:.0%} missing)", loc="left", color=TEXT_COLOR, fontsize=10)
        ax.set_xlabel("Score")
        _style_axes(ax)
        _class_legend(ax)
    axes[0].set_ylabel("Density")
    fig.suptitle("Defaulters have lower external scores on all three sources",
                 x=0.01, ha="left", color=TEXT_COLOR)
    fig.tight_layout()
    return _save(fig, "ext_sources_by_target.png")


def plot_top_missing_shares(dev, top=30):
    table = missing_share_table(dev).head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 9))
    ax.barh(table.index, table["missing_share"], height=0.7, color=REPAID_COLOR)
    for y, share in enumerate(table["missing_share"]):
        ax.text(share + 0.005, y, f"{share:.0%}", va="center", color=TEXT_COLOR, fontsize=8)
    ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlim(0, 1)
    ax.tick_params(axis="y", labelsize=8)
    ax.set_xlabel("Share of development applicants with no value")
    ax.set_title(f"Top {top} columns by missing share", loc="left", color=TEXT_COLOR)
    _style_axes(ax)
    ax.grid(axis="y", visible=False)
    return _save(fig, "top30_missing_shares.png")


def _default_rate_bars(ax, dev, column, title):
    table = default_rate_by_group(dev, column).sort_values("default_rate")
    positions = np.arange(len(table))
    ax.barh(positions, table["default_rate"], height=0.7, color=REPAID_COLOR)
    for y, (rate, n) in enumerate(zip(table["default_rate"], table["applicants"])):
        # White box so the label stays readable where it crosses the reference line.
        ax.text(rate + 0.003, y, f"{rate:.1%}", va="center", color=TEXT_COLOR, fontsize=8,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.set_yticks(positions, [f"{level} (n={n:,})" for level, n in zip(table.index, table["applicants"])],
                  fontsize=8)
    _overall_rate_line(ax, dev[LABEL].mean(), vertical=True)
    ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Default rate (dashed line: overall)")
    ax.set_title(title, loc="left", color=TEXT_COLOR, fontsize=10)
    _style_axes(ax)
    ax.grid(axis="y", visible=False)


def plot_default_rate_by_income_and_education(dev):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    _default_rate_bars(axes[0], dev, "NAME_INCOME_TYPE", "By income type")
    _default_rate_bars(axes[1], dev, "NAME_EDUCATION_TYPE", "By education")
    fig.suptitle("Default rate by income type and education (groups under 100 applicants are noisy)",
                 x=0.01, ha="left", color=TEXT_COLOR)
    fig.tight_layout()
    return _save(fig, "default_rate_by_income_type_and_education.png")


def plot_credit_to_income_by_target(dev, display_max=15):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    # Wide bins, because credit and income are mostly round amounts and narrow bins look jagged.
    bins = np.linspace(0, display_max, 31)
    _class_histograms(ax, dev, "credit_to_income", bins)
    hidden = (dev["credit_to_income"] > display_max).mean()
    ax.set_xlim(0, display_max)
    ax.set_xlabel("Credit amount / annual income")
    ax.set_ylabel("Density")
    ax.set_title("Credit to income ratio barely separates the two outcomes\n"
                 f"(axis cut at {display_max}; {hidden:.1%} of applicants lie beyond)",
                 loc="left", color=TEXT_COLOR, fontsize=10)
    _style_axes(ax)
    _class_legend(ax)
    return _save(fig, "credit_to_income_by_target.png")
