"""Explaining the frozen LightGBM: SHAP values, reason codes and their plots.

SHAP values are computed on the model's log-odds output (raw score). The Platt
calibrator applied afterwards is monotonic, so a feature that raises the
log-odds also raises the calibrated probability; only the scale differs.

Nothing here changes the scorer. Every function reads it and returns tables.
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

from src import explore

# Tolerance for the additivity check: base value + contributions = raw score.
ADDITIVITY_TOLERANCE = 1e-6
RISK_UP_COLOR = explore.DEFAULT_COLOR      # pushes the probability of default up
RISK_DOWN_COLOR = explore.REPAID_COLOR     # pushes it down


def _model_input(scorer, frame):
    """The frame exactly as the LightGBM sees it: validated, ordered, frozen category levels."""
    lightgbm = scorer.model
    return lightgbm.levels.transform(scorer.validate(frame))


def tree_explainer(scorer):
    """TreeExplainer on the frozen classifier; output is in log-odds."""
    return shap.TreeExplainer(scorer.model.classifier)


def shap_values(scorer, frame, explainer=None):
    """(contributions, base value, model input) for each row of frame.

    contributions is a DataFrame with one column per model feature and the
    frame's index. Fails if base value + contributions does not reproduce the
    model's own raw score, so a wrong explanation can never be reported.
    """
    explainer = explainer or tree_explainer(scorer)
    inputs = _model_input(scorer, frame)
    with warnings.catch_warnings():
        # shap warns that its LightGBM output format changed across versions; both are handled below.
        warnings.filterwarnings("ignore", message="LightGBM binary classifier")
        values = explainer.shap_values(inputs)
    # Some shap versions return [class 0, class 1] for binary models.
    if isinstance(values, list):
        values = values[1]
    base = float(np.ravel(explainer.expected_value)[-1])
    contributions = pd.DataFrame(values, index=frame.index, columns=scorer.features)

    raw_score = scorer.model.classifier.predict(inputs, raw_score=True)
    gap = np.abs(base + contributions.sum(axis=1).to_numpy() - raw_score).max()
    if gap > ADDITIVITY_TOLERANCE:
        raise ValueError(f"SHAP values do not add up to the model's raw score (largest gap {gap:.2e})")
    return contributions, base, inputs


def mean_abs_shap(contributions):
    """Global importance: mean absolute contribution per feature, largest first."""
    return contributions.abs().mean().sort_values(ascending=False).rename("mean_abs_shap")


# ---------------------------------------------------------------------------
# Reason codes
# ---------------------------------------------------------------------------

def reason_codes_from_values(contributions, inputs, n=3):
    """Top n features pushing each applicant's risk up, from precomputed SHAP values.

    Only positive contributions count: a reason for rejection must be
    something that made the applicant look riskier. An applicant with fewer
    than n such features gets fewer reasons. Returns one row per reason:
    the frame's index, rank, feature, the applicant's value and the
    contribution in log-odds.
    """
    rows = []
    for row_id, row in contributions.iterrows():
        up = row[row > 0].sort_values(ascending=False).head(n)
        for rank, (feature, contribution) in enumerate(up.items(), start=1):
            rows.append({"row": row_id, "rank": rank, "feature": feature,
                         "value": inputs.at[row_id, feature], "contribution": contribution})
    return pd.DataFrame(rows, columns=["row", "rank", "feature", "value", "contribution"])


def reason_codes(scorer, frame, n=3, explainer=None):
    """Top n reasons (features raising the risk) for each row of frame."""
    contributions, _, inputs = shap_values(scorer, frame, explainer)
    return reason_codes_from_values(contributions, inputs, n)


# ---------------------------------------------------------------------------
# Grouped reason codes, as shown to an applicant
# ---------------------------------------------------------------------------
# Several features often describe the same thing (three external scores and
# their mean, minimum and product). Listed one by one, such variants fill all
# three reason slots with one idea. Summing SHAP values within a group gives
# one reason per idea, with the group's full weight. SHAP values add up, so a
# group's sum is exactly that group's share of the log-odds.

def _rule(names=(), prefixes=(), suffixes=()):
    return {"names": frozenset(names), "prefixes": tuple(prefixes), "suffixes": tuple(suffixes)}


def _matches(rule, feature):
    return (feature in rule["names"] or feature.startswith(rule["prefixes"])
            or feature.endswith(rule["suffixes"]))


# (plain-language label, which features belong to it). Every model feature must
# match exactly one rule; tests check this against the frozen feature list.
REASON_GROUPS = [
    ("External credit scores", _rule(
        ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
         "ext_source_mean", "ext_source_min", "ext_source_product"])),
    ("Age", _rule(["DAYS_BIRTH", "age_years"])),
    ("Length of employment", _rule(["DAYS_EMPLOYED", "years_employed", "days_employed_anomaly_flag"])),
    ("Income type, occupation and employer", _rule(["NAME_INCOME_TYPE", "OCCUPATION_TYPE", "ORGANIZATION_TYPE"])),
    ("Loan size and terms", _rule(
        ["AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE", "credit_to_goods_price",
         "annuity_to_credit", "NAME_CONTRACT_TYPE"])),
    ("Repayments relative to income", _rule(["AMT_INCOME_TOTAL", "credit_to_income", "annuity_to_income"])),
    ("Education", _rule(["NAME_EDUCATION_TYPE"])),
    ("Family and household", _rule(["CNT_CHILDREN", "CNT_FAM_MEMBERS", "NAME_FAMILY_STATUS", "NAME_TYPE_SUITE"])),
    ("Home and car ownership", _rule(["FLAG_OWN_CAR", "OWN_CAR_AGE", "FLAG_OWN_REALTY", "NAME_HOUSING_TYPE"])),
    # Building statistics of the applicant's residence come as _AVG, _MODE and _MEDI variants.
    ("Residence building details", _rule(suffixes=["_AVG", "_MODE", "_MEDI"])),
    ("Region and address", _rule(
        ["REGION_POPULATION_RELATIVE", "REGION_RATING_CLIENT", "REGION_RATING_CLIENT_W_CITY",
         "REG_REGION_NOT_LIVE_REGION", "REG_REGION_NOT_WORK_REGION", "LIVE_REGION_NOT_WORK_REGION",
         "REG_CITY_NOT_LIVE_CITY", "REG_CITY_NOT_WORK_CITY", "LIVE_CITY_NOT_WORK_CITY"])),
    ("Contact details and record dates", _rule(
        ["FLAG_MOBIL", "FLAG_EMP_PHONE", "FLAG_WORK_PHONE", "FLAG_CONT_MOBILE", "FLAG_PHONE", "FLAG_EMAIL",
         "contact_count", "DAYS_REGISTRATION", "DAYS_ID_PUBLISH", "DAYS_LAST_PHONE_CHANGE"])),
    ("Documents provided", _rule(["document_count"], prefixes=["FLAG_DOCUMENT_"])),
    ("Defaults in social circle", _rule(suffixes=["_SOCIAL_CIRCLE"])),
    ("Recent credit bureau enquiries", _rule(prefixes=["AMT_REQ_CREDIT_BUREAU_"])),
    ("Credit bureau: overdue history", _rule(
        ["bur_max_days_overdue", "bur_total_overdue", "bb_late_month_share", "bb_worst_status"])),
    ("Credit bureau: existing loans and debt", _rule(
        ["bur_loan_count", "bur_active_count", "bur_total_debt", "bur_active_utilization",
         "bur_loans_last_12m", "bur_closed_share", "bb_months_history"])),
    ("Previous applications with Home Credit", _rule(prefixes=["prev_"])),
    ("Instalment repayment record", _rule(prefixes=["inst_"])),
    ("Arrears on point-of-sale and cash loans", _rule(prefixes=["pos_"])),
    ("Credit card use", _rule(prefixes=["cc_"])),
]
REASON_LABELS = [label for label, _ in REASON_GROUPS]

# Grouped and ungrouped contributions must agree to rounding error.
GROUPING_TOLERANCE = 1e-9


def matching_groups(feature, groups=REASON_GROUPS):
    """Labels of every group whose rule matches the feature (should be exactly one)."""
    return [label for label, rule in groups if _matches(rule, feature)]


def reason_group(feature, groups=REASON_GROUPS):
    """The plain-language group of one feature.

    A feature without a group is an error, not a silent "other": a new
    feature has to be given a label on purpose before it can be a reason.
    """
    labels = matching_groups(feature, groups)
    if len(labels) != 1:
        raise KeyError(f"{feature!r} matches {len(labels)} reason groups ({labels}); it must match exactly one")
    return labels[0]


def group_contributions(contributions, groups=REASON_GROUPS):
    """SHAP contributions summed within each reason group, one column per group.

    Checks per row that the grouped total equals the feature total, so no
    feature can be lost or counted twice by the grouping.
    """
    labels = [reason_group(feature, groups) for feature in contributions.columns]
    order = [label for label, _ in groups if label in labels]
    grouped = contributions.T.groupby(labels).sum().T[order]
    gap = (grouped.sum(axis=1) - contributions.sum(axis=1)).abs().max()
    if gap > GROUPING_TOLERANCE:
        raise ValueError(f"grouped contributions do not add up to the feature contributions (gap {gap:.2e})")
    return grouped


def top_reasons(grouped, n=3):
    """Up to n group labels per row that raised the risk, largest first.

    Only groups with a positive total count: a group whose features lowered
    the risk overall is not a reason for rejection, even if one member pushed
    up. Ties keep the order of REASON_GROUPS. Returns columns reason_1..n,
    None where a row has fewer than n such groups.
    """
    columns = [f"reason_{rank}" for rank in range(1, n + 1)]
    rows = []
    for _, row in grouped.iterrows():
        up = row[row > 0].sort_values(ascending=False, kind="stable").head(n)
        labels = list(up.index)
        rows.append(labels + [None] * (n - len(labels)))
    return pd.DataFrame(rows, index=grouped.index, columns=columns, dtype=object)


def grouped_reason_codes(scorer, frame, n=3, explainer=None):
    """Top n grouped reasons (risk-raising groups) for each row of frame."""
    contributions, _, _ = shap_values(scorer, frame, explainer)
    return top_reasons(group_contributions(contributions), n)


# ---------------------------------------------------------------------------
# Plain words for one applicant
# ---------------------------------------------------------------------------

def _shown_value(value):
    if pd.isna(value):
        return "missing"
    if isinstance(value, (float, np.floating)):
        return f"{value:,.3g}" if abs(value) < 1000 else f"{value:,.0f}"
    return str(value)


def local_drivers(contributions, inputs, row_id, n=3):
    """The n strongest features raising and lowering one applicant's risk."""
    row = contributions.loc[row_id]
    up = row[row > 0].sort_values(ascending=False).head(n)
    down = row[row < 0].sort_values().head(n)
    return up, down, inputs.loc[row_id]


def describe_local(contributions, inputs, row_id, probability, cutoff, n=3):
    """A short paragraph explaining one applicant's decision in plain words."""
    up, down, values = local_drivers(contributions, inputs, row_id, n)
    decision = "approved" if probability < cutoff else "rejected"
    listed = lambda part: "; ".join(f"{f} = {_shown_value(values[f])} ({c:+.2f})" for f, c in part.items())
    return (f"Predicted probability of default {probability:.1%} against a cutoff of {cutoff:.1%}, "
            f"so the applicant is {decision}. "
            f"Raising the risk most: {listed(up) or 'nothing'}. "
            f"Lowering it most: {listed(down) or 'nothing'}. "
            "Numbers in brackets are changes in log-odds of default.")


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_global_bar(importance, top=20, name="shap_global_bar.png"):
    """Mean absolute SHAP value of the top features."""
    shown = importance.head(top).iloc[::-1]   # largest at the top
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.barh(shown.index, shown.to_numpy(), height=0.7, color=explore.REPAID_COLOR)
    ax.set_xlabel("Mean |SHAP value| (log-odds of default)")
    ax.set_title(f"Top {top} features by mean SHAP impact on the frozen LightGBM",
                 loc="left", color=explore.TEXT_COLOR)
    explore._style_axes(ax)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=9)
    return explore._save(fig, name)


def _value_colormap():
    """Low feature values in blue, high in orange, a neutral grey between."""
    return LinearSegmentedColormap.from_list(
        "low_high", [explore.REPAID_COLOR, "#d9d9d9", explore.DEFAULT_COLOR])


def plot_beeswarm(contributions, inputs, top=20, name="shap_beeswarm.png"):
    """Every sampled applicant as a dot per feature: position = contribution, colour = feature value."""
    explanation = shap.Explanation(values=contributions.to_numpy(),
                                   data=inputs.apply(_numeric_for_colour).to_numpy(),
                                   feature_names=list(contributions.columns))
    with warnings.catch_warnings():
        # Category columns are all NaN in the colour data on purpose (drawn grey); numpy warns about that.
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        shap.plots.beeswarm(explanation, max_display=top, show=False, color=_value_colormap(),
                            plot_size=(9, 8))
    fig = plt.gcf()
    ax = plt.gca()
    ax.set_xlabel("SHAP value (change in log-odds of default)")
    ax.set_title("How each feature moves individual predictions", loc="left", color=explore.TEXT_COLOR)
    return explore._save(fig, name)


def _numeric_for_colour(column):
    # Category columns have no low or high; their codes would colour arbitrarily, so leave them grey.
    if isinstance(column.dtype, pd.CategoricalDtype):
        return pd.Series(np.nan, index=column.index)
    return column.astype(float)


def plot_local(contributions, inputs, row_id, base, probability, title, name, n=10):
    """The n largest contributions for one applicant, from the average prediction to theirs."""
    row = contributions.loc[row_id]
    shown = row.reindex(row.abs().sort_values(ascending=False).index[:n])
    rest = row.drop(shown.index).sum()
    labels = [f"{f} = {_shown_value(inputs.at[row_id, f])}" for f in shown.index]
    labels.append(f"{len(row) - n} other features")
    values = np.append(shown.to_numpy(), rest)[::-1]
    labels = labels[::-1]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = [RISK_UP_COLOR if v > 0 else RISK_DOWN_COLOR for v in values]
    ax.barh(labels, values, height=0.7, color=colors)
    ax.axvline(0, color=explore.AXIS_COLOR, linewidth=1)
    ax.set_xlabel(f"Change in log-odds of default (average applicant: {base:+.2f})")
    ax.set_title(f"{title}: predicted default probability {probability:.1%}",
                 loc="left", color=explore.TEXT_COLOR)
    # A two-entry legend says what the colours mean; the bar direction carries the same message.
    ax.legend(handles=[Patch(color=RISK_UP_COLOR, label="raises risk"),
                       Patch(color=RISK_DOWN_COLOR, label="lowers risk")],
              frameon=False, labelcolor=explore.TEXT_COLOR)
    explore._style_axes(ax)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=9)
    return explore._save(fig, name)
