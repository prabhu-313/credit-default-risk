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
