"""Evaluation metrics, calibration and the bootstrap, on (label, probability) pairs.

Everything here takes plain arrays, so the same functions serve the
development out-of-fold predictions (Step 5) and the single holdout run
(Step 6).
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             roc_auc_score, roc_curve)

from src import explore
from src.split import LABEL, SEED

# Probabilities are kept this far from 0 and 1 before taking log-odds, so a
# model that outputs exactly 0 or 1 cannot produce an infinite value.
PROB_EPSILON = 1e-6
N_BOOTSTRAP = 1_000

# One fixed colour per model in every chart, in the order the models are listed.
MODEL_COLORS = {"scorecard": "#257de0", "logistic": "#0f9d76", "lightgbm": "#f47230"}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def ks_statistic(y, prob):
    """Largest gap between the cumulative score distributions of bads and goods."""
    fpr, tpr, _ = roc_curve(y, prob)
    return float(np.max(tpr - fpr))


def metrics(y, prob):
    """The standard set of ranking and probability metrics for one model."""
    y, prob = np.asarray(y), np.asarray(prob)
    auc = roc_auc_score(y, prob)
    return {
        "roc_auc": auc,
        "gini": 2 * auc - 1,
        "ks": ks_statistic(y, prob),
        "pr_auc": average_precision_score(y, prob),
        "brier": brier_score_loss(y, prob),
        "log_loss": log_loss(y, np.clip(prob, PROB_EPSILON, 1 - PROB_EPSILON)),
        "mean_predicted": prob.mean(),
        "observed_rate": y.mean(),
    }


def metrics_table(predictions, y):
    """One row of metrics per model; predictions maps model name to probabilities."""
    return pd.DataFrame({name: metrics(y, prob) for name, prob in predictions.items()}).T


def decile_table(y, prob, groups=10):
    """Applicants in equal-size groups by predicted risk, riskiest group first.

    Lift is the group default rate over the overall rate; the cumulative
    capture is the share of all defaults found by rejecting this group and
    every riskier one.
    """
    frame = pd.DataFrame({"y": np.asarray(y), "prob": np.asarray(prob)})
    # Ranking first breaks ties, so the groups are equal in size even when
    # many applicants share a score (isotonic calibration creates such ties).
    rank = frame["prob"].rank(method="first", ascending=False)
    frame["decile"] = pd.qcut(rank, groups, labels=range(1, groups + 1))
    table = frame.groupby("decile", observed=True).agg(
        applicants=("y", "size"), defaults=("y", "sum"),
        default_rate=("y", "mean"), mean_predicted=("prob", "mean"),
        min_predicted=("prob", "min"), max_predicted=("prob", "max"))
    table["lift"] = table["default_rate"] / frame["y"].mean()
    table["cumulative_capture"] = table["defaults"].cumsum() / frame["y"].sum()
    return table


def calibration_table(y, prob, bins=10):
    """Mean predicted against observed default rate in quantile bins of the prediction.

    Quantile bins, because most predictions are small: fixed-width bins would
    put nearly everyone in the first two bins.
    """
    frame = pd.DataFrame({"y": np.asarray(y), "prob": np.asarray(prob)})
    frame["bin"] = pd.qcut(frame["prob"].rank(method="first"), bins, labels=range(1, bins + 1))
    return frame.groupby("bin", observed=True).agg(
        applicants=("y", "size"), mean_predicted=("prob", "mean"), observed_rate=("y", "mean"))


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def _log_odds(prob):
    prob = np.clip(np.asarray(prob, dtype=float), PROB_EPSILON, 1 - PROB_EPSILON)
    return np.log(prob / (1 - prob)).reshape(-1, 1)


class PlattCalibrator:
    """Logistic regression on the log-odds of the raw probability: two parameters.

    A slope and an intercept shift and stretch the score; the ranking of
    applicants is unchanged.
    """
    name = "platt"

    def fit(self, prob, y):
        # No penalty: with two parameters and many rows there is nothing to regularize.
        self.model_ = LogisticRegression(C=np.inf).fit(_log_odds(prob), np.asarray(y))
        return self

    def transform(self, prob):
        return self.model_.predict_proba(_log_odds(prob))[:, 1]


class IsotonicCalibrator:
    """Free-form non-decreasing step function from raw to calibrated probability."""
    name = "isotonic"

    def fit(self, prob, y):
        self.model_ = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(
            np.asarray(prob), np.asarray(y))
        return self

    def transform(self, prob):
        return self.model_.predict(np.asarray(prob))


CALIBRATORS = {"platt": PlattCalibrator, "isotonic": IsotonicCalibrator}


def cross_fit_calibration(oof, calibrator_class):
    """Calibrated OOF probabilities, each fold calibrated by the other four folds.

    The calibrator never sees the rows it is judged on, so the "after"
    metrics are honest, in the same way as the OOF predictions themselves.
    """
    calibrated = pd.Series(np.nan, index=oof.index)
    for fold in sorted(oof["fold"].unique()):
        fit_rows, apply_rows = oof["fold"] != fold, oof["fold"] == fold
        calibrator = calibrator_class().fit(oof.loc[fit_rows, "prob"], oof.loc[fit_rows, LABEL])
        calibrated[apply_rows] = calibrator.transform(oof.loc[apply_rows, "prob"])
    return calibrated.to_numpy()


def calibration_comparison(oof):
    """Raw against each calibrator, all judged on cross-fitted OOF predictions."""
    versions = {"raw": oof["prob"].to_numpy()}
    versions.update({name: cross_fit_calibration(oof, cls) for name, cls in CALIBRATORS.items()})
    table = metrics_table(versions, oof[LABEL])
    return table[["brier", "log_loss", "roc_auc", "mean_predicted", "observed_rate"]], versions


def choose_calibrator(comparison, tolerance=1e-4):
    """Lowest cross-fitted Brier score; Platt when the two are within the tolerance.

    Platt wins near-ties because it is smooth, keeps every distinct score
    distinct, and has only two parameters to carry into production.
    """
    platt, isotonic = comparison.loc["platt", "brier"], comparison.loc["isotonic", "brier"]
    return "isotonic" if isotonic < platt - tolerance else "platt"


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

def bootstrap_ci(y, prob, metric, n=N_BOOTSTRAP, seed=SEED, level=0.95):
    """Point estimate and percentile confidence interval from resampled rows."""
    y, prob = np.asarray(y), np.asarray(prob)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        rows = rng.integers(0, len(y), len(y))
        values.append(metric(y[rows], prob[rows]))
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    return {"estimate": metric(y, prob), "ci_low": low, "ci_high": high}


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_calibration(y, raw, calibrated, chosen, bins=10):
    """One panel per model: raw and calibrated OOF probabilities against observed rates.

    raw and calibrated map model name to probabilities; chosen maps model name
    to the calibrator used.
    """
    names = list(raw)
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4.4), sharex=True, sharey=True)
    for ax, name in zip(np.atleast_1d(axes), names):
        top = 0
        for label, prob, style in [("raw", raw[name], "--"), (f"{chosen[name]} calibrated", calibrated[name], "-")]:
            table = calibration_table(y, prob, bins)
            ax.plot(table["mean_predicted"], table["observed_rate"], style, marker="o", markersize=5,
                    linewidth=2, color=MODEL_COLORS[name], label=label)
            top = max(top, table["mean_predicted"].max(), table["observed_rate"].max())
        ax.plot([0, top * 1.05], [0, top * 1.05], color=explore.MUTED_TEXT_COLOR, linewidth=1, label="perfect")
        ax.set_title(name, loc="left", color=explore.TEXT_COLOR)
        ax.set_xlabel("Mean predicted default probability")
        ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        explore._style_axes(ax)
        ax.legend(frameon=False, labelcolor=explore.TEXT_COLOR, fontsize=8, loc="upper left")
    np.atleast_1d(axes)[0].set_ylabel("Observed default rate")
    fig.suptitle(f"Calibration on development out-of-fold predictions ({bins} equal-size groups)",
                 x=0.01, ha="left", color=explore.TEXT_COLOR)
    fig.tight_layout()
    return explore._save(fig, "calibration_curves.png")


def plot_cumulative_capture(y, predictions):
    """Share of all defaults caught when rejecting the riskiest share of applicants."""
    y = np.asarray(y)
    fig, ax = plt.subplots(figsize=(7, 5))
    share = np.arange(1, len(y) + 1) / len(y)
    for name, prob in predictions.items():
        order = np.argsort(-np.asarray(prob), kind="stable")
        captured = np.cumsum(y[order]) / y.sum()
        auc = roc_auc_score(y, prob)
        ax.plot(share, captured, linewidth=2, color=MODEL_COLORS[name], label=f"{name} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], color=explore.MUTED_TEXT_COLOR, linewidth=1, linestyle="--", label="random")
    ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Share of applicants rejected, riskiest first")
    ax.set_ylabel("Share of all defaults caught")
    ax.set_title("Rejecting the riskiest 20% catches about half of all defaults",
                 loc="left", color=explore.TEXT_COLOR)
    explore._style_axes(ax)
    ax.legend(frameon=False, labelcolor=explore.TEXT_COLOR, loc="lower right")
    return explore._save(fig, "cumulative_capture.png")
