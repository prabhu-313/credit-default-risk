"""Models fitted inside the cross-validation folds.

Scorecard: WOE binning (src/woe.py), feature screening and a statsmodels
logistic regression. fit_scorecard() learns everything from the rows it is
given, so calling it on four folds and scoring the fifth gives honest
out-of-fold predictions.
"""

from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src import explore
from src.split import ID, LABEL, PROCESSED_DIR
from src.woe import WOEBinner

OOF_SCORECARD_PATH = PROCESSED_DIR / "oof_scorecard.csv"

# Chosen before seeing any results. Gender is kept out by policy; the two
# process columns record when the form was filled in, which says nothing a
# lender should price on. High-cardinality categoricals are left to Step 4.
EXCLUDED = ["SK_ID_CURR", "TARGET", "fold", "CODE_GENDER",
            "HOUR_APPR_PROCESS_START", "WEEKDAY_APPR_PROCESS_START"]
SCORECARD_CATEGORICALS = [
    "NAME_EDUCATION_TYPE", "NAME_INCOME_TYPE", "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE", "NAME_CONTRACT_TYPE",
    "EMERGENCYSTATE_MODE",   # yes / no / missing, see data_quality_log.md
    "prev_last_decision",    # outcome of the latest earlier application
]

# Screening thresholds (common rules of thumb, logged in decisions.md).
IV_MIN = 0.02          # below this a feature is "not predictive"
IV_LEAKAGE_FLAG = 0.5  # "suspiciously strong": reviewed by hand
MAX_CORRELATION = 0.7
MAX_FEATURES = 20
MAX_VIF = 5.0

# Points scaling: 600 points at 50:1 good:bad odds, 20 points to double the odds.
BASE_SCORE = 600
BASE_ODDS = 50
PDO = 20
FACTOR = PDO / np.log(2)
OFFSET = BASE_SCORE - FACTOR * np.log(BASE_ODDS)


def scorecard_candidates(frame):
    numeric = [c for c in frame.select_dtypes("number").columns if c not in EXCLUDED]
    return numeric, SCORECARD_CATEGORICALS


# ---------------------------------------------------------------------------
# Screening
# ---------------------------------------------------------------------------

@dataclass
class Screening:
    selected: list
    drops: pd.DataFrame        # step, feature, value, reason
    part_iv: pd.DataFrame      # IV of each IV-passing feature on each training part
    leakage_flags: pd.DataFrame


def _drop(drops, step, feature, value, reason):
    drops.append({"step": step, "feature": feature, "value": value, "reason": reason})


def _vif(woe):
    exog = sm.add_constant(woe, has_constant="add").to_numpy()
    # Column 0 is the constant, whose VIF is meaningless.
    return pd.Series([variance_inflation_factor(exog, i) for i in range(1, exog.shape[1])],
                     index=woe.columns)


def fit_logit(woe, y):
    return sm.Logit(np.asarray(y), sm.add_constant(woe, has_constant="add")).fit(disp=0)


def screen_features(train, binner, woe):
    """Pick scorecard features using the training rows only.

    Order: IV, stability across the training parts, correlation, a size cap,
    VIF, and finally a sign check on the fitted coefficients. Every drop is
    recorded with the number that caused it.
    """
    y = train[LABEL]
    drops = []
    iv = binner.iv_.sort_values(ascending=False)

    leakage_flags = iv[iv > IV_LEAKAGE_FLAG].rename("iv").reset_index().rename(columns={"index": "feature"})

    # 1. Information value on the whole training fold.
    for feature, value in iv[iv < IV_MIN].items():
        _drop(drops, "iv", feature, value, f"IV below {IV_MIN}")
    kept = list(iv[iv >= IV_MIN].index)

    # 2. Stability: the bins stay fixed, the IV is recomputed on each saved fold
    # inside the training rows. A feature must be useful in every part.
    part_iv = pd.DataFrame({
        f"fold_{fold}": binner.information_value(part, part[LABEL], kept)
        for fold, part in train.groupby("fold")
    })
    part_iv["min"] = part_iv.min(axis=1)
    part_iv["max"] = part_iv.drop(columns="min").max(axis=1)
    for feature in kept:
        if part_iv.loc[feature, "min"] < IV_MIN:
            _drop(drops, "stability", feature, part_iv.loc[feature, "min"], f"IV below {IV_MIN} in one part")
    kept = [f for f in kept if part_iv.loc[f, "min"] >= IV_MIN]

    # 3. Correlation: walk down the IV ranking and keep a feature only if it is
    # not a near copy of a stronger one already kept.
    correlation = woe[kept].corr()
    chosen = []
    for feature in kept:
        partner = correlation.loc[feature, chosen].abs().idxmax() if chosen else None
        if partner is not None and abs(correlation.loc[feature, partner]) > MAX_CORRELATION:
            _drop(drops, "correlation", feature, correlation.loc[feature, partner],
                  f"WOE correlation above {MAX_CORRELATION} with {partner}")
        else:
            chosen.append(feature)

    # 4. Size cap, to keep the scorecard readable.
    for feature in chosen[MAX_FEATURES:]:
        _drop(drops, "cap", feature, iv[feature], f"outside the top {MAX_FEATURES} by IV")
    chosen = chosen[:MAX_FEATURES]

    # 5. VIF: remove the most collinear feature until none is above the limit.
    while len(chosen) > 1:
        vif = _vif(woe[chosen])
        if vif.max() <= MAX_VIF:
            break
        _drop(drops, "vif", vif.idxmax(), vif.max(), f"VIF above {MAX_VIF}")
        chosen.remove(vif.idxmax())

    # 6. Sign check: WOE already points towards risk, so a negative weight can
    # only come from overlap with other features. Remove the most negative and refit.
    while chosen:
        coefficients = fit_logit(woe[chosen], y).params.drop("const")
        if coefficients.min() >= 0:
            break
        _drop(drops, "sign", coefficients.idxmin(), coefficients.min(), "negative coefficient")
        chosen.remove(coefficients.idxmin())

    return Screening(chosen, pd.DataFrame(drops, columns=["step", "feature", "value", "reason"]),
                     part_iv, leakage_flags)


# ---------------------------------------------------------------------------
# Scorecard
# ---------------------------------------------------------------------------

@dataclass
class Scorecard:
    binner: WOEBinner
    features: list
    model: object
    screening: Screening = field(repr=False)

    def predict_proba(self, frame):
        """Probability of default for each row."""
        woe = self.binner.transform(frame, self.features)
        return np.asarray(self.model.predict(sm.add_constant(woe, has_constant="add")))


def fit_scorecard(train):
    numeric, categorical = scorecard_candidates(train)
    binner = WOEBinner().fit(train, train[LABEL], numeric, categorical)
    woe = binner.transform(train)
    screening = screen_features(train, binner, woe)
    model = fit_logit(woe[screening.selected], train[LABEL])
    return Scorecard(binner, screening.selected, model, screening)


@dataclass
class CVResult:
    oof: pd.DataFrame            # SK_ID_CURR, fold, TARGET, prob
    folds: pd.DataFrame          # per fold: AUC, number of features
    selected: pd.DataFrame       # feature x fold: 1 if chosen
    drops: pd.DataFrame
    leakage_flags: pd.DataFrame


def cross_validate_scorecard(dev):
    """Fit on four saved folds, score the fifth, for each fold in turn."""
    oof, fold_rows, selected, drops, flags = [], [], {}, [], []
    for fold in sorted(dev["fold"].unique()):
        train, scored = dev[dev["fold"] != fold], dev[dev["fold"] == fold]
        scorecard = fit_scorecard(train)
        prob = scorecard.predict_proba(scored)
        oof.append(pd.DataFrame({ID: scored[ID], "fold": fold, LABEL: scored[LABEL], "prob": prob}))
        fold_rows.append({"fold": fold, "auc": roc_auc_score(scored[LABEL], prob),
                          "features": len(scorecard.features)})
        selected[f"fold_{fold}"] = pd.Series(1, index=scorecard.features)
        drops.append(scorecard.screening.drops.assign(fold=fold))
        flags.append(scorecard.screening.leakage_flags.assign(fold=fold))

    selected = pd.DataFrame(selected).fillna(0).astype(int)
    selected["folds_selected"] = selected.sum(axis=1)
    return CVResult(
        oof=pd.concat(oof).sort_values(ID).reset_index(drop=True),
        folds=pd.DataFrame(fold_rows).set_index("fold"),
        selected=selected.sort_values("folds_selected", ascending=False),
        drops=pd.concat(drops, ignore_index=True),
        leakage_flags=pd.concat(flags, ignore_index=True),
    )


def save_oof(oof, path=OOF_SCORECARD_PATH):
    oof[[ID, "fold", "prob"]].to_csv(path, index=False)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def coefficient_table(scorecard):
    model = scorecard.model
    interval = model.conf_int()
    table = pd.DataFrame({
        "coefficient": model.params, "std_error": model.bse,
        "ci_low": interval[0], "ci_high": interval[1], "p_value": model.pvalues,
    })
    table["iv"] = scorecard.binner.iv_.reindex(table.index)
    return table


def vif_table(scorecard, train):
    """VIF of the final features on the rows the scorecard was fitted on."""
    return _vif(scorecard.binner.transform(train, scorecard.features)).rename("vif").to_frame()


def score_from_probability(prob):
    """Points from a default probability: higher score, lower risk."""
    prob = np.asarray(prob)
    return OFFSET + FACTOR * np.log((1 - prob) / prob)


def points_table(scorecard):
    """Points for every bin of every scorecard feature.

    The intercept and offset are shared equally across features, so an
    applicant's score is just the sum of the points of the bins they fall in.
    """
    params = scorecard.model.params
    n = len(scorecard.features)
    rows = []
    for feature in scorecard.features:
        table = scorecard.binner.tables_[feature]
        points = OFFSET / n - FACTOR * (params[feature] * table["woe"] + params["const"] / n)
        rows.append(pd.DataFrame({
            "feature": feature, "bin": table.index, "rows": table["rows"].to_numpy(),
            "bad_rate": table["bad_rate"].to_numpy(), "woe": table["woe"].to_numpy(),
            "points": points.to_numpy(),
        }))
    return pd.concat(rows, ignore_index=True)


def points_score(scorecard, frame):
    """Total score as a sum of bin points, to check it equals the model's score."""
    table = points_table(scorecard).set_index(["feature", "bin"])["points"]
    labels = scorecard.binner.bin_labels(frame, scorecard.features)
    return sum(labels[f].map(table.loc[f]) for f in scorecard.features)


def plot_score_distribution(oof):
    """Out-of-fold scores for repaid and defaulted applicants."""
    scores = pd.Series(score_from_probability(oof["prob"]), index=oof.index)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bins = np.linspace(scores.quantile(0.001), scores.quantile(0.999), 50)
    for label, name, color in [(0, "Repaid", explore.REPAID_COLOR), (1, "Defaulted", explore.DEFAULT_COLOR)]:
        values = scores[oof[LABEL] == label]
        ax.hist(values, bins=bins, density=True, histtype="step", linewidth=2, color=color,
                label=f"{name} (median {values.median():.0f})")
    ax.set_xlabel("Scorecard points (out-of-fold; higher means lower risk)")
    ax.set_ylabel("Density")
    ax.set_title("Defaulters score lower, but the two distributions overlap widely",
                 loc="left", color=explore.TEXT_COLOR)
    explore._style_axes(ax)
    explore._class_legend(ax)
    return explore._save(fig, "scorecard_score_distribution.png")
