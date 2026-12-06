"""Models fitted inside the cross-validation folds.

Scorecard: WOE binning (src/woe.py), feature screening and a statsmodels
logistic regression. fit_scorecard() learns everything from the rows it is
given, so calling it on four folds and scoring the fifth gives honest
out-of-fold predictions.

Challengers (Step 4): a prior-only dummy, a regularized scikit-learn logistic
regression and LightGBM. They share one cross-validation loop over the saved
folds, so every model is scored on exactly the same rows.
"""

import json
from dataclasses import dataclass, field

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src import explore
from src.split import ID, LABEL, PROCESSED_DIR, PROJECT_ROOT, SEED
from src.woe import WOEBinner

OOF_SCORECARD_PATH = PROCESSED_DIR / "oof_scorecard.csv"
MODELS_DIR = PROJECT_ROOT / "models"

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


def scorecard_coefficients(scorecard):
    """The logit coefficients as a Series named "const" and then the features.

    The frozen scorecard's statsmodels result was stripped of its data, which
    also dropped the parameter names. Their order is fixed: add_constant puts
    the intercept first, then the features in model order. So names can be
    restored by position. scorecard_probability_from_coefficients checks it.
    """
    params = np.asarray(scorecard.model.params)
    names = ["const"] + list(scorecard.features)
    if len(params) != len(names):
        raise ValueError(f"{len(params)} coefficients for {len(names)} names")
    return pd.Series(params, index=names, name="coefficient")


def scorecard_probability_from_coefficients(scorecard, frame):
    """Probability rebuilt by hand from the named coefficients and the WOE values.

    If the names were restored in the wrong order this would not reproduce
    scorecard.predict_proba, so comparing the two tests the restoration.
    """
    coefficients = scorecard_coefficients(scorecard)
    woe = scorecard.binner.transform(frame, scorecard.features)
    log_odds = coefficients["const"] + woe[scorecard.features].to_numpy() @ coefficients[scorecard.features].to_numpy()
    return 1 / (1 + np.exp(-log_odds))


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


# ---------------------------------------------------------------------------
# Challenger models (Step 4)
# ---------------------------------------------------------------------------

# Logistic regression preprocessing. Tails are clipped at training-fold
# quantiles so a few extreme values (bureau utilization, days past due) do not
# dominate a linear fit; levels under 0.5% of training rows share one column.
CLIP_QUANTILES = (0.01, 0.99)
RARE_LEVEL_SHARE = 0.005
# Default penalty = the value chosen by the Step 4 tuning (best mean OOF AUC);
# notebook 02 passes C explicitly for every setting it compares.
LOGISTIC_C = 0.01
LOGISTIC_MAX_ITER = 3000

# LightGBM. Early stopping watches AUC on its own slice of the training fold.
EARLY_STOPPING_SHARE = 0.15
EARLY_STOPPING_ROUNDS = 100
LIGHTGBM_PARAMS = {
    "objective": "binary",
    "metric": "auc",
    "learning_rate": 0.05,
    "n_estimators": 5000,       # an upper bound; early stopping picks the real number
    "num_leaves": 31,
    "min_child_samples": 100,   # leaves of at least 100 applicants, about 8 defaults
    "colsample_bytree": 0.5,
    "subsample": 0.8,
    "subsample_freq": 1,
    "reg_lambda": 1.0,
    "random_state": SEED,
    "deterministic": True,
    "force_row_wise": True,
    "verbose": -1,
}
LIGHTGBM_PATH = MODELS_DIR / "lightgbm_final.joblib"
LIGHTGBM_INFO_PATH = MODELS_DIR / "lightgbm_final.json"
MODEL_VERSION = "lightgbm-v1"


def model_inputs(frame):
    """(numeric, categorical) input columns for the challenger models.

    Same exclusions as the scorecard, so every model sees the same policy:
    no key, label, fold, gender or form-timing columns.
    """
    columns = [c for c in frame.columns if c not in EXCLUDED]
    numeric = [c for c in columns if pd.api.types.is_numeric_dtype(frame[c])]
    categorical = [c for c in columns if c not in numeric]
    return numeric, categorical


def as_text(frame):
    """Categorical columns as text with NaN for missing.

    EMERGENCYSTATE_MODE holds True, False and None; turning everything into
    text gives one missing marker and one value type for the encoders.
    """
    return frame.apply(lambda s: s.astype(str).where(s.notna(), np.nan))


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Clip each column to bounds learned on the rows it is fitted on."""

    def __init__(self, lower=CLIP_QUANTILES[0], upper=CLIP_QUANTILES[1]):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        values = np.asarray(X, dtype=float)
        self.lower_ = np.nanquantile(values, self.lower, axis=0)
        self.upper_ = np.nanquantile(values, self.upper, axis=0)
        return self

    def transform(self, X):
        # NaN stays NaN here; the imputer after this step handles it.
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)


class CategoryLevels:
    """Category levels per column, learned once and reapplied unchanged.

    LightGBM reads pandas categoricals by their integer codes, so training and
    scoring must use the same level list. A level not seen when fitting
    becomes missing instead of silently taking another level's code.
    """

    def fit(self, frame, columns):
        text = as_text(frame[columns])
        self.levels_ = {c: sorted(text[c].dropna().unique()) for c in columns}
        return self

    def transform(self, frame):
        frame = frame.copy()
        text = as_text(frame[list(self.levels_)])
        for column, levels in self.levels_.items():
            known = text[column].where(text[column].isin(levels))
            frame[column] = pd.Categorical(known, categories=levels)
        return frame


@dataclass
class SklearnModel:
    """A fitted scikit-learn estimator with the columns it expects."""
    estimator: object
    features: list

    def predict_proba(self, frame):
        return self.estimator.predict_proba(frame[self.features])[:, 1]


@dataclass
class LightGBMModel:
    classifier: lgb.LGBMClassifier
    levels: CategoryLevels
    features: list

    @property
    def n_trees(self):
        # After early stopping only the best iteration is used for prediction.
        return self.classifier.best_iteration_ or self.classifier.n_estimators

    def predict_proba(self, frame):
        return self.classifier.predict_proba(self.levels.transform(frame[self.features]))[:, 1]

    def gain_importance(self):
        gain = self.classifier.booster_.feature_importance("gain", iteration=self.n_trees)
        return pd.Series(gain, index=self.features)


def fit_dummy(train):
    """Predicts the training default rate for everyone: the floor any model must beat."""
    features = model_inputs(train)[0]  # ignored by the dummy, but scikit-learn needs some X
    estimator = DummyClassifier(strategy="prior").fit(train[features], train[LABEL])
    return SklearnModel(estimator, features)


def logistic_pipeline(numeric, categorical, C=LOGISTIC_C):
    """Clipping, imputation, scaling and one-hot encoding, all fitted with the model.

    Because the whole pipeline is fitted on the training rows only, every
    learned quantity (clip bounds, medians, means, level lists) stays inside
    the fold. add_indicator keeps a missing flag for every column that had
    NULLs in training, since missingness carries risk signal.
    """
    numeric_steps = Pipeline([
        ("clip", QuantileClipper()),
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    categorical_steps = Pipeline([
        ("text", FunctionTransformer(as_text)),
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=RARE_LEVEL_SHARE)),
    ])
    prepare = ColumnTransformer([
        ("numeric", numeric_steps, numeric),
        ("categorical", categorical_steps, categorical),
    ])
    model = LogisticRegression(C=C, max_iter=LOGISTIC_MAX_ITER, random_state=SEED)
    return Pipeline([("prepare", prepare), ("model", model)])


def fit_logistic(train, C=LOGISTIC_C):
    numeric, categorical = model_inputs(train)
    features = numeric + categorical
    pipeline = logistic_pipeline(numeric, categorical, C).fit(train[features], train[LABEL])
    return SklearnModel(pipeline, features)


def split_for_early_stopping(train):
    """(rows to fit on, rows to stop on): a stratified slice of the training fold.

    The scored fold is never passed here, so it cannot influence the tree count.
    """
    return train_test_split(train, test_size=EARLY_STOPPING_SHARE,
                            stratify=train[LABEL], random_state=SEED)


def lightgbm_params(rows, class_weight=False, **overrides):
    params = {**LIGHTGBM_PARAMS, **overrides}
    if class_weight:
        # Weight defaults so both classes count equally in the loss.
        params["scale_pos_weight"] = (rows[LABEL] == 0).sum() / (rows[LABEL] == 1).sum()
    return params


def fit_lightgbm(train, class_weight=False, **overrides):
    """LightGBM with early stopping on a 15% slice of the training rows."""
    fit_rows, stop_rows = split_for_early_stopping(train)
    numeric, categorical = model_inputs(train)
    features = numeric + categorical
    levels = CategoryLevels().fit(fit_rows, categorical)

    classifier = lgb.LGBMClassifier(**lightgbm_params(fit_rows, class_weight, **overrides))
    classifier.fit(
        levels.transform(fit_rows[features]), fit_rows[LABEL],
        eval_X=levels.transform(stop_rows[features]), eval_y=stop_rows[LABEL],
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )
    return LightGBMModel(classifier, levels, features)


def fit_lightgbm_final(dev, n_trees, class_weight=False, **overrides):
    """LightGBM on every development row with a fixed tree count.

    No rows are held back, so there is nothing to early-stop on; the tree
    count comes from the cross-validated runs instead.
    """
    numeric, categorical = model_inputs(dev)
    features = numeric + categorical
    levels = CategoryLevels().fit(dev, categorical)
    params = {**lightgbm_params(dev, class_weight, **overrides), "n_estimators": n_trees}
    classifier = lgb.LGBMClassifier(**params).fit(levels.transform(dev[features]), dev[LABEL])
    return LightGBMModel(classifier, levels, features)


# ---------------------------------------------------------------------------
# Shared cross-validation and comparison
# ---------------------------------------------------------------------------

@dataclass
class ModelCV:
    name: str
    oof: pd.DataFrame          # SK_ID_CURR, fold, TARGET, prob
    folds: pd.DataFrame        # per fold AUC
    fitted: list = field(default_factory=list, repr=False)

    @property
    def pooled_auc(self):
        return roc_auc_score(self.oof[LABEL], self.oof["prob"])


def _fold_table(oof):
    return (oof.groupby("fold")[[LABEL, "prob"]]
            .apply(lambda part: roc_auc_score(part[LABEL], part["prob"]))
            .rename("auc").to_frame())


def cross_validate_model(dev, fit, name):
    """Fit on four saved folds and score the fifth, for each fold in turn.

    fit(train_rows) must return an object whose predict_proba(frame) gives
    the probability of default for each row.
    """
    oof, fitted = [], []
    for fold in sorted(dev["fold"].unique()):
        train, scored = dev[dev["fold"] != fold], dev[dev["fold"] == fold]
        model = fit(train)
        oof.append(pd.DataFrame({ID: scored[ID], "fold": fold, LABEL: scored[LABEL],
                                 "prob": model.predict_proba(scored)}))
        fitted.append(model)
    oof = pd.concat(oof).sort_values(ID).reset_index(drop=True)
    return ModelCV(name, oof, _fold_table(oof), fitted)


def load_saved_oof(dev, name):
    """Saved OOF predictions of one model, checked against the saved folds.

    The label is taken from the development set, never from the saved file.
    """
    saved = pd.read_csv(oof_path(name))
    oof = dev[[ID, "fold", LABEL]].merge(saved, on=ID, how="left", validate="one_to_one",
                                          suffixes=("", "_saved"))
    if oof["prob"].isna().any() or not (oof["fold"] == oof["fold_saved"]).all():
        raise ValueError(f"{name} OOF predictions do not match the saved development folds")
    oof = oof[[ID, "fold", LABEL, "prob"]].sort_values(ID).reset_index(drop=True)
    return ModelCV(name, oof, _fold_table(oof))


def load_scorecard_cv(dev):
    """The Step 3 scorecard OOF predictions (the scorecard is not refitted in Step 4)."""
    return load_saved_oof(dev, "scorecard")


def check_oof(cv, dev, holdout_ids):
    """Every development applicant scored once, no holdout applicant, valid probabilities."""
    assert len(cv.oof) == len(dev) and cv.oof[ID].is_unique, cv.name
    assert set(cv.oof[ID]) == set(dev[ID]), cv.name
    assert not set(cv.oof[ID]) & set(holdout_ids[ID]), cv.name
    assert cv.oof["prob"].between(0, 1).all(), cv.name


def oof_path(name):
    return PROCESSED_DIR / f"oof_{name}.csv"


def comparison_table(results):
    """Mean and standard deviation of the per-fold AUC, plus the pooled OOF AUC."""
    rows = [{"model": cv.name, "auc_mean": cv.folds["auc"].mean(), "auc_std": cv.folds["auc"].std(),
             "auc_pooled": cv.pooled_auc} for cv in results]
    return pd.DataFrame(rows).set_index("model")


def best_iterations(cv):
    return pd.Series([m.n_trees for m in cv.fitted], index=cv.folds.index, name="best_iteration")


def gain_importance(cv):
    """Gain per feature in each fold model, with the mean, largest first."""
    table = pd.DataFrame({f"fold_{fold}": m.gain_importance() for fold, m in zip(cv.folds.index, cv.fitted)})
    table["mean_gain"] = table.mean(axis=1)
    table["share"] = table["mean_gain"] / table["mean_gain"].sum()
    return table.sort_values("mean_gain", ascending=False)


def plot_gain_importance(importance, top=20):
    """Mean gain share of the top features across the five fold models."""
    shown = importance.head(top).iloc[::-1]   # largest at the top of the chart
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.barh(shown.index, shown["share"], height=0.7, color=explore.REPAID_COLOR)
    # Whole-percent ticks every 2 points, so no two ticks round to the same label.
    ax.xaxis.set_major_locator(plt.matplotlib.ticker.MultipleLocator(0.02))
    ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Share of total gain (mean of the 5 fold models)")
    ax.set_title(f"LightGBM top {top} features by gain: the external scores lead",
                 loc="left", color=explore.TEXT_COLOR)
    explore._style_axes(ax)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=9)
    return explore._save(fig, "lightgbm_gain_importance.png")


def save_lightgbm(model, class_weight, fold_iterations):
    """Save the final model and a readable summary of it (models/ is not committed)."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, LIGHTGBM_PATH)
    info = {
        "version": MODEL_VERSION,
        "n_trees": model.n_trees,
        "fold_best_iterations": [int(i) for i in fold_iterations],
        "class_weight": class_weight,
        "params": {k: (float(v) if isinstance(v, np.floating) else v)
                   for k, v in model.classifier.get_params().items() if v is not None},
        "features": model.features,
        "categorical_levels": model.levels.levels_,
    }
    LIGHTGBM_INFO_PATH.write_text(json.dumps(info, indent=2))
    return info
