"""Scoring new applicants with the frozen model, and the single holdout run.

CreditScorer bundles everything needed to turn a feature row into a
calibrated probability of default and a decision: the fitted model (with its
category levels and ordered feature list), the calibrator, a version tag and
the frozen approval cutoff. score() adds the top three reasons for each
rejection. The holdout run and the app both score through this class, so they
cannot drift apart.

The frozen artifacts are pickled CreditScorer objects. Pickle stores only the
fields and takes the methods from this file, so methods may be added here but
the fields must not change, or the frozen files would no longer load as they
were scored.

Freezing and the holdout run are write-once, like the split files:
- freeze_scorer() saves an artifact the first time and afterwards only checks
  that the in-memory scorer still matches it, never overwriting it;
- run_holdout_once() scores the holdout only if no results exist yet, and
  records the SHA-256 of every artifact it scored with;
- load_holdout_results() refuses to return results whose artifacts have
  changed since, so a number can never be reported for a model it did not
  come from.
"""

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from src import explain
from src.models import MODELS_DIR
from src.split import ID, LABEL, PROCESSED_DIR, PROJECT_ROOT, load_holdout_set

SCORER_PATH = MODELS_DIR / "credit_scorer.joblib"
SCORECARD_SCORER_PATH = MODELS_DIR / "credit_scorer_scorecard.joblib"
HOLDOUT_PREDICTIONS_PATH = PROCESSED_DIR / "holdout_predictions.csv"
HOLDOUT_RUN_PATH = PROCESSED_DIR / "holdout_run.json"
SCORING_EXAMPLES_PATH = PROCESSED_DIR / "scoring_examples.parquet"

# The deployed model first, then the reference scorecard.
FROZEN_ARTIFACTS = {"lightgbm": SCORER_PATH, "scorecard": SCORECARD_SCORER_PATH}

# Columns kept from the holdout feature rows next to the predictions:
# the label for evaluation and the credit amount for profit.
HOLDOUT_CONTEXT_COLUMNS = [ID, LABEL, "AMT_CREDIT"]

N_REASONS = 3
SEED = 42
# The approved and the rejected applicant explained in Step 7, kept as scoring examples.
STEP7_EXAMPLE_IDS = [394169, 190625]
APPROVE, REJECT = "approve", "reject"


@dataclass
class CreditScorer:
    model: object          # fitted model with .features and .predict_proba(frame)
    calibrator: object     # fitted calibrator with .transform(prob)
    version: str
    cutoff: float | None = None   # frozen approval cutoff: approve when probability is below it

    @property
    def features(self):
        return list(self.model.features)

    @property
    def categorical_features(self):
        """Features the model reads as categories; every other feature must be numeric."""
        levels = getattr(self.model, "levels", None) or getattr(self.model, "binner", None)
        return [c for c in self.features if c in getattr(levels, "levels_", {})]

    def validate(self, frame):
        """The required columns in training order; extra columns are dropped.

        Column order in the input does not matter, but every feature the model
        was trained on must be present, even if its value is missing. Numeric
        features must arrive as numbers: text such as "12,000" is refused
        rather than converted, because a silent conversion could change a score.
        """
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"expected a pandas DataFrame, got {type(frame).__name__}")
        if frame.empty:
            raise ValueError("no rows to score")
        missing = [c for c in self.features if c not in frame.columns]
        if missing:
            raise ValueError(f"{len(missing)} required column(s) missing: {_listed(missing)}")
        categorical = set(self.categorical_features)
        not_numeric = [c for c in self.features
                       if c not in categorical and not pd.api.types.is_numeric_dtype(frame[c])]
        if not_numeric:
            raise TypeError(f"{len(not_numeric)} numeric column(s) hold non-numeric values: {_listed(not_numeric)}")
        return frame[self.features]

    def raw_probability(self, frame):
        """Model output before calibration (used for checks and the scorecard comparison)."""
        return self.model.predict_proba(self.validate(frame))

    def predict_proba(self, frame):
        """Calibrated probability of default, one per row."""
        return self.calibrator.transform(self.raw_probability(frame))

    def approve(self, frame):
        """True where the calibrated probability is below the frozen cutoff."""
        return self._approve_from(self.predict_proba(frame))

    def _approve_from(self, probability):
        if self.cutoff is None:
            raise ValueError("no cutoff frozen in this scorer")
        return probability < self.cutoff

    def decide(self, frame):
        """"approve" or "reject" for each row, at the frozen cutoff."""
        return np.where(self.approve(frame), APPROVE, REJECT)

    def score(self, frame, n_reasons=N_REASONS):
        """Calibrated probability, decision and reasons, one row per input row.

        Reasons are the n_reasons feature groups that raised the risk most
        (see explain.REASON_GROUPS). They are given for rejected applicants
        only; approved rows, and slots beyond the number of risk-raising
        groups, hold None. n_reasons=0 skips the explanation.
        """
        probability = self.predict_proba(frame)
        approved = self._approve_from(probability)
        result = pd.DataFrame({"probability": probability,
                               "decision": np.where(approved, APPROVE, REJECT)}, index=frame.index)
        if n_reasons:
            reasons = np.full((len(frame), n_reasons), None, dtype=object)
            rejected = np.flatnonzero(~approved)
            if len(rejected):
                # SHAP only for the rejected rows: approved applicants get no reasons.
                reasons[rejected] = self.reasons(frame.iloc[rejected], n_reasons).to_numpy()
            # Object dtype keeps None as None; pandas would otherwise store NaN in a text column.
            columns = [f"reason_{rank}" for rank in range(1, n_reasons + 1)]
            result = pd.concat([result, pd.DataFrame(reasons, index=result.index, columns=columns, dtype=object)],
                               axis=1)
        return result

    def reasons(self, frame, n=N_REASONS):
        """The n feature groups raising each row's risk most, whatever the decision."""
        if not hasattr(self.model, "classifier"):
            raise TypeError(f"reasons need a tree model scorer; {self.version} has none (use n_reasons=0)")
        return explain.grouped_reason_codes(self, frame, n)

    def save(self, path=SCORER_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path=SCORER_PATH):
        scorer = joblib.load(path)
        if not isinstance(scorer, CreditScorer):
            raise TypeError(f"{path} does not hold a CreditScorer")
        return scorer


def _listed(columns, shown=10):
    return ", ".join(columns[:shown]) + (" ..." if len(columns) > shown else "")


# ---------------------------------------------------------------------------
# Freezing
# ---------------------------------------------------------------------------

def file_sha256(path):
    """SHA-256 of a file's bytes: any change to a saved artifact changes it."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _shown(path):
    """Path relative to the project root when inside it, for messages and the run record."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def freeze_scorer(scorer, path, check_rows):
    """Save the scorer once; on later calls check it against the saved one instead.

    check_rows is a frame of development rows. If a frozen file exists, the
    saved scorer must have the same version, cutoff and features and give the
    same probabilities on these rows. A mismatch is an error, not an
    overwrite: changing a frozen artifact has to be a deliberate act.
    Returns the SHA-256 of the frozen file.
    """
    if scorer.cutoff is None:
        raise ValueError("set the cutoff before freezing")
    if not path.exists():
        scorer.save(path)
        print(f"frozen {_shown(path)}")
        return file_sha256(path)

    frozen = CreditScorer.load(path)
    same = (frozen.version == scorer.version and frozen.cutoff == scorer.cutoff
            and frozen.features == scorer.features
            and np.allclose(frozen.predict_proba(check_rows), scorer.predict_proba(check_rows),
                            rtol=0, atol=1e-12))
    if not same:
        raise ValueError(f"{_shown(path)} is frozen and differs from the scorer built now; "
                         "delete it deliberately to refreeze")
    print(f"{_shown(path)} already frozen; checked, not overwritten")
    return file_sha256(path)


# ---------------------------------------------------------------------------
# The single holdout run
# ---------------------------------------------------------------------------

def run_holdout_once(margin, loss, artifacts=FROZEN_ARTIFACTS, load_rows=load_holdout_set,
                     predictions_path=HOLDOUT_PREDICTIONS_PATH, run_path=HOLDOUT_RUN_PATH):
    """Score the holdout through each frozen scorer, unless that has been done already.

    The scorers are read from their frozen files, so what is scored is
    exactly what is hashed. Results are written once; if they exist, nothing
    is read or scored again.
    """
    if predictions_path.exists() and run_path.exists():
        run = json.loads(run_path.read_text(encoding="utf-8"))
        print(f"holdout already scored at {run['scored_at']}; not scored again")
        return
    if predictions_path.exists() or run_path.exists():
        raise RuntimeError("only one of the holdout result files exists; investigate before rerunning")

    scorers, hashes = {}, {}
    for name, path in artifacts.items():
        hashes[name] = file_sha256(path)
        scorers[name] = CreditScorer.load(path)
        if scorers[name].cutoff is None:
            raise ValueError(f"{_shown(path)} has no frozen cutoff")

    rows = load_rows()
    results = rows[HOLDOUT_CONTEXT_COLUMNS].copy()
    for name, scorer in scorers.items():
        results[f"prob_raw_{name}"] = scorer.raw_probability(rows)
        results[f"prob_{name}"] = scorer.predict_proba(rows)
        results[f"approve_{name}"] = results[f"prob_{name}"] < scorer.cutoff

    run = {
        "scored_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows": len(results),
        "default_rate": float(results[LABEL].mean()),
        "margin": margin,
        "loss": loss,
        "artifacts": {name: {"path": _shown(artifacts[name]), "sha256": hashes[name],
                             "version": scorers[name].version, "cutoff": scorers[name].cutoff}
                      for name in scorers},
    }
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(predictions_path, index=False)
    run_path.write_text(json.dumps(run, indent=2), encoding="utf-8")
    print(f"holdout scored once: {len(results):,} applicants, results in {_shown(predictions_path)}")


def load_holdout_results(artifacts=FROZEN_ARTIFACTS, predictions_path=HOLDOUT_PREDICTIONS_PATH,
                         run_path=HOLDOUT_RUN_PATH):
    """The saved holdout predictions and run record, only if every artifact is unchanged.

    Each artifact file is hashed again and compared with the hash recorded at
    scoring time. Any difference means the results describe a model that no
    longer exists, so they are not returned.
    """
    run = json.loads(run_path.read_text(encoding="utf-8"))
    for name, path in artifacts.items():
        recorded = run["artifacts"][name]["sha256"]
        current = file_sha256(path)
        if current != recorded:
            raise ValueError(f"{_shown(path)} has changed since the holdout run "
                             f"(recorded {recorded[:12]}, now {current[:12]}); "
                             "these holdout results must not be reported for it")
    predictions = pd.read_csv(predictions_path)
    if len(predictions) != run["rows"]:
        raise ValueError(f"{_shown(predictions_path)} has {len(predictions)} rows, run record says {run['rows']}")
    return predictions, run


# ---------------------------------------------------------------------------
# Scoring examples: a regression snapshot of the frozen scorer
# ---------------------------------------------------------------------------

def save_scoring_examples(path=SCORING_EXAMPLES_PATH, n_per_decision=9, seed=SEED):
    """Write once: full feature rows of a few holdout applicants and their expected output.

    The rows are the two Step 7 examples plus n_per_decision approved and
    n_per_decision rejected holdout applicants drawn at random (seed 42). The
    expected probability, decision and reasons come from the frozen scorer,
    and the probabilities must equal the saved holdout predictions exactly,
    so the snapshot can only record what the holdout run already produced.
    A test rescoring these rows then catches any later change in behaviour.
    Nothing is refit or rescored for evaluation; the holdout results stay as saved.
    """
    if path.exists():
        print(f"{_shown(path)} already exists; not rewritten")
        return
    predictions, _ = load_holdout_results()   # refuses if an artifact changed
    saved = predictions.set_index(ID)
    others = saved.drop(index=STEP7_EXAMPLE_IDS)
    sampled = [others[others["approve_lightgbm"] == approved].sample(n_per_decision, random_state=seed).index
               for approved in (True, False)]
    ids = STEP7_EXAMPLE_IDS + [i for group in sampled for i in group]

    rows = load_holdout_set().set_index(ID).loc[ids]
    scored = CreditScorer.load(SCORER_PATH).score(rows)
    if not np.array_equal(scored["probability"].to_numpy(), saved.loc[ids, "prob_lightgbm"].to_numpy()):
        raise ValueError("the frozen scorer does not reproduce the saved holdout probabilities")

    examples = rows.join(scored.add_prefix("expected_")).reset_index()
    path.parent.mkdir(parents=True, exist_ok=True)
    examples.to_parquet(path, index=False)
    print(f"saved {len(examples)} scoring examples to {_shown(path)}")
    return examples


def apply_edits(rows, income, credit):
    """A copy of rows with a new income and credit amount, and every feature built on them.

    Used by the app, where a user changes the two amounts of one applicant.
    The four application ratios are recomputed with the rules of
    sql/application.sql, including NULLIF: a zero denominator gives a missing
    ratio, not an error. The annuity is scaled with the credit amount, which
    keeps the loan's term and rate as they were; leaving it fixed would quietly
    describe a different loan. The goods price is what is being bought, so it
    stays as it was.
    """
    edited = rows.copy()
    old_credit = edited["AMT_CREDIT"].replace(0, np.nan)
    edited["AMT_ANNUITY"] = edited["AMT_ANNUITY"] * (credit / old_credit)
    edited["AMT_INCOME_TOTAL"] = float(income)
    edited["AMT_CREDIT"] = float(credit)

    def ratio(numerator, denominator):
        return edited[numerator] / edited[denominator].replace(0, np.nan)   # NULLIF(denominator, 0)

    edited["credit_to_income"] = ratio("AMT_CREDIT", "AMT_INCOME_TOTAL")
    edited["annuity_to_income"] = ratio("AMT_ANNUITY", "AMT_INCOME_TOTAL")
    edited["credit_to_goods_price"] = ratio("AMT_CREDIT", "AMT_GOODS_PRICE")
    edited["annuity_to_credit"] = ratio("AMT_ANNUITY", "AMT_CREDIT")
    return edited


def load_scoring_examples(path=SCORING_EXAMPLES_PATH):
    """(feature rows, expected output) of the saved scoring examples, indexed by applicant."""
    examples = pd.read_parquet(path).set_index(ID)
    expected_columns = [c for c in examples.columns if c.startswith("expected_")]
    expected = examples[expected_columns].rename(columns=lambda c: c.removeprefix("expected_"))
    # Parquet reads empty reasons back as NaN text; restore None, as score() returns it.
    for column in [c for c in expected.columns if c.startswith("reason_")]:
        expected[column] = expected[column].astype(object).where(expected[column].notna(), None)
    return examples.drop(columns=expected_columns), expected
