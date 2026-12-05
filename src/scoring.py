"""Scoring new applicants with the frozen model, and the single holdout run.

CreditScorer bundles everything needed to turn a feature row into a
calibrated probability of default and a decision: the fitted model (with its
category levels and ordered feature list), the calibrator, a version tag and
the frozen approval cutoff. The holdout run and the app both score through
this class, so they cannot drift apart.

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

from src.models import MODELS_DIR
from src.split import ID, LABEL, PROCESSED_DIR, PROJECT_ROOT, load_holdout_set

SCORER_PATH = MODELS_DIR / "credit_scorer.joblib"
SCORECARD_SCORER_PATH = MODELS_DIR / "credit_scorer_scorecard.joblib"
HOLDOUT_PREDICTIONS_PATH = PROCESSED_DIR / "holdout_predictions.csv"
HOLDOUT_RUN_PATH = PROCESSED_DIR / "holdout_run.json"

# The deployed model first, then the reference scorecard.
FROZEN_ARTIFACTS = {"lightgbm": SCORER_PATH, "scorecard": SCORECARD_SCORER_PATH}

# Columns kept from the holdout feature rows next to the predictions:
# the label for evaluation and the credit amount for profit.
HOLDOUT_CONTEXT_COLUMNS = [ID, LABEL, "AMT_CREDIT"]


@dataclass
class CreditScorer:
    model: object          # fitted model with .features and .predict_proba(frame)
    calibrator: object     # fitted calibrator with .transform(prob)
    version: str
    cutoff: float | None = None   # frozen approval cutoff: approve when probability is below it

    @property
    def features(self):
        return list(self.model.features)

    def validate(self, frame):
        """The required columns in training order; extra columns are dropped.

        Column order in the input does not matter, but every feature the model
        was trained on must be present, even if its value is missing.
        """
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"expected a pandas DataFrame, got {type(frame).__name__}")
        if frame.empty:
            raise ValueError("no rows to score")
        missing = [c for c in self.features if c not in frame.columns]
        if missing:
            shown = ", ".join(missing[:10]) + (" ..." if len(missing) > 10 else "")
            raise ValueError(f"{len(missing)} required column(s) missing: {shown}")
        return frame[self.features]

    def raw_probability(self, frame):
        """Model output before calibration (used for checks and the scorecard comparison)."""
        return self.model.predict_proba(self.validate(frame))

    def predict_proba(self, frame):
        """Calibrated probability of default, one per row."""
        return self.calibrator.transform(self.raw_probability(frame))

    def approve(self, frame):
        """True where the calibrated probability is below the frozen cutoff."""
        if self.cutoff is None:
            raise ValueError("no cutoff frozen in this scorer")
        return self.predict_proba(frame) < self.cutoff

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
