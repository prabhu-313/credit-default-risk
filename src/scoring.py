"""Scoring new applicants with the frozen model.

CreditScorer bundles everything needed to turn a feature row into a
calibrated probability of default: the fitted model (with its category
levels and ordered feature list), the calibrator and a version tag. The
approval cutoff is added in Step 6. The holdout run and the app both score
through this class, so they cannot drift apart.
"""

from dataclasses import dataclass

import joblib
import pandas as pd

from src.models import MODELS_DIR

SCORER_PATH = MODELS_DIR / "credit_scorer.joblib"


@dataclass
class CreditScorer:
    model: object          # fitted model with .features and .predict_proba(frame)
    calibrator: object     # fitted calibrator with .transform(prob)
    version: str
    cutoff: float | None = None   # frozen approval cutoff, set in Step 6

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
