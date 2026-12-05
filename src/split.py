"""Holdout split and cross-validation folds, created once and then only loaded.

The 20% holdout is set aside before any exploration or modelling and is scored
exactly once at the end. Everything else uses the 80% development set and its
5 stratified folds. The split files are the single source of truth: every later
step loads them instead of splitting again.

Run from the project root:  python -m src.split
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FEATURES_PATH = PROCESSED_DIR / "features.parquet"
HOLDOUT_IDS_PATH = PROCESSED_DIR / "holdout_ids.csv"
DEV_FOLDS_PATH = PROCESSED_DIR / "dev_folds.csv"

SEED = 42
HOLDOUT_SHARE = 0.2
N_FOLDS = 5
ID = "SK_ID_CURR"
LABEL = "TARGET"


def make_split(labels):
    """Return (holdout ids, development folds) from a frame of SK_ID_CURR and TARGET.

    Rows are sorted by ID first, so the result depends only on the data and the
    seed, not on the row order of the parquet file.
    """
    labels = labels[[ID, LABEL]].sort_values(ID).reset_index(drop=True)
    dev, holdout = train_test_split(
        labels, test_size=HOLDOUT_SHARE, stratify=labels[LABEL], random_state=SEED
    )
    dev = dev.sort_values(ID).reset_index(drop=True)
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    dev["fold"] = -1
    for fold, (_, scored_rows) in enumerate(folds.split(dev, dev[LABEL])):
        dev.loc[scored_rows, "fold"] = fold

    holdout_ids = holdout[[ID]].sort_values(ID).reset_index(drop=True)
    dev_folds = dev[[ID, "fold"]]
    return holdout_ids, dev_folds


def check_split(all_ids, holdout_ids, dev_folds):
    """Fail if the two parts overlap, miss an applicant or a fold is unassigned."""
    holdout, dev = set(holdout_ids[ID]), set(dev_folds[ID])
    if holdout & dev:
        raise ValueError(f"{len(holdout & dev)} applicants are in both holdout and development set")
    if holdout | dev != set(all_ids):
        raise ValueError("holdout and development set together do not cover every applicant")
    if not dev_folds["fold"].between(0, N_FOLDS - 1).all():
        raise ValueError("some development rows have no fold")


def read_labels():
    # Only the ID and label are needed to split, so the other columns are not loaded.
    return pd.read_parquet(FEATURES_PATH, columns=[ID, LABEL])


def ensure_split():
    """Create the split files if they do not exist; otherwise confirm they are unchanged.

    Recomputing and comparing (instead of overwriting) means a rerun can never
    quietly move applicants between the holdout and the development set.
    """
    labels = read_labels()
    holdout_ids, dev_folds = make_split(labels)
    check_split(labels[ID], holdout_ids, dev_folds)

    if HOLDOUT_IDS_PATH.exists() and DEV_FOLDS_PATH.exists():
        saved_holdout, saved_folds = load_split()
        if not (saved_holdout.equals(holdout_ids) and saved_folds.equals(dev_folds)):
            raise ValueError("saved split differs from a fresh split; investigate before continuing")
        print("split files already exist and match a fresh split; left unchanged")
    else:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        holdout_ids.to_csv(HOLDOUT_IDS_PATH, index=False)
        dev_folds.to_csv(DEV_FOLDS_PATH, index=False)
        print(f"saved {HOLDOUT_IDS_PATH.relative_to(PROJECT_ROOT)} and {DEV_FOLDS_PATH.relative_to(PROJECT_ROOT)}")

    print(f"development set: {len(dev_folds):,} applicants, holdout: {len(holdout_ids):,} applicants")


def load_split():
    """Return (holdout ids, development folds) as saved on disk."""
    return pd.read_csv(HOLDOUT_IDS_PATH), pd.read_csv(DEV_FOLDS_PATH)


def load_development_set(path=FEATURES_PATH):
    """The feature table restricted to the development set, with its fold column.

    Holdout rows are dropped right after reading, so code that uses this loader
    never sees them.
    """
    _, dev_folds = load_split()
    features = pd.read_parquet(path)
    dev = features.merge(dev_folds, on=ID, how="inner", validate="one_to_one")
    if len(dev) != len(dev_folds):
        raise ValueError(f"development set has {len(dev)} rows, expected {len(dev_folds)}")
    return dev


def load_holdout_set(path=FEATURES_PATH):
    """The feature table restricted to the holdout applicants.

    Scored only once, by the holdout run (src/scoring.py, run_holdout_once),
    after the model, calibration and cutoff were frozen. Afterwards the rows
    are read only to explain and reproduce those saved results (Step 7
    diagnostics, scoring examples, regression tests), never to change anything.
    """
    holdout_ids, _ = load_split()
    features = pd.read_parquet(path)
    holdout = features.merge(holdout_ids, on=ID, how="inner", validate="one_to_one")
    if len(holdout) != len(holdout_ids):
        raise ValueError(f"holdout has {len(holdout)} rows, expected {len(holdout_ids)}")
    return holdout


def fold_default_rates(dev):
    """Size and default rate per fold, to confirm the stratification worked."""
    table = dev.groupby("fold")[LABEL].agg(applicants="size", default_rate="mean")
    table.loc["all"] = [len(dev), dev[LABEL].mean()]
    table["applicants"] = table["applicants"].astype(int)
    return table


if __name__ == "__main__":
    ensure_split()
    print(fold_default_rates(load_development_set()).round(4).to_string())
