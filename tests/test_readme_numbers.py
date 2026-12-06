"""Every number in README.md must come from the saved results or from the code.

reports/results.json is written by the last section of notebook 03 from the
tables it shows. Two checks:
1. each reported result (CLAIMS) appears in the README exactly as formatted here;
2. every number in the README text is either one of those results or a design
   constant read from src/ (CONSTANTS). A number typed by hand that matches
   neither fails the test, so the README cannot drift from the notebooks.
Code blocks, inline code and link targets are skipped: they hold commands,
file names and URLs, not results.

Run with pytest, or directly:  python tests/test_readme_numbers.py
"""

import inspect
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src import evaluate, models, monitor, split  # noqa: E402

README_PATH = PROJECT_ROOT / "README.md"
RESULTS_PATH = evaluate.RESULTS_PATH


# Formats, as the README writes numbers.
def f3(x): return f"{x:.3f}"
def f4(x): return f"{x:.4f}"
def f2(x): return f"{x:.2f}"
def pct0(x): return f"{x:.0%}"
def pct1(x): return f"{x:.1%}"
def pct2(x): return f"{x:.2%}"
def count(x): return f"{x:,.0f}"
def interval(fmt, low, high): return f"{fmt(low)} to {fmt(high)}"


def claims(r):
    """(what, text the README must contain) for every reported result."""
    dev, hold, run = r["development"], r["holdout"], r["holdout_run"]
    lgb, card = hold["metrics"]["lightgbm"], hold["metrics"]["scorecard"]
    policies = hold["policies_profit_in_millions"]
    approve_all, random_rate, model = (policies["approve everyone"], policies["random, same rate"],
                                       policies["model cutoff"])
    out = [
        ("holdout applicants", count(run["rows"])),
        ("development applicants plus holdout", count(dev["applicants"] + run["rows"])),
        ("default rate of application_train",
         pct2((dev["default_rate"] * dev["applicants"] + run["default_rate"] * run["rows"])
              / (dev["applicants"] + run["rows"]))),
        ("application_test applicants", count(r["psi"]["test_applicants"])),
        ("model features", str(r["lightgbm"]["features"])),
        ("scorecard features", str(r["scorecard_features"])),
        ("trees", str(r["lightgbm"]["n_trees"])),
        ("leaves", str(r["lightgbm"]["num_leaves"])),
        ("frozen cutoff", f4(r["cutoff"])),
        ("assumed margin", f2(run["margin"])),
        ("assumed loss rate", f2(run["loss"])),
    ]
    # Development CV table (mean and standard deviation of fold AUC)
    for name, row in dev["cv_auc"].items():
        out += [(f"{name} CV AUC", f3(row["auc_mean"])), (f"{name} CV AUC std", f3(row["auc_std"]))]
    # Holdout metrics against development OOF, with intervals
    for name, table in [("lightgbm", lgb), ("scorecard", card)]:
        for metric, fmt in [("roc_auc", f3), ("gini", f3), ("ks", f3), ("pr_auc", f3), ("brier", f4)]:
            row = table[metric]
            out += [(f"{name} {metric} dev", fmt(row["development_oof"])),
                    (f"{name} {metric} holdout",
                     f"{fmt(row['holdout'])} ({interval(fmt, row['ci_low'], row['ci_high'])})")]
        out += [(f"{name} log loss dev", f3(dev_point(r, name, "log_loss"))),
                (f"{name} log loss holdout", f3(hold["point"][name]["log_loss"]))]
    diff = hold["difference"]["roc_auc"]
    out.append(("AUC difference", f"{f3(diff['estimate'])} AUC ({interval(f3, diff['ci_low'], diff['ci_high'])})"))
    # Calibration
    point = hold["point"]["lightgbm"]
    deciles = hold["deciles"]["lightgbm"]
    out += [("mean predicted", f4(point["mean_predicted"])), ("observed rate", f4(point["observed_rate"])),
            ("top decile predicted", f3(deciles["1"]["mean_predicted"])),
            ("top decile observed", f3(deciles["1"]["default_rate"])),
            ("bottom decile predicted", f3(deciles["10"]["mean_predicted"])),
            ("bottom decile observed", f3(deciles["10"]["default_rate"]))]
    # Decile lift table, one row per decile
    for decile, row in deciles.items():
        out.append((f"decile {decile}", f"| {decile} | {pct1(row['default_rate'])} | {f2(row['lift'])} "
                                        f"| {pct1(row['cumulative_capture'])} |"))
    # Policies
    out += [
        ("approve everyone row", f"| {pct0(approve_all['approval_rate'])} | {pct2(approve_all['default_rate_approved'])} "
                                 f"| {count(approve_all['profit'])} |"),
        ("random approval row", f"| {pct1(random_rate['approval_rate'])} | {pct2(random_rate['default_rate_approved'])} "
                                f"| {count(random_rate['profit'])} "
                                f"({interval(count, random_rate['profit_low'], random_rate['profit_high'])}) |"),
        ("model cutoff row", f"| **{pct1(model['approval_rate'])}** | **{pct2(model['default_rate_approved'])}** "
                             f"| **{count(model['profit'])}** |"),
        ("profit gain over approving everyone", pct0(model["profit"] / approve_all["profit"] - 1)),
        ("rejected share", pct1(hold["rejected_share"])),
        ("default rate of rejected", pct1(hold["rejected_default_rate"])),
        ("defaults captured", pct1(hold["decisions"]["default_capture_rate"])),
        ("repayers rejected", pct1(hold["decisions"]["false_rejection_rate"])),
        ("empirical best cutoff on development", f4(dev["profit_check"]["profit"]["best_cutoff"])),
        ("profit at p* as share of maximum", pct1(dev["profit_check"]["profit"]["share_of_max"])),
    ]
    # Sensitivity
    for row in hold["sensitivity_profit_in_millions"].values():
        out.append((f"sensitivity {row['margin']}, {row['loss']}",
                    f"({f2(row['margin'])}, {f2(row['loss'])}"))
        out.append((f"sensitivity row {row['margin']}",
                    f"| {f4(row['cutoff'])} | {pct1(row['approval_rate'])} | {pct2(row['default_rate_approved'])} |"))
    # Explanations
    reasons = r["explain"]["reason_share"]
    out += [
        ("SHAP share of ext_source_mean", pct1(r["explain"]["shap_share"]["ext_source_mean"])),
        ("external scores among reasons", pct1(reasons["External credit scores"]["any_of_top_three"])),
        ("loan size among reasons", pct1(reasons["Loan size and terms"]["any_of_top_three"])),
        ("instalments among reasons", pct1(reasons["Instalment repayment record"]["any_of_top_three"])),
        ("age among reasons", pct1(r["explain"]["age_reason_share"])),
        ("age among reasons, 60 and over",
         pct1(r["explain"]["age_reason_by_band"]["60 and over"]["age_among_reasons"])),
    ]
    # Population shift
    psi = r["psi"]
    out += [
        ("score PSI", f3(psi["score"]["development OOF vs application_test"]["psi"])),
        ("annuity_to_credit PSI", f2(psi["features"]["annuity_to_credit"]["psi"])),
        ("revolving share in test", pct1(psi["contract_mix"]["Revolving loans"]["application_test"])),
        ("revolving share in development", pct1(psi["contract_mix"]["Revolving loans"]["development"])),
        ("simulated income PSI", f2(psi["simulated"]["AMT_INCOME_TOTAL"]["psi"])),
        ("simulated EXT_SOURCE_3 PSI", f2(psi["simulated"]["EXT_SOURCE_3"]["psi"])),
        ("simulated score PSI", f4(psi["simulated"]["calibrated score"]["psi"])),
    ]
    # Fairness
    fair = r["fairness"]
    out += [
        ("approval women", pct1(fair["gender"]["F"]["approval_rate"])),
        ("approval men", pct1(fair["gender"]["M"]["approval_rate"])),
        ("false rejection men", pct1(fair["gender"]["M"]["false_rejection_rate"])),
        ("false rejection women", pct1(fair["gender"]["F"]["false_rejection_rate"])),
        ("approval under 30", pct1(fair["age"]["under 30"]["approval_rate"])),
        ("approval 60 and over", pct1(fair["age"]["60 and over"]["approval_rate"])),
        ("predicted women", pct1(fair["calibration_gender"]["F"]["mean_predicted"])),
        ("observed women", pct1(fair["calibration_gender"]["F"]["observed_default_rate"])),
        ("predicted men", pct1(fair["calibration_gender"]["M"]["mean_predicted"])),
        ("observed men", pct1(fair["calibration_gender"]["M"]["observed_default_rate"])),
    ]
    return out


def dev_point(r, name, metric):
    return r["development"]["metrics"][name][metric]


def constants():
    """Design constants the README states, read from the code: (number as written, where it comes from)."""
    return [
        (f"{1 - split.HOLDOUT_SHARE:.0%}".rstrip("%"), "development share of the split"),
        (f"{split.HOLDOUT_SHARE:.0%}".rstrip("%"), "holdout share of the split"),
        (str(split.SEED), "random seed"),
        (str(split.N_FOLDS), "number of folds"),
        (f"{models.EARLY_STOPPING_SHARE:.0%}", "early stopping slice"),
        (count(evaluate.N_BOOTSTRAP), "bootstrap samples and random draws"),
        (f"{inspect.signature(evaluate.paired_bootstrap).parameters['level'].default:.0%}", "interval level"),
        (str(models.BASE_SCORE), "scorecard points at the base odds"),
        (str(models.BASE_ODDS), "base odds 50:1"),
        (str(models.PDO), "points to double the odds"),
        (f"+{monitor.INCOME_SHIFT - 1:.0%}", "simulated income shift"),
        (f"{monitor.BLANKED_SHARE:.0%}", "share blanked in the drift demo"),
        *[(str(edge), "age band edge") for edge in monitor.AGE_BAND_EDGES[1:-1]],
        ("3.13", "Python version in requirements.txt"),
        # Small integers: positions in numbered lists and decile labels, the "1" in odds of 50:1 and
        # EXT_SOURCE_1 to 3, and the zero-profit line of the cost formula.
        *[(str(n), "position, label or formula term") for n in range(0, 11)],
    ]


NUMBER = re.compile(r"(?<![\w.])[+-]?\d[\d,]*(?:\.\d+)?%?(?![\w])")


def readme_text_numbers(text):
    """Numbers in the README prose and tables, without code, link targets or list markers."""
    text = re.sub(r"```.*?```", " ", text, flags=re.S)       # fenced code blocks
    text = re.sub(r"`[^`]*`", " ", text)                      # inline code
    text = re.sub(r"\]\([^)]*\)", "]", text)                  # link and image targets
    text = text.replace("SHA-256", "SHA")                     # a name, not a result
    text = re.sub(r"^\s*\d+\.\s", " ", text, flags=re.M)      # numbered list markers
    return [token.rstrip(",") for token in NUMBER.findall(text)]


def check(readme=None, results=None):
    """Lists of problems: claims missing from the README, numbers with no source."""
    readme = readme if readme is not None else README_PATH.read_text(encoding="utf-8")
    results = results if results is not None else json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    reported = claims(results)
    missing = [f"{what}: expected '{text}'" for what, text in reported if text not in readme]

    allowed = {text for text, _ in constants()}
    for _, text in reported:
        allowed.update(token.rstrip(",") for token in NUMBER.findall(text))
    unexplained = sorted({n for n in readme_text_numbers(readme) if n not in allowed})
    return missing, unexplained


def test_every_reported_result_is_in_the_readme():
    missing, _ = check()
    assert not missing, "README does not match reports/results.json:\n" + "\n".join(missing)


def test_every_readme_number_has_a_source():
    _, unexplained = check()
    assert not unexplained, f"numbers in the README with no source in results.json or the code: {unexplained}"


def test_a_changed_number_is_caught():
    readme = README_PATH.read_text(encoding="utf-8")
    missing, unexplained = check(readme.replace("0.783 (0.776", "0.785 (0.776", 1))
    assert missing and "0.785" in unexplained


if __name__ == "__main__":
    missing, unexplained = check()
    print(f"{len(claims(json.loads(RESULTS_PATH.read_text(encoding='utf-8'))))} reported results checked")
    for line in missing:
        print("MISSING  ", line)
    if unexplained:
        print("NO SOURCE", unexplained)
    if missing or unexplained:
        sys.exit(1)
    print("every number in README.md matches reports/results.json or a constant in src/")
