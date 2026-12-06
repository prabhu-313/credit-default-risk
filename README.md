# Credit Default Risk: from a default probability to a lending decision

Predicting loan default on the Kaggle Home Credit Default Risk data, then turning the predicted probability into an approve or reject decision with stated costs.

## Result

A LightGBM model with Platt calibration, frozen before it ever saw the holdout, scores **ROC-AUC 0.783 (95% interval 0.776 to 0.790)** on 61,503 held-out applicants, against 0.777 out of fold on the development set. Its probabilities are on the right scale (mean predicted 0.0809 against 0.0807 observed), so the cost-based cutoff can be applied to them directly.

At the cutoff implied by the assumed costs (approve when the probability of default is below 0.1429), the policy on the holdout:

| Policy (margin m = 0.10, loss rate L = 0.60, both assumed) | Approval rate | Default rate among approved | Profit (millions, credit-weighted) |
|---|---|---|---|
| Approve everyone | 100% | 8.07% | 1,734 |
| Random approval at the same rate (mean of 1,000 draws) | 84.5% | 8.08% | 1,465 (1,442 to 1,489) |
| **Model cutoff 0.1429** | **84.5%** | **4.85%** | **2,130** |

The model approves the same share as random approval but cuts the default rate among approved applicants from 8.07% to 4.85%, and earns 23% more than approving everyone. The profit figures rest on assumed costs, not on Home Credit's real economics.

![Holdout calibration](reports/figures/holdout_calibration.png)

## Business problem

A lender receives an application and must approve or reject it. Approving a borrower who repays earns a margin; approving one who defaults loses part of the loan; rejecting earns and loses nothing. The model estimates the probability of default, and the decision approves an applicant only when the expected profit is positive.

With a margin m on repaid loans and a loss rate L on defaults, expected profit per unit of credit is (1 - p) x m - p x L, which is zero at **p\* = m / (m + L)**. With the assumed m = 0.10 and L = 0.60, p\* = 0.1429. The credit amount cancels out, so the same cutoff holds for every loan size. This works only if the probabilities are calibrated, which is why calibration is checked as carefully as ranking.

## Data

[Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) (Kaggle): 307,511 labelled applications in application_train.csv, 8.07% of them defaults, plus six history tables (credit bureau loans and their monthly balances, previous Home Credit applications, instalment payments, point-of-sale and cash loan balances, credit card balances). application_test.csv (48,744 applicants, no labels) is used only for the population shift check.

The history tables are aggregated to one row per applicant in DuckDB SQL and joined onto the application table, giving 163 model features. Every feature is defined in [docs/feature_dictionary.md](docs/feature_dictionary.md); data issues and their treatment are in [docs/data_quality_log.md](docs/data_quality_log.md). Gender is never a model input. Age is, by design, and is checked in the fairness step.

**There is no application date**, so no time-based split is possible: the holdout is a random stratified sample from the same period as the training data, and the results say nothing about how the model ages.

## Approach

The project was built in nine steps, which the code comments and [docs/decisions.md](docs/decisions.md) refer to by number:

- Step 0: project setup.
- Step 1: SQL data layer.
- Step 2: holdout split and data quality.
- Step 3: WOE scorecard.
- Step 4: challenger models.
- Step 5: evaluation and calibration.
- Step 6: cutoff, freeze and the single holdout run.
- Step 7: explainability, drift and fairness.
- Step 8: scoring pipeline, tests, app and README.

```mermaid
flowchart LR
    A[Kaggle CSVs] --> B[DuckDB SQL<br>one row per applicant]
    B --> C[features.parquet]
    C --> D[80/20 split<br>holdout set aside]
    D --> E[5-fold CV on development<br>scorecard, logistic, LightGBM]
    E --> F[Calibration and cutoff<br>from out-of-fold predictions]
    F --> G[Freeze CreditScorer]
    G --> H[Single holdout run]
    G --> I[Streamlit demo app]
```

### Validation protocol

1. **Holdout first.** An 80/20 split of application_train, stratified on the label, seed 42, made before any exploration. The holdout IDs and the 5-fold assignment of the development set are saved and loaded everywhere; nothing is ever re-split.
2. **Everything learned from data is fit inside each training fold:** WOE bins, imputers, scalers, category levels and feature screening.
3. **LightGBM early stopping** uses its own slice of about 15% of each training fold, never the fold being scored.
4. **Model choice, calibration and the cutoff come from out-of-fold predictions** on the development set only.
5. **Freeze, then score the holdout once.** The final model is trained on the whole development set and saved together with its calibrator and cutoff as one `CreditScorer` artifact. The holdout is scored once through that artifact. The run records the SHA-256 of each artifact, and every later read of the holdout results re-checks those hashes and refuses if anything changed. Nothing was changed after the run.

### Models

All models use the same saved folds. Mean and standard deviation of the per-fold AUC on the development set:

| Model | AUC (mean of 5 folds) | Standard deviation |
|---|---|---|
| Dummy (predicts the average rate) | 0.500 | 0.000 |
| WOE scorecard (statsmodels Logit, 18 features, points with 600 at 50:1 odds, PDO 20) | 0.749 | 0.003 |
| Regularized logistic regression (scikit-learn pipeline) | 0.765 | 0.002 |
| **LightGBM** (617 trees, 15 leaves, early stopping inside each fold) | **0.777** | **0.001** |

LightGBM is deployed: it ranks best on every metric and in every fold, and SHAP gives it reasons a person can read. The scorecard is kept as a frozen reference and scored on the holdout alongside it. Calibration: Platt (logistic regression on the log-odds) and isotonic were cross-fitted over the saved folds; Platt won for every model.

## Results on the holdout

Each holdout value sits next to the development out-of-fold value. Intervals are 95% percentile intervals from 1,000 bootstrap samples of holdout applicants (seed 42).

| Measure | LightGBM, development OOF | LightGBM, holdout | Scorecard, development OOF | Scorecard, holdout |
|---|---|---|---|---|
| ROC-AUC | 0.777 | 0.783 (0.776 to 0.790) | 0.749 | 0.751 (0.744 to 0.759) |
| Gini | 0.554 | 0.566 (0.552 to 0.580) | 0.497 | 0.503 (0.488 to 0.517) |
| KS | 0.418 | 0.424 (0.413 to 0.440) | 0.376 | 0.377 (0.364 to 0.391) |
| PR-AUC | 0.266 | 0.282 (0.269 to 0.295) | 0.219 | 0.230 (0.220 to 0.242) |
| Brier score | 0.0666 | 0.0659 (0.0645 to 0.0674) | 0.0687 | 0.0684 (0.0668 to 0.0699) |
| Log loss | 0.240 | 0.238 | 0.250 | 0.248 |

Every development value lies inside its holdout interval, so there is no sign of overfitting to the development set. Both models were scored on the same bootstrap samples, so the gap has its own interval: LightGBM leads by 0.032 AUC (0.028 to 0.035).

**Lift by decile** (LightGBM, holdout, riskiest decile first):

| Decile | Default rate | Lift | Cumulative share of defaults |
|---|---|---|---|
| 1 | 30.1% | 3.73 | 37.3% |
| 2 | 15.6% | 1.94 | 56.7% |
| 3 | 9.9% | 1.23 | 68.9% |
| 4 | 7.0% | 0.87 | 77.6% |
| 5 | 5.7% | 0.70 | 84.7% |
| 6 | 4.1% | 0.51 | 89.8% |
| 7 | 3.2% | 0.39 | 93.7% |
| 8 | 2.6% | 0.33 | 97.0% |
| 9 | 1.6% | 0.20 | 99.0% |
| 10 | 0.8% | 0.10 | 100.0% |

![Share of defaults caught](reports/figures/cumulative_capture.png)

**Calibration:** mean predicted 0.0809 against 0.0807 observed; in the riskiest decile 0.298 predicted against 0.301 observed, in the safest 0.011 against 0.008.

**The cutoff.** On development out-of-fold predictions the profit curve peaks at a cutoff of 0.1375, and the formula cutoff 0.1429 keeps 99.9% of that maximum. The formula value was frozen, not the empirical peak, because it follows from the stated assumptions instead of from which development applicants happened to default.

![Profit by cutoff](reports/figures/profit_by_cutoff.png)

On the holdout, the 15.5% of applicants the model rejects default at 25.7% and hold 49.2% of all defaults. The price is that 12.5% of applicants who would have repaid are rejected.

**Sensitivity to the assumed costs** (cutoff from the formula, applied to the holdout):

| (m, L) | Cutoff | Approval rate | Default rate among approved |
|---|---|---|---|
| (0.08, 0.50) | 0.1379 | 83.7% | 4.76% |
| (0.10, 0.60), frozen | 0.1429 | 84.5% | 4.85% |
| (0.12, 0.70) | 0.1463 | 85.1% | 4.93% |

The three pairs keep m / L almost constant, so the decision barely moves; a different ratio (for example a much higher loss rate) would move it more.

## Key findings

- **External credit scores dominate.** The mean of EXT_SOURCE_1 to 3 alone carries 9.5% of all SHAP impact, more than twice the next feature. Then come affordability (credit to goods price, annuity to credit), bureau utilization and Home Credit payment history. The scorecard agrees on the top drivers.
- **Reasons for rejection are grouped.** Related features are summed into one plain-language reason, so a rejection does not list three versions of the same score. External credit scores are among the three reasons for 90.2% of holdout rejections; the next most common are loan size and terms (44.9%) and the instalment repayment record (33.2%).
- **The score is stable on application_test** (PSI 0.005), but one input is not: annuity to credit has PSI 1.01, because the test set holds almost no revolving loans (0.9% against 9.5% in development) and fewer long-term loans. It is a difference in loan mix, not a data error.
- **The drift check catches known problems.** In a simulated drift (income +20%, EXT_SOURCE_3 blanked for 30% of applicants), PSI flags income at 0.63 and EXT_SOURCE_3 at 0.28, while the score itself moves only 0.0008: monitoring the score alone would miss both.
- **Outcomes differ by gender and age, and mostly follow observed default rates.** Women are approved at 87.0%, men at 79.8%; a man who repays is rejected 16.3% of the time, a woman 10.6%. Applicants under 30 are approved at 72.8%, those 60 and over at 95.3%.

![SHAP global importance](reports/figures/shap_global_bar.png)

![PSI development versus application_test](reports/figures/psi_dev_vs_test.png)

![Fairness on the holdout](reports/figures/fairness_holdout.png)

## How to run from scratch

Requires Python 3.13 on Windows (PowerShell shown; the code itself uses pathlib and runs on any OS).

```powershell
# 1. Environment
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# 2. Data: accept the competition rules on Kaggle first, put kaggle.json in %USERPROFILE%\.kaggle
python -m kaggle competitions download -c home-credit-default-risk -p data/raw
Expand-Archive data/raw/home-credit-default-risk.zip -DestinationPath data/raw

# 3. Features: data/processed/features.parquet, the holdout split, the feature dictionary,
#    then the application_test features for the population shift check
python -m src.features
python -m src.features --test

# 4. Notebooks, in order (02 trains the models, 03 freezes the scorer and runs the holdout once)
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/01_data_and_features.ipynb
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/02_models.ipynb
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/03_decision_and_monitoring.ipynb

# 5. Example applicants for the app and the regression test (written once, after the holdout run)
python -c "from src.scoring import save_scoring_examples; save_scoring_examples()"

# 6. Tests (includes the check of every number in this README against reports/results.json)
python -m pytest -q

# 7. Demo app
python -m streamlit run app/app.py
```

Tools are started with `python -m` because some antivirus products block the launcher executables inside a virtual environment.

The split, the frozen scorers and the holdout run are write-once: rerunning a notebook checks them instead of overwriting them. A run from scratch has none of them yet, so it trains, freezes and scores the holdout anew. DuckDB sums floating-point values in parallel, so a rebuilt feature table can differ from this run in the last digits, and the retrained model's results can then differ slightly from the numbers above.

## Demo app

`app/app.py` lets you pick one of 20 saved holdout applicants, edit income and credit amount (the ratios built on them are recomputed so the row stays consistent), and see the calibrated probability, the decision at the frozen cutoff and the top three reasons. The sidebar shows the cutoff and expected profit that other values of m and L would imply; the decision itself always uses the frozen cutoff. It scores through the same `CreditScorer` as the holdout run, and a test confirms it shows exactly the saved holdout probability for an unedited applicant. It is a demonstration on public data, not a lending tool.

## Project structure

```
sql/            one DuckDB file per history table, plus the final join
src/            features.py, split.py, explore.py, woe.py, models.py, evaluate.py,
                scoring.py (CreditScorer, freezing, the holdout run), explain.py (SHAP, reasons),
                monitor.py (PSI, drift demo, fairness)
notebooks/      01_data_and_features, 02_models, 03_decision_and_monitoring
app/            Streamlit demo
tests/          pytest tests, including frozen-artifact regression tests and the README check
docs/           feature dictionary, data quality log, decisions log, one-page summary
reports/        figures used here, and results.json with every reported number
data/, models/  created locally, never committed
```

Every modelling choice and its reason is logged in [docs/decisions.md](docs/decisions.md). A one-page summary for non-technical readers is in [docs/summary.md](docs/summary.md).

## Limitations and next steps

- **No application date.** The split is random, not by time, so the holdout measures performance on the same population and period, not on future applicants.
- **Assumed costs.** m = 0.10 and L = 0.60 are assumptions, not estimates; the data has no prices or recoveries. The cutoff and all profit figures depend on them.
- **Selection bias.** Only applicants Home Credit accepted appear in the data. The model and the policy are not validated on applicants the original process rejected; reject inference is out of scope.
- **Age can appear as a decline reason.** Age is a model input, and "Age" is among the three reasons for 0.8% of holdout rejections (3.8% of rejected applicants aged 60 and over). Whether a lender may use or state it is a legal question this project does not answer.
- **Gender miscalibration.** Gender is not an input, but one cutoff treats groups alike only if a probability means the same in each. It does not quite: the model predicts 7.4% for women (7.0% observed) and 9.5% for men (10.2% observed), so it slightly overstates women's risk and understates men's. The fairness view is a learning exercise, not a compliance check.
- **Loan-mix shift in application_test.** The test applicants hold far fewer revolving and long-term loans. The score is stable, but performance on that mix is not measured, because the test set has no labels.
- **Holdout rows were read after the single run** only to reproduce and explain the saved results (regression tests, SHAP explanations, the app's sample applicants). Nothing was refit, recalibrated or re-cut, and no reported number changed.
- **Next steps:** a time-based validation if dated data were available, real margin and recovery figures, reject inference, monitoring on a schedule, and a review of age as an input and as a stated reason.

## License and data usage

The code is released under the [MIT License](LICENSE). The data is not part of this repository and not covered by that license: it belongs to Home Credit and is provided through Kaggle under the [competition rules](https://www.kaggle.com/competitions/home-credit-default-risk/rules), which you must accept before downloading it. Do not redistribute the data.
