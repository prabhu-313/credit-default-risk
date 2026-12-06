# Decisions log

Each entry records a choice made during the project and the reason for it.

## Project steps

- Step 0: project setup.
- Step 1: SQL data layer.
- Step 2: holdout split and data quality.
- Step 3: WOE scorecard.
- Step 4: challenger models.
- Step 5: evaluation and calibration.
- Step 6: cutoff, freeze and the single holdout run.
- Step 7: explainability, drift and fairness.
- Step 8: scoring pipeline, tests, app and README.

## Step 0: Project setup

- **Python 3.13 in a local .venv.** It is the interpreter installed on the development machine, and all required libraries install cleanly on it.
- **requirements.txt pins direct dependencies only.** Exact versions keep the project reproducible, while leaving out transitive packages keeps the file short and readable. pip resolves the rest.
- **Empty tracked folders hold a .gitkeep file.** Git does not track empty folders, and the layout should exist after a fresh clone. data/ and models/ are ignored entirely and are created by the code that writes to them.
- **src/ is a package (src/__init__.py)** so notebooks, tests and the app can import from it the same way.

## Step 1: SQL data layer

- **Feature SQL reads views, not file paths.** src/features.py creates DuckDB views (raw_application, raw_bureau, ...) over the CSVs, and each file in sql/ reads only those views. The SQL stays portable, and the same files can be pointed at application_test.csv for the drift check later.
- **DAYS_* sign convention verified on real rows.** Every DAYS_* column in application_train, bureau, previous_application and installments_payments has a maximum of 0 or below (apart from the 365243 placeholders), and MONTHS_BALANCE runs from -96 to 0. Negative means "before the application", so "last 12 months" is DAYS >= -365. bureau DAYS_CREDIT_ENDDATE and DAYS_CREDIT_UPDATE do have positive values (planned end dates in the future); they are not used in time windows.
- **DAYS_EMPLOYED = 365243 set to NULL with days_employed_anomaly_flag.** 55,374 rows (18.0%) carry the placeholder. years_employed is NULL for them as well.
- **previous_application DAYS_FIRST_DRAWING, DAYS_FIRST_DUE, DAYS_LAST_DUE and DAYS_TERMINATION also use 365243.** None of these columns are used in this step, so no fix is applied yet.
- **All raw application columns are kept in the feature table.** Screening happens per fold in later steps, not here. CODE_GENDER stays in the table for the fairness check only.
- **ext_source_mean and ext_source_min use whichever sources are present; ext_source_product is NULL unless all three are.** A mean over the available scores is still informative, while a product of fewer terms would sit on a different scale.
- **Bureau aggregation (bureau.sql).** 85.7% of train applicants have at least one bureau loan. bur_active_utilization is debt over credit amount on active loans only, because closed loans carry no debt and would pull the ratio toward zero. It is NULL for the 54K bureau applicants with no active loan.
- **Bureau utilization tails are kept as they are in this step.** 909 applicants have negative utilization (negative reported debt, likely overpayments) and 467 are above 1.5 (debt larger than the reported credit amount). Outlier handling is decided in Step 2 on the development set only.
- **Bureau amounts are summed across currencies.** 99.9% of bureau loans are in "currency 1" and the data gives no exchange rates, so converting is not possible and the effect is negligible.
- **Bureau balance rolled up in two stages (bureau_balance.sql).** Monthly rows first become one row per bureau loan (months reported, months with known status, late months, worst status), then join to bureau and roll up to the applicant. Only 30.0% of train applicants have any bureau balance history, so these features are NULL for most rows.
- **STATUS 'C' (closed) counts as a known on-time month, 'X' (unknown) is excluded from the late share.** A closed loan is not late, so 'C' belongs in the denominator. 'X' says nothing about lateness. 2.1% of applicants with balance history have only 'X' months, so their late share and worst status are NULL.
- **bb_late_month_share pools months across loans** (total late months over total known months) instead of averaging per-loan shares, so a short loan does not count as much as a long one.
- **bb_months_history is the longest single-loan history**, not the sum, because the loans overlap in time.
- **Previous applications (previous_application.sql).** 94.6% of train applicants have at least one earlier application. "Granted amount" is the mean AMT_CREDIT over approved applications only, because refused and cancelled rows record an offer that was never paid out. It is NULL for the 0.3% of applicants with no approval.
- **prev_last_decision breaks ties on SK_ID_PREV.** Several applications can share the same DAYS_DECISION, so the most recent one is chosen by DAYS_DECISION and then SK_ID_PREV. Otherwise the result could change between runs.
- **All previous application rows are used, including those with FLAG_LAST_APPL_PER_CONTRACT = 'N'.** Those rows are earlier versions of an application on the same contract. They are rare, and keeping them keeps the definition simple: every application the client submitted.
- **Installments collapsed to one row per installment before aggregating (installments_payments.sql).** 640,905 installments were paid in several parts. The amount due repeats on every part and never varies within an installment (verified), so it is taken once, payments are summed, and the installment counts as paid on the day of its last part. Without this, each partial payment would count as a separate installment.
- **Null DAYS_ENTRY_PAYMENT: 2,905 raw rows across 1,249 applicants.** AMT_PAYMENT is also null on every one of them, so these are installments with no payment recorded. Treatment: they are left out of the late share and max days late (lateness cannot be measured without a payment date), and they count as paid = 0 in the paid-to-due ratio, where an unpaid installment does carry information. The count is small compared with 13.6M rows, so the choice barely moves the features.
- **Days late is floored at zero.** Paying early is not negative lateness, and without the floor early payers would lower the max days late.
- **Installment time windows use DAYS_INSTALMENT (due date) >= -365 and >= -180.** These features are NULL when nothing fell due in the window (26% and 38% of applicants with installment history). Every DAYS_ENTRY_PAYMENT is -1 or earlier, so no payment after the application date leaks in.
- **POS and cash balance (pos_cash_balance.sql).** 94.1% of train applicants have POS or cash loan history. Mean DPD and past-due share are taken over all loan-months. pos_months_history counts distinct calendar months, so two loans running at the same time do not double the history. The very large DPD values (max 4,231 days) are real long-running arrears in the raw data and are kept; outliers are reviewed in Step 2.
- **Credit card balance (credit_card_balance.sql).** Only 28.3% of train applicants have a Home Credit card. Utilization is averaged over card-months, and months with a zero limit drop out through NULLIF (1.1% of card holders have no usable month, so their value is NULL).
- **Minimum payment misses are measured only in months where a minimum was due.** A month with a missing AMT_PAYMENT_CURRENT counts as paying zero, because no payment was recorded. 32.5% of card holders never had a minimum due (unused cards), so their miss share is NULL rather than 0: "never missed" and "never had to pay" are different situations.
- **Final join (final_join.sql) checks.** Each history table is checked on its own as a left join onto the application table (row count unchanged), then the full join is checked: 307,511 rows = 307,511 distinct SK_ID_CURR = rows in application_train, default rate unchanged at 0.0807. Three applicants were spot-checked by recomputing bureau count, closed share, installment late share and bureau balance late share from the raw rows; all matched.
- **Missing policy for history features.** Count features (bur_loan_count, bur_active_count, bur_loans_last_12m, bb_months_history, prev_count, pos_months_history) are set to 0 when the applicant has no rows in that table, because zero is the true count. Rates, ratios, amounts and maxima stay NULL. "No history" is different from "history with a value of zero", and later steps can treat it as its own bin.
- **DuckDB's GREATEST ignores NULLs, so it is not used for flooring.** The first version of installments_payments.sql floored days late with GREATEST(days_late, 0), which turned unpaid installments (NULL) into 0 and let them into max days late against the stated treatment. 30 applicants were affected. Caught because the null shares of the late share and max days late features did not match, and fixed with an explicit CASE.
- **The feature dictionary is written by the feature build.** `python -m src.features` rewrites docs/feature_dictionary.md from the Kaggle column descriptions (raw columns) and a definition list in src/features.py (engineered columns), and fails if any column of the table is undocumented. A hand-edited dictionary would drift from the table. Missing shares in the dictionary come from the full application_train table. They describe the data, not a modelling choice.
- **No imputation or missing-value flags in the feature table.** Raw columns keep their NULLs. Imputers and missing flags are learned choices (which columns count as "heavily missing" depends on the data), so they are fit inside the CV folds in later steps.

## Step 2: Exploration and data quality

- **Split made before any exploration (src/split.py).** 80/20 holdout with `train_test_split`, stratified on TARGET, seed 42, on rows sorted by SK_ID_CURR so the result does not depend on the parquet row order. The development set is split into 5 folds with `StratifiedKFold(shuffle=True, random_state=42)`. Saved as data/processed/holdout_ids.csv (SK_ID_CURR) and data/processed/dev_folds.csv (SK_ID_CURR, fold). Result: 246,008 development and 61,503 holdout applicants; every fold has 49,201 or 49,202 applicants and a default rate of 0.0807.
- **The split can be recreated but never silently changed.** `ensure_split()` writes the files only if they are missing. If they exist it recomputes the split and fails on any difference, so a rerun cannot move applicants between holdout and development set.
- **The holdout label is not read when checking the split.** Only its IDs and size are checked (disjoint from the development set, together covering every applicant). Stratification is checked on the development folds alone. `load_development_set()` drops holdout rows right after reading the table and is the only loader used before the final evaluation.
- **Feature dictionary missing shares now come from the development set.** This replaces the Step 1 choice of using all rows, so the holdout stays unexamined. `python -m src.features` now builds the table, then creates or checks the split, then writes the dictionary. The changes are small (DAYS_EMPLOYED 18.01% to 17.94%, EXT_SOURCE_1 56.38% to 56.34%).
- **Exploration logic lives in src/explore.py.** The layout in the project brief lists the modules needed for modelling. Exploration tables and plots are also reusable logic, so they get their own module instead of long notebook cells.
- **Fixed age bands (20-25, 25-30, ..., 65-70).** Chosen by hand, not from quantiles, so they are not learned from data and mean the same thing in the fairness step.
- **Data quality thresholds are round numbers from the column definitions** (e.g. utilization above 1.5, DPD above 365 days). They flag rows for a decision; they are not fitted to the data and do not change it.
- **Outliers are kept unchanged in the feature table**, including bureau utilization below 0 and above 1.5 and POS days past due up to 4,231. They are real and carry risk signal. Tails are handled by the models: quantile WOE bins, rank-based tree splits, and any clipping or log transform for the linear model fitted inside the training folds (Step 4). Details per issue are in docs/data_quality_log.md.
- **Rank (Spearman) correlations, not Pearson.** Several features have extreme tails that would dominate Pearson correlation. For the 150 by 150 feature matrix each column is ranked once and pairs are correlated on rows where both are present, a fast close stand-in for exact pairwise Spearman that is enough to find near-duplicates.
- **No feature is dropped in this step.** Near-constant flags, duplicated building columns and highly correlated pairs are all kept. Dropping them is a screening choice, and screening is fitted inside each training fold in Step 3.
- **Plot colours.** Blue for repaid and single-series charts, orange for defaulted, the same in every figure. The pair was checked for colour-blind separation; orange has low contrast on white, so every chart with two classes also has a legend and the class names in text.

## Step 3: Baseline WOE scorecard

- **WOEBinner (src/woe.py).** Up to 8 bins per numeric feature at the training quantiles (1/8 to 7/8). Repeated quantiles collapse, so counts and flags get fewer bins. Edges at or above the training maximum are dropped so the top bin is never empty, and the outer bins are open-ended so any future value falls into a stored bin. Missing values always have their own bin. transform() only reads the stored edges, levels and WOE tables.
- **WOE = ln(share of bads / share of goods), with 0.5 added to the bad and good count of every bin.** The same smoothing for every feature avoids infinite WOE in a bin with no bads or no goods. Positive WOE means more risk, so all scorecard coefficients should be positive.
- **A bin with no training rows gets WOE 0 (neutral).** This covers a missing bin when training had no NULLs and an empty "other" level. With nothing observed, the smoothing alone would invent a WOE from the overall bad to good ratio.
- **Skipped columns: all missing, or one value with no missing rows.** A single value plus NULLs is kept, because present versus missing can still separate risk.
- **Categorical levels below 1% of training rows, and levels unseen in training, map to "other"; NULL is its own "missing" bin.** The level list is learned inside each training fold.
- **Candidate features fixed before any results.** All numeric columns except SK_ID_CURR, TARGET, fold, CODE_GENDER (policy) and HOUR_APPR_PROCESS_START and WEEKDAY_APPR_PROCESS_START (when the form was filled in, not a property of the applicant). Categoricals: education, income type, family status, housing type and contract type as listed in the brief, plus EMERGENCYSTATE_MODE (treated as yes, no, missing per the data quality log) and prev_last_decision (four levels, clear business meaning). ORGANIZATION_TYPE and OCCUPATION_TYPE are left to the challenger models: with many rare levels, a scorecard would mostly see "other".
- **Screening inside each training fold, in this order:** IV at least 0.02; stability (IV at least 0.02 on each of the 4 saved folds that make up the training rows, bins kept fixed); WOE correlation at most 0.7 with any stronger feature already kept (greedy by IV); at most 20 features by IV; VIF at most 5 (drop the highest and recompute); sign check (drop the most negative coefficient and refit until all are positive). Thresholds are the usual rules of thumb for scorecards, not tuned on results.
- **The cap of 20 features keeps the scorecard readable.** It removes 15 to 17 weak features per fold (IV 0.02 to 0.05). Step 4 shows whether a model without this limit does better.
- **Leakage review (IV above 0.5).** Only ext_source_mean is flagged, with IV 0.600 to 0.609 across the five training folds. Kept: it is the plain average of EXT_SOURCE_1..3 from the application row (sql/application.sql), uses nothing from TARGET or from after the application, and each source alone has IV 0.15 to 0.32, so a higher IV for their average is expected. Its bad rate falls smoothly from 21.7% to 2.1% across its bins, and its AUC on its own is 0.717, not near-perfect separation.
- **VIF step: no drops in any fold.** The correlation filter already removes near copies; in the reporting fit the largest VIF is 2.14, far below the limit of 5.
- **Sign check drops, per fold (value is the coefficient that triggered the drop):**

  | Fold | Feature | Coefficient | Reason |
  |---|---|---|---|
  | 0 | DAYS_BIRTH | -0.147 | negative coefficient |
  | 1 | age_years | -0.216 | negative coefficient |
  | 1 | AMT_CREDIT | -0.159 | negative coefficient |
  | 2 | DAYS_BIRTH | -0.239 | negative coefficient |
  | 2 | AMT_CREDIT | -0.200 | negative coefficient |
  | 3 | DAYS_BIRTH | -0.272 | negative coefficient |
  | 3 | AMT_CREDIT | -0.129 | negative coefficient |
  | 4 | DAYS_BIRTH | -0.227 | negative coefficient |
  | 4 | AMT_CREDIT | -0.148 | negative coefficient |
  | all dev (reporting fit) | DAYS_BIRTH | -0.240 | negative coefficient |
  | all dev (reporting fit) | AMT_CREDIT | -0.169 | negative coefficient |

  Age (DAYS_BIRTH or its copy age_years, whichever survived the correlation filter) is predictive alone (IV 0.086), but its WOE correlates with years_employed (0.54), income type (0.50, pensioners) and the external scores, which carry its effect; what is left points the wrong way. AMT_CREDIT overlaps with AMT_GOODS_PRICE (the loan mostly pays for the goods). In fold 0 AMT_CREDIT was removed earlier by the size cap. Both stay available to the challenger models, and age is still checked in the fairness step.
- **The scorecard is fitted on the whole development set for reporting only.** IV, coefficients, intervals, VIF and points come from this fit; its quality is judged by the out-of-fold results. Same procedure, still no holdout.
- **Bad rate trend per bin is a diagnostic, not a filter.** Of the 17 numeric features in the reporting scorecard, 11 move steadily, 4 reverse once, and annuity_to_credit (5 direction changes) and AMT_GOODS_PRICE (3) are not monotonic. Bins are not merged by hand at this stage; Step 4 compares against models that handle non-linear shapes directly.
- **Points scaling.** 600 points at 50:1 good:bad odds, 20 points to double the odds. The intercept and offset are shared equally across features so a score is the sum of bin points; checked to match the model probability to within 1e-12 points.
- **Out-of-fold predictions saved to data/processed/oof_scorecard.csv** (SK_ID_CURR, fold, prob) for model comparison and calibration in Steps 4 and 5.


## Step 4: Challenger models

- **Same folds for every model.** All challengers use the saved 5 development folds and the shared loop cross_validate_model() in src/models.py; each fold model sees only the other four folds. The scorecard is not refitted: its Step 3 OOF predictions are read from oof_scorecard.csv and checked to have exactly the saved fold of every development applicant.
- **Inputs: the scorecard's exclusion list, applied to everything.** SK_ID_CURR, TARGET, fold, CODE_GENDER (policy) and the two form-timing columns (HOUR_APPR_PROCESS_START, WEEKDAY_APPR_PROCESS_START) are never inputs. That leaves 148 numeric and 15 categorical columns. Unlike the scorecard, the challengers get every categorical, including ORGANIZATION_TYPE (58 levels) and OCCUPATION_TYPE.
- **Categoricals are converted to text with one missing marker.** EMERGENCYSTATE_MODE holds True, False and None; as text it becomes "True", "False" and missing, the same as every other categorical.
- **Logistic regression preprocessing, fitted inside the fold as one scikit-learn Pipeline:**
  - Numeric columns are clipped at the training 1st and 99th percentiles, then median imputed with a missing flag for every column that had NULLs in training, then standardized.
  - Clipping replaces a log transform: it needs no sign assumptions (several features can be negative) and stops a few extreme values (utilization, days past due) from dominating a linear fit.
  - Categoricals are one-hot encoded with NULL as its own level. Levels under 0.5% of training rows, and levels unseen in training, share one "infrequent" column.
  - L2 penalty, lbfgs solver.
- **LightGBM categoricals.** Levels are learned on the rows the model is fitted on and stored with the model (CategoryLevels). An unseen level at scoring time becomes missing rather than borrowing another level's code. LightGBM's own minimum of 100 rows per category split handles rare levels, so no manual merging.
- **Early stopping on its own slice.** Inside each training fold a stratified 15% slice (seed 42) is held back. The model is fitted on the other 85% and stops when AUC on the slice has not improved for 100 rounds. The scored fold is never used for the tree count.
- **Base LightGBM settings, set before tuning, as common starting values for a table of this size:**
  - learning rate 0.05
  - 31 leaves, at least 100 rows per leaf (about 8 defaults)
  - 50% of features per tree, 80% of rows per tree
  - L2 regularization 1
  - deterministic training with seed 42
- **Light tuning, chosen by mean out-of-fold AUC over the 5 folds:**

  | Model | Setting | OOF AUC mean | Std | Chosen |
  |---|---|---|---|---|
  | Logistic | C = 0.01 | 0.7649 | 0.0018 | yes |
  | Logistic | C = 0.1 | 0.7647 | 0.0018 | |
  | Logistic | C = 1.0 | 0.7646 | 0.0017 | |
  | LightGBM, 31 leaves | no class weighting | 0.7770 | 0.0011 | yes |
  | LightGBM, 31 leaves | scale_pos_weight = goods/bads | 0.7755 | 0.0011 | |
  | LightGBM, unweighted | 15 leaves (617 trees on average) | 0.7771 | 0.0011 | yes |
  | LightGBM, unweighted | 31 leaves (354 trees) | 0.7770 | 0.0011 | |
  | LightGBM, unweighted | 63 leaves (262 trees) | 0.7760 | 0.0014 | |

  All differences within a model type are at or below the fold standard deviation, so the settings matter little. The rule (best mean OOF AUC) was applied as is.
- **Class weighting off.** It was slightly worse out of fold (0.7755 against 0.7770). It would also have pushed every probability upward, which calibration would then have to undo. The weighted run's OOF predictions are saved as oof_lightgbm_weighted.csv for reference.
- **Selection on OOF is mildly optimistic.** Eight settings were compared on the same folds, so the winners' OOF AUC is a slightly favourable estimate. The single holdout run at the end of Step 6 is the unbiased check.
- **Result:**

  | Model | AUC mean | Std |
  |---|---|---|
  | Dummy | 0.500 | 0.000 |
  | Scorecard | 0.749 | 0.003 |
  | Logistic | 0.765 | 0.002 |
  | LightGBM | 0.777 | 0.001 |

  The order is the same in every fold. Nothing is near 0.90, and the top LightGBM features by gain (the external scores, annuity to credit, credit to goods price, utilization, late installments) are the ones the scorecard already found, so there is no sign of leakage.
- **Final tree count: the mean of the five fold best iterations, rounded (700, 981, 502, 425 and 477, giving 617).** The final model is trained on all 246,008 development rows, so no slice is left for early stopping. Each fold model was fitted on 68% of the development set (80% times 85%). With more data the best tree count usually grows a little, so 617 is, if anything, slightly conservative. This is kept simple rather than scaled.
- **Saved artifacts (models/ is not committed):**
  - models/lightgbm_final.joblib holds the fitted model, its category levels and its ordered list of 163 features.
  - models/lightgbm_final.json holds the version tag lightgbm-v1, the tree count, the fold best iterations, the parameters, the features and the category levels.
  - OOF predictions for every model are in data/processed/oof_{dummy,logistic,scorecard,lightgbm,lightgbm_weighted}.csv.
- **Gain importance is the mean over the five fold models, each counted up to its early-stopping tree.** It shows where the trees split, not the direction of an effect; that is left to SHAP in Step 7.


## Step 5: Evaluation

- **The holdout run moved from Step 5 to the end of Step 6.** The validation protocol freezes the model, the calibration and the approval cutoff before the holdout is scored once. The cutoff is chosen in Step 6, so scoring the holdout in Step 5 would have meant either a second holdout run or a cutoff chosen after seeing holdout results. Step 5 therefore uses development out-of-fold (OOF) predictions only. The project plan was updated accordingly: the Step 6 holdout run reports the Step 5 metrics with 1,000-sample bootstrap 95% intervals for AUC and KS, next to the policy results.
- **Metric definitions (src/evaluate.py):**
  - Gini = 2 x AUC - 1.
  - KS = the largest gap between true and false positive rates along the ROC curve.
  - PR-AUC = average precision, whose baseline is the default rate (about 0.08), not 0.5.
  - Log loss clips probabilities to [1e-6, 1 - 1e-6] so a hard 0 or 1 cannot give an infinite value.
- **Decile and calibration tables use equal-size groups by predicted risk,** ranked with ties broken by row order so every group has the same size. Fixed-width probability bins would put nearly every applicant in the first two bins, because most predictions are below 10%.
- **Calibration is cross-fitted on the saved folds.** For each fold, the calibrator is fitted on the OOF predictions of the other four folds and applied to this one. The "after" Brier and log loss are measured on rows the calibrator never saw. The same idea gives the OOF predictions themselves.
- **Two calibrators compared:**
  - Platt is an unpenalized logistic regression on logit(p), with p clipped to [1e-6, 1 - 1e-6].
  - Isotonic is IsotonicRegression clipped to [0, 1] outside the training range.
- **Rule: lowest cross-fitted Brier; a gap under 0.0001 is a tie and goes to Platt.** Platt is smooth, keeps distinct scores distinct and has two parameters. The tolerance was set before seeing results.
- **Result (cross-fitted Brier):**

  | Model | Raw | Platt | Isotonic | Chosen |
  |---|---|---|---|---|
  | Scorecard | 0.06875 | 0.06875 | 0.06877 | Platt |
  | Logistic | 0.06743 | 0.06743 | 0.06746 | Platt |
  | LightGBM | 0.06663 | 0.06662 | 0.06665 | Platt |

  - All three models were already close to calibrated out of fold. The two logistic models are calibrated by construction, and LightGBM was trained without class weights.
  - Isotonic is slightly worse on Brier, log loss and AUC for every model. Its steps fit noise in the four training folds and merge distinct scores.
  - For LightGBM, Platt moves the mean predicted rate from 0.0801 to 0.0807 (observed 0.0807). The fitted map is logit(p_cal) = -0.0210 + 0.9852 x logit(p_raw).
- **The deployed calibrator is refitted on all development OOF predictions** of its model, after the choice above.
- **Transfer assumption.** The calibrator is learned on scores from the five fold models (early stopping, 68% of the development rows each) and applied to the final model (617 trees, all development rows). Their score scales should be close but are not guaranteed identical. The holdout run checked calibration-in-the-large: LightGBM's mean predicted 0.0809 against 0.0807 observed, so the calibrator transferred to the final model.
- **Deploy LightGBM with Platt calibration.** It leads on every OOF metric:

  | Measure | LightGBM | Logistic | Scorecard |
  |---|---|---|---|
  | AUC | 0.777 | 0.765 | 0.749 |
  | KS | 0.418 | 0.398 | 0.376 |
  | PR-AUC | 0.266 | 0.250 | 0.219 |
  | Calibrated Brier | 0.0666 | 0.0674 | 0.0688 |

  It leads in every fold (Step 4) and catches the most defaults at every rejection rate. Rejecting the riskiest 20% catches 55% of defaults, against 51% for the scorecard. Explainability comes from SHAP reason codes in Step 7. The scorecard stays as the readable reference and the fallback. The logistic regression does not add enough over either to be deployed.
- **CreditScorer v1 (src/scoring.py)** holds:
  - the final LightGBM, with its category levels and ordered list of 163 features;
  - the Platt calibrator;
  - the version tag lightgbm-v1-platt;
  - cutoff None, to be frozen in Step 6.

  It rejects a non-DataFrame, an empty input or any missing required column, ignores extra columns, and reorders the columns to the training order before scoring. It is saved as models/credit_scorer.joblib (not committed).
- **Cutoff input for Step 6:** LightGBM's cross-fitted calibrated OOF probabilities, saved to data/processed/oof_lightgbm_calibrated.csv. Each development applicant's probability comes from a model and a calibrator that never saw them.


## Step 6: Business threshold and the holdout run

- **Assumptions, not estimates: margin m = 0.10, loss rate L = 0.60.** A repaid loan earns 10% of its credit amount over its life, a default loses 60% of it, a rejection earns and loses nothing. The data holds no prices or recoveries, so these are stated, not fitted. Cutoff p* = m / (m + L) = 0.1429: approve when the calibrated probability is below it.
- **Profit is weighted by AMT_CREDIT.** A repaid loan earns m x AMT_CREDIT, a default loses L x AMT_CREDIT, so profit is in currency as a lender books it. Because margin and loss scale with the same amount, the amount cancels out of the break-even and p* is the same for every loan size. The profit curve is also drawn with every loan counted as one unit, as a check.
- **Profit curve on realized outcomes.** On LightGBM's cross-fitted calibrated OOF probabilities, cutoffs from 0.01 to 0.50 in steps of 0.0025 (plus p* itself), profit summed over approved development applicants with their actual outcomes.
- **Result:** the empirical maximum is at 0.1375 in both measures; profit at p* is 99.9% of it. Every cutoff from 0.11 to 0.17 keeps at least 98.9% of the maximum, so the gap is within noise. At p*: 84.5% approved, 5.0% default rate among approved (8.1% overall). The formula landing on the empirical peak also confirms that the calibrated probabilities are on the right scale.
- **The frozen cutoff is the formula p*, not the empirical maximum.** The maximum depends on which development applicants happened to default; p* follows from the stated assumptions and moves with them in a known way. The empirical curve is only a check.
- **Two frozen scorers, same cutoff.** models/credit_scorer.joblib is the deployed LightGBM with Platt calibration (lightgbm-v1-platt). models/credit_scorer_scorecard.joblib is the reference scorecard (scorecard-v1-platt): `fit_scorecard` on the whole development set, the same deterministic procedure as the Step 3 reporting fit, with the Platt calibrator fitted on its OOF predictions in Step 5. Both go through CreditScorer, so the holdout run scores both the same way.
- **The scorecard's statsmodels result is stripped of its training data before freezing** (`remove_data()`). It held a copy of all 246,008 development rows and made the artifact 120 MB; without it the file is 0.26 MB. Predictions were checked to be identical on 5,000 development rows. This was done before the holdout run.
- **Freezing is write-once.** `freeze_scorer()` saves an artifact the first time. Afterwards it never overwrites: it checks that the saved scorer has the same version, cutoff, features and probabilities on 1,000 development rows as the one the notebook builds, and stops with an error otherwise. Changing a frozen artifact has to be done by deleting it on purpose. The Step 5 cell that saved the scorer without a cutoff now only builds it in memory. Confirmed by running the notebook twice: the second run checked both files and left them unchanged.
- **SHA-256 of each frozen file** is printed when freezing and recorded by the holdout run.
- **The holdout run is write-once.** `run_holdout_once()` reads the holdout rows (through `split.load_holdout_set()`, used nowhere else), scores them through the two frozen files (not in-memory objects, so what is scored is exactly what is hashed), and writes data/processed/holdout_predictions.csv (ID, label, AMT_CREDIT, raw and calibrated probability and decision for both models) and data/processed/holdout_run.json (time, row count, default rate, m, L, and the path, SHA-256, version and cutoff of each artifact). If both files exist it does nothing. Scored once on 2026-12-05 (05:53 UTC). A full rerun of the notebook afterwards left both result files and both artifacts byte-identical.
- **Reported holdout numbers come only from the saved predictions,** through `load_holdout_results()`, which hashes both artifact files again and refuses to return the results if either differs from the recorded hash. A test covers the refusal on a synthetic artifact.
- **Bootstrap: 1,000 paired draws, seed 42.** Each draw resamples holdout applicants once and scores both models on that sample, so the LightGBM minus scorecard difference has its own interval. Percentile 95% intervals for AUC, Gini, KS, PR-AUC and Brier; log loss as a point value.
- **Random approval baseline:** 1,000 draws (seed 42), each approving exactly as many applicants as the model, at random. The mean is reported, with the 2.5th and 97.5th percentiles of profit.
- **Holdout results (reported as computed; nothing was changed after the run):**

  | Measure | LightGBM | Scorecard |
  |---|---|---|
  | AUC (95% interval) | 0.783 (0.776 to 0.790) | 0.751 (0.744 to 0.759) |
  | KS | 0.424 (0.413 to 0.440) | 0.377 (0.364 to 0.391) |
  | PR-AUC | 0.282 (0.269 to 0.295) | 0.230 (0.220 to 0.242) |
  | Brier | 0.0659 (0.0645 to 0.0674) | 0.0684 (0.0668 to 0.0699) |
  | Mean predicted / observed | 0.0809 / 0.0807 | 0.0802 / 0.0807 |

  Every development OOF value lies inside its holdout interval. LightGBM leads by 0.032 AUC (0.028 to 0.035).

  | Policy (m = 0.10, L = 0.60) | Approval rate | Default rate among approved | Profit (millions) |
  |---|---|---|---|
  | Approve everyone | 100% | 8.07% | 1,734 |
  | Random, same rate (mean of 1,000) | 84.5% | 8.08% | 1,465 (1,442 to 1,489) |
  | Model cutoff 0.1429 | 84.5% | 4.85% | 2,130 |

- **Sensitivity (formula cutoffs on the holdout):** (0.08, 0.50) gives cutoff 0.138, 83.7% approved, 4.76% default among approved; (0.10, 0.60) gives 0.143, 84.5%, 4.85%; (0.12, 0.70) gives 0.146, 85.1%, 4.93%. The ratio m / L barely changes across the three pairs, so neither does the decision. The frozen policy stays at (0.10, 0.60).
- **Investigations after the holdout run are diagnostic only.** No retraining, recalibration, feature or cutoff change follows from holdout results. If anything has to change later, the numbers above stay the reported result, and the change and its reason are logged here for the README.
- **Selection bias.** Only applicants Home Credit accepted appear in the data, so neither the model nor the policy profit is validated on applicants the old process rejected. Noted in the notebook; reject inference is out of scope.


## Step 7: Explainability, population shift and fairness

- **Diagnostics only.** Step 7 reads the frozen scorers and the saved holdout results; nothing is refit, recalibrated, re-cut or re-scored, and no finding feeds back into the model. The notebook ends by checking that both artifact SHA-256 values still equal holdout_run.json and that holdout_predictions.csv is byte-for-byte unchanged since the start of the section.
- **Holdout access.** Feature rows only through `load_holdout_set()`; probabilities and decisions only through `load_holdout_results()`, which re-hashes the artifacts.
- **Test feature table built with the Step 1 SQL.** `build_features()` now takes the application CSV and a `has_label` flag; with `has_label=False` only the default-rate check is skipped. `python -m src.features --test` writes data/processed/features_test.parquet (48,744 rows, one per applicant) and checks its schema equals the training table minus TARGET.
- **The refactor did not change Step 1.** The training table was rebuilt to a temporary path and compared with data/processed/features.parquet (never overwritten): same 168 columns in the same order, same dtypes, identical non-float values and null patterns. Float values differ in the last bits (largest relative difference 7e-15) in 7 SUM/AVG columns on some rows. The unchanged Step 1 code shows the same kind of difference when rebuilt: DuckDB sums floats in parallel and the order varies between runs. Floats were therefore compared at a relative tolerance of 1e-12 and pass.
- **New module src/explain.py.** The planned layout has no place for SHAP and reason codes (monitor.py is for drift, scoring.py for the frozen scorer), so they get their own module. In Step 8 the scorer (and through it the app) uses `grouped_reason_codes` from it, which sums related features into plain-language groups; the feature-level `reason_codes` is used only in the Step 7 diagnostics.
- **SHAP in log-odds.** `TreeExplainer` on the frozen LightGBM's raw output. Platt calibration is monotonic, so directions carry over to the calibrated probability. Every call checks that base value plus contributions equals the model's raw score (tolerance 1e-6).
- **Global SHAP on 20,000 development applicants** (random, seed 42): describes what the model learned, and is quick to compute.
- **Local examples chosen by rule:** among approved and among rejected holdout applicants, the one whose saved calibrated probability is closest to that group's median (ties to the lower ID). The scorer reproduces the saved probabilities for both.
- **Scorecard driver strength = coefficient x standard deviation of WOE** on the same 20,000 rows. The frozen statsmodels result lost its parameter names when its data was stripped in Step 6; names are restored by position (intercept first, then the features in model order), checked by rebuilding the scorecard's probabilities exactly.
- **Reason codes = the three largest positive SHAP contributions.** Features that lowered the risk are never reasons for rejection; fewer than three are returned if fewer push up. On the holdout rejections, external-score variants dominate (ext_source_mean is a top-three reason for 85%). Grouping related features into one displayed reason was done in Step 8 (see Step 8, part A).
- **PSI design (src/monitor.py):**
  - bins fixed on the development set: 10 quantile bins for numeric values (deduplicated edges, open outer bins), one bin per level for categories plus an "unseen level" bin;
  - missing is always its own bin;
  - empty bins floored at a share of 0.0001 so the logarithm stays finite;
  - bands (rule of thumb): below 0.10 stable, 0.10 to 0.25 moderate, above 0.25 major.
- **Score PSI reference = LightGBM's cross-fitted calibrated OOF probabilities**, not the final model's in-sample development scores, which would be more spread out than any new applicant's and show shift that is not there. Sanity comparison: development OOF vs saved holdout probabilities, PSI 0.0001.
- **Top 15 features for PSI = top 15 by mean |SHAP|.**
- **Population shift, not time drift.** application_test has no dates; the comparison is between two populations from the same release.
- **Finding: annuity_to_credit PSI 1.01.** Investigated, not a build error: the test set has no loans in the development set's longest-term decile and twice its share of short-term loans, and revolving loans drop from 9.5% to 0.9%. AMT_CREDIT and AMT_ANNUITY are each stable. Score PSI stays 0.005. Recorded as a product-mix difference; no change to the model.
- **Simulated drift demo** on a copy of the development set: income x 1.2 (income ratios recomputed) and EXT_SOURCE_3 blanked for a random 30% (combined external-score features recomputed with the SQL rules), seed 42. Age is the unchanged control.
- **Fairness:** on the holdout at the frozen cutoff, by CODE_GENDER (F, M; the 2 XNA applicants excluded) and fixed age bands under 30, 30-39, 40-49, 50-59, 60 and over. The bands are broader than the 5-year exploration bands so each has enough defaulters. Measures: approval rate, default rate among approved, default capture rate (defaulters rejected), false rejection rate (repayers rejected), each with a 95% percentile bootstrap interval from 1,000 resamples within the group (seed 42), computed for every group since it is cheap. Calibration by group (mean predicted vs observed default rate) is added because one cutoff only treats groups alike if a probability means the same in each. Learning project, not a compliance check.

## Step 8, part A: scoring pipeline and tests

- **New module src/explain.py added to the planned project layout,** as decided in Step 7.
- **The frozen artifacts are not rebuilt.** They are pickled `CreditScorer` objects; pickle keeps only the fields (model, calibrator, version, cutoff) and takes methods from the current class. Part A therefore adds methods only, no fields, and the two frozen files load unchanged. Both SHA-256 values still equal data/processed/holdout_run.json, and a test checks this on every run.
- **`CreditScorer.score(frame)`** returns, per input row, the calibrated probability, the decision ("approve" below the frozen cutoff, otherwise "reject") and `reason_1` to `reason_3`. `decide(frame)` gives the decision alone, `reasons(frame)` the reasons whatever the decision.
- **Input validation** (unchanged rules kept): a DataFrame, not empty, every model feature present, extra columns dropped, columns put in training order. New: numeric features must arrive with a numeric (or boolean) type, otherwise a `TypeError` names the columns. Values are never converted, because a silent conversion (for example of "12,000") could change a score; it also keeps the scores bit-identical to the holdout run. Category columns may hold any text; unseen levels become missing, as frozen in Step 4.
- **Reasons are grouped.** Correlated variants of one idea split SHAP credit and fill the reason slots with the same message: in Step 7, ext_source_mean alone was a top-three reason for 85% of holdout rejections, often next to other external-score variants. `explain.REASON_GROUPS` maps every model feature to one of 21 plain-language groups (for example all EXT_SOURCE_* and ext_source_* features to "External credit scores", the 47 building statistics to "Residence building details"). The mapping lives in code, by explicit name lists and, for whole families, by prefix or suffix (FLAG_DOCUMENT_, _SOCIAL_CIRCLE, _AVG/_MODE/_MEDI, prev_, inst_, pos_, cc_).
- **A feature must match exactly one group.** No match or two matches is an error, not a silent "other", so a new feature has to be labelled on purpose. A test checks all 163 frozen features.
- **Grouped contributions are sums of SHAP values,** which are additive, so a group's sum is exactly its share of the log-odds. Every grouping checks per row that the grouped total equals the feature total (tolerance 1e-9); a test also checks base value plus grouped contributions equals the model's raw score on 500 holdout rows.
- **Reason rules:** only for rejected applicants; only groups whose total is positive (a group that lowered the risk overall is never a reason, even if one member pushed up); at most three, largest first, ties in REASON_GROUPS order; fewer than three if fewer groups raise the risk. SHAP is computed only for the rejected rows.
- **Reasons need the tree model.** The scorecard scorer has no SHAP explainer; asking it for reasons raises a clear error, and `score(frame, n_reasons=0)` works for both scorers.
- **Grouped reasons on the holdout rejections (9,528 applicants, diagnostic only):** "External credit scores" is among the three reasons for 90% and first for 77%. With the variants merged, the other two slots carry different information: loan size and terms (45%), instalment repayment record (33%), credit bureau loans and debt (33%), income type, occupation and employer (25%). Every rejection has three risk-raising groups.
- **Scorecard name restoration moved to src/models.py** (`scorecard_coefficients`, `scorecard_probability_from_coefficients`); notebook 03 calls it. The hand-rebuilt probabilities match the saved holdout scorecard probabilities to 1e-12 (summation order differs from statsmodels, so not bit for bit), and a test confirms that swapping two names would be detected.
- **Feature builder takes an optional `raw_dir`,** so tests run the real SQL on tiny synthetic CSVs. Default behaviour unchanged.
- **Scoring examples:** `save_scoring_examples()` wrote data/processed/scoring_examples.parquet once: full feature rows of 20 holdout applicants (the two Step 7 examples, 394169 approved and 190625 rejected, plus 9 approved and 9 rejected drawn with seed 42) with their probability, decision and reasons. It refuses to write unless the probabilities equal the saved holdout predictions exactly, so it records only what the holdout run produced. It is the regression snapshot for the reasons and the applicant list for the app in part B. Not committed (data/).
- **Holdout rows after the run** are read only to reproduce and explain saved results (tests, examples). Nothing is refit, recalibrated or re-cut, and no reported number changes. The `load_holdout_set()` docstring says so.
- **Test layout.** Synthetic tests (features, WOE, PSI, reasons, scorer behaviour, evaluation) always run. tests/test_frozen_artifacts.py needs models/ and data/processed/, which are not committed, and is skipped when they are absent. With them it checks: artifact hashes, exact reproduction of every saved holdout probability (raw and calibrated) and decision for both scorers, scorecard name restoration, reason groups and additivity on the real model, column-order invariance, and the saved scoring examples.

## Step 8, part B: app, README, summary and final checks

- **Frozen files untouched.** SHA-256 of every file in models/ and data/processed/ was recorded before part B and compared after the final re-run of all three notebooks.
- **The app scores only through `CreditScorer`.** It loads models/credit_scorer.joblib once (`st.cache_resource`) and offers the 20 saved scoring examples (full holdout feature rows), labelled by ID and saved decision. No other applicant data is read.
- **Editing income or credit keeps the row consistent.** `scoring.apply_edits()` sets the two amounts and recomputes the four application ratios built on them (credit to income, annuity to income, credit to goods price, annuity to credit) with the rules of sql/application.sql, NULLIF included. A grep of sql/ confirmed no other feature uses these amounts (prev_mean_amount_granted is a history feature of earlier loans). On all 20 examples, applying unchanged amounts gives the stored row bit for bit, so the Python formulas match the SQL.
- **The annuity moves with the credit amount; the goods price does not.** Scaling the annuity keeps the loan's term and rate; a fixed annuity would quietly describe a longer loan and shift annuity to credit, the feature with the largest population shift. The goods price is what is being bought, so it stays.
- **The cost sliders are what-if only.** The sidebar shows the cutoff m / (m + L) and this loan's expected profit, (1 - p) x m x credit - p x L x credit, for the chosen m and L, and what the decision would be at that cutoff. The decision shown in the main panel always uses the frozen cutoff 0.1429; a test moves the sliders and checks it does not change.
- **Notebook and app agree.** For an unedited applicant the app shows whether its probability equals the saved holdout probability; an app test (Streamlit `AppTest`) checks this for the two Step 7 examples, and the live server was started, answered its health check and home page, and was stopped.
- **Notebook 03 gains section 18, grouped reasons on the holdout rejections,** using the SHAP values of section 13 (diagnostic only, nothing rescored). It also measures how often "Age" is one of the three reasons, for the README limitation: 0.8% of rejections, most often for rejected applicants aged 60 and over (3.8%).
- **Notebook 03 gains section 19, which writes reports/results.json:** every number the README reports, gathered from the tables the notebook already shows (no new scoring). It is small, holds no applicant rows and is committed, so the README can be checked without the data.
- **README numbers are tested.** tests/test_readme_numbers.py checks that each reported result in results.json appears in the README as formatted, and that every number in the README prose and tables is either such a result or a design constant read from src/ (seed, split share, folds, bootstrap draws, points scaling, drift demo settings, age bands). A hand-typed number with no source fails the test. Code blocks, inline code and link targets are skipped. Runs with pytest or as a script.
- **README run instructions use `python -m`** for every tool (pip, kaggle, nbconvert, pytest, streamlit), because antivirus software on the development machine blocks the launcher executables in .venv.
- **License:** MIT for the code. The README's data note points to the Kaggle competition rules and states that the data is neither included nor covered by the license.
- **Final re-run, one notebook at a time.** A first attempt to run the three notebooks back to back was stopped by the machine running low on memory during notebook 02. Each notebook was then run on its own: 01 in under a minute, 02 in about 41 minutes (peak about 2.4 GB for the Python processes), 03 in a few minutes (peak about 2.1 GB). No memory-saving change to the code was needed, and nothing about the models, parameters, folds or seeds changed. Notebook 02 retrains the final LightGBM and writes models/lightgbm_final.*; both files came out byte-identical to the saved ones.
- **Hash comparison after the re-run:** all 17 files in models/ and data/processed/ (frozen scorers, holdout predictions and run record, split files, OOF predictions, feature tables, scoring examples) are byte-identical to their state before part B.
- **shap_beeswarm.png changes size on each run** although the SHAP values do not: the beeswarm's vertical jitter of points is random in the plotting library. The figure is illustrative and no reported number comes from it.
