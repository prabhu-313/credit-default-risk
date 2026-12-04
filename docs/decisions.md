# Decisions log

Each entry records a choice made during the project and the reason for it.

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
