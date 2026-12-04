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
