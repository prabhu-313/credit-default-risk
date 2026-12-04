# Data quality log

Issues found in the feature table, measured on the **development set only** (246,008 applicants, the 80% of
application_train outside the holdout). The holdout was not examined. Checks and tables are produced by
`src/explore.py` and shown in `notebooks/01_data_and_features.ipynb`.

General policy: no rows are removed, and nothing learned from data (caps, imputation, level merging, screening) is
applied to the table itself. Those steps are fitted inside each training fold, so the holdout and the scored folds
never influence them.

| Issue | Rows affected (dev) | Decision | Reason |
|---|---|---|---|
| DAYS_EMPLOYED = 365243 placeholder | 44,143 (17.9%) | Set to NULL in the feature build, keep `days_employed_anomaly_flag`; years_employed also NULL | The rows are pensioners and unemployed applicants with no current employer, and they default less than average (5.4% vs 8.1%). The flag carries that signal; the raw value is not a real number of days. |
| ORGANIZATION_TYPE = XNA | 44,143 (17.9%) | Keep as its own level | Exactly the same rows as the DAYS_EMPLOYED placeholder: "no employer", not unknown data. |
| FLAG_EMP_PHONE mirrors the placeholder flag (rank correlation -1) | 246,008 | Keep both for now | Applicants with no employer gave no work phone. The duplicate is removed by correlation screening inside the folds (Step 3). |
| Positive DAYS_* values (date after the application) | 0 | None needed | Confirms the sign convention: every date lies before the application. |
| DAYS_LAST_PHONE_CHANGE = 0 | 30,085 (12.2%) | Keep as a value | Could be a real same-day change or a default entry; the default rate (9.5%) is close to average and the value cannot be told apart from a real change. |
| CODE_GENDER = XNA | 2 | Keep; gender is not a model input | Used only in the fairness check, where the 2 rows are too few to form a group and are left out of the gender comparison. |
| NAME_FAMILY_STATUS = Unknown | 2 | Merged into "other" by the rare-level rule (Step 3) | Too rare to estimate a separate effect. |
| Rare categorical levels (under 1% of applicants) | ORGANIZATION_TYPE: 41 of 58 levels, 33,491 rows; NAME_INCOME_TYPE: 4 levels, 40 rows; OCCUPATION_TYPE: 5 levels, 3,554 rows | Merge into "other" inside each training fold; unseen levels map to "other" | Rates on tiny groups are noise (e.g. unemployed 29% on 17 applicants). Merging inside the folds keeps the rule learned from training data only. |
| Heavy missingness: 47 columns over 50% missing (building `*_AVG/_MODE/_MEDI`, OWN_CAR_AGE, EXT_SOURCE_1, ext_source_product, `cc_` and `bb_` history features) | Just over 50% up to 81% per column | Keep NULLs; missing flags and imputers fitted inside folds; WOE gives missing its own bin | Missing is mostly structural (no card, no bureau balance history, no car, no building data) and is itself informative. |
| Building columns come in near-identical triplets (`_AVG`, `_MODE`, `_MEDI`) | All rows; 67 of the 82 column pairs with rank correlation above 0.9 | Keep in the table; correlation and VIF screening inside folds | Choosing which member to keep is a learned choice and belongs inside the folds. |
| bur_active_utilization below 0 | 718 (0.29%) | Keep unchanged | Negative reported debt, most likely overpaid or credited accounts. Default rate is low (4.3%), consistent with that. Removing or flooring would erase a real low-risk signal. |
| bur_active_utilization above 1.5 (max 382.5) | 343 (0.14%) | Keep unchanged | Debt above the reported credit amount (interest, fees or arrears added). Default rate 13.4%, well above average: the tail is real risk. WOE puts it in the top quantile bin, trees split on ranks, and any clipping for the linear model is fitted inside the folds in Step 4. |
| bur_total_debt below 0 | 1,025 (0.42%) | Keep unchanged | Same cause as negative utilization (negative reported debt); default rate 3.9%. |
| pos_max_dpd above 1,000 days (max 4,231) | 1,141 (0.46%); 2,121 above 365 days | Keep unchanged | Long-running arrears on old point-of-sale loans. In the raw monthly table 97% of loans passing 1,000 days stay above it for two months or more (median 22), and the count grows by about 30 days a month: an unpaid loan ageing, not a typing error. pos_mean_dpd (max 2,622) is kept for the same reason. |
| bur_max_days_overdue above 365 days (max 2,792) | 607 (0.25%) | Keep unchanged | Long overdue bureau loans; default rate 10.7%. Same tail handling as above. |
| inst_max_days_late above 365 days (max 2,884) | 2,284 (0.93%) | Keep unchanged | Very late final payments on old installments; same tail handling. |
| bur_total_overdue: max 3.76 million against p99 of 31.5 | 2,088 above p99 | Keep unchanged | Real amounts with a very long tail; handled by binning, trees or fold-fitted transforms. |
| AMT_INCOME_TOTAL above 10 million (max 117 million) | 2 | Keep unchanged | Implausible but possible, and too rare to affect binning or trees. Ratios built on income are equally extreme for these rows; the same tail handling applies. |
| CNT_CHILDREN above 6 (max 19) | 17 | Keep unchanged | Implausible but not impossible; too rare to matter. |
| OWN_CAR_AGE above 60 years (max 91) | 2,640 (1.07%) | Keep unchanged | 2,636 of the 2,640 rows are exactly 64 or 65, which suggests a default entry rather than real car ages, but the default rate (8.5%) is average and the column is screened in Step 3. |
| OBS_30 / OBS_60_CNT_SOCIAL_CIRCLE above 50 (max 348) | 1 | Keep unchanged | A single implausible record. |
| credit_to_goods_price above 2 | 19 | Keep unchanged | Credit can exceed the goods price (insurance, fees); too rare to matter. |
| inst_paid_to_due_ratio above 2 | 2 | Keep unchanged | Early repayment of later installments; too rare to matter. |
| cc_mean_utilization below 0 or above 1.5 | 25 below 0, 3 above 1.5 | Keep unchanged | Negative balances are credits on the card; balances over the limit happen with fees. Too rare to matter. |
| Near-constant columns (one value covers 99% or more) | FLAG_MOBIL and 15 FLAG_DOCUMENT_* columns, plus FLAG_CONT_MOBILE | Keep in the table; screened out by IV inside the folds | `document_count` and `contact_count` already summarise them. Dropping them here would be a data-driven choice made outside the folds. |
| EMERGENCYSTATE_MODE stored as boolean with NULLs | 47.4% NULL | Treat as a three-level categorical (yes, no, missing) | Missing is the largest group and should stay distinct from "no". |
