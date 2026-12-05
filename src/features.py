"""Build the applicant feature table from the raw Kaggle CSVs with DuckDB.

Each file in sql/ aggregates one source table to one row per SK_ID_CURR.
The final join puts them onto the application table and the result is saved
as data/processed/features.parquet.

Run from the project root:  python -m src.features
(add --test to build data/processed/features_test.parquet from application_test.csv instead).
The default run also creates (or checks) the holdout split and rewrites docs/feature_dictionary.md,
so the dictionary always matches the table.
"""

import sys
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow.parquet as pq

from src.split import ensure_split, load_development_set

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
SQL_DIR = PROJECT_ROOT / "sql"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FEATURES_PATH = PROCESSED_DIR / "features.parquet"
FEATURES_TEST_PATH = PROCESSED_DIR / "features_test.parquet"
COLUMN_DESCRIPTIONS_PATH = RAW_DIR / "HomeCredit_columns_description.csv"
DICTIONARY_PATH = PROJECT_ROOT / "docs" / "feature_dictionary.md"

# History tables, exposed to the SQL as views named raw_<lower-case name>.
HISTORY_TABLES = [
    "bureau",
    "bureau_balance",
    "previous_application",
    "installments_payments",
    "POS_CASH_balance",
    "credit_card_balance",
]

# SQL files in the order they must run; each creates a table named <file>_features.
FEATURE_SQL_FILES = [
    "application",
    "bureau",
    "bureau_balance",
    "previous_application",
    "installments_payments",
    "pos_cash_balance",
    "credit_card_balance",
]


def connect(application_csv="application_train.csv", raw_dir=RAW_DIR):
    """Open an in-memory DuckDB connection with views over the raw CSVs.

    The SQL files only refer to these views, so they hold no file paths and the
    same SQL can later be pointed at application_test.csv, or at small test
    files in another folder (raw_dir).
    """
    con = duckdb.connect()
    sources = {"application": application_csv}
    sources.update({table: f"{table}.csv" for table in HISTORY_TABLES})
    for view_name, file_name in sources.items():
        path = (Path(raw_dir) / file_name).as_posix()
        con.sql(f"CREATE VIEW raw_{view_name.lower()} AS SELECT * FROM read_csv('{path}')")
    return con


def run_sql_file(con, name):
    """Run sql/<name>.sql against the open connection."""
    query = (SQL_DIR / f"{name}.sql").read_text(encoding="utf-8")
    con.sql(query)


def count_rows(con, table):
    """Return (total rows, distinct SK_ID_CURR) for a table."""
    return con.sql(f"SELECT COUNT(*), COUNT(DISTINCT SK_ID_CURR) FROM {table}").fetchall()[0]


def check_one_row_per_applicant(con, table, expected_rows=None):
    """Fail loudly if a table has duplicate applicants or the wrong row count."""
    rows, distinct_ids = count_rows(con, table)
    if rows != distinct_ids:
        raise ValueError(f"{table}: {rows} rows but {distinct_ids} distinct SK_ID_CURR")
    if expected_rows is not None and rows != expected_rows:
        raise ValueError(f"{table}: {rows} rows, expected {expected_rows}")
    return rows


def default_rate(con, table):
    return con.sql(f"SELECT AVG(TARGET) FROM {table}").fetchall()[0][0]


def check_left_join_keeps_rows(con, table, expected_rows):
    """A left join onto the application table must not add or drop applicants."""
    rows = con.sql(
        f"SELECT COUNT(*) FROM application_features LEFT JOIN {table} USING (SK_ID_CURR)"
    ).fetchall()[0][0]
    if rows != expected_rows:
        raise ValueError(f"joining {table}: {rows} rows, expected {expected_rows}")


def build_features(application_csv="application_train.csv", has_label=True, raw_dir=RAW_DIR):
    """Run every SQL file and the final join, checking each step. Returns the connection.

    The same SQL builds the unlabelled application_test table (has_label=False),
    which only skips the default-rate check: there is no TARGET to compare.
    """
    con = connect(application_csv, raw_dir)
    for name in FEATURE_SQL_FILES:
        run_sql_file(con, name)
        table = f"{name}_features"
        rows = check_one_row_per_applicant(con, table)
        print(f"{table}: {rows:,} rows, one per applicant")

    application_rows = count_rows(con, "raw_application")[0]
    # Check each history table on its own first, so a fan-out points at the table that caused it.
    for name in FEATURE_SQL_FILES[1:]:
        check_left_join_keeps_rows(con, f"{name}_features", application_rows)

    run_sql_file(con, "final_join")
    rows = check_one_row_per_applicant(con, "features", expected_rows=application_rows)
    print(f"features: {rows:,} rows, one per applicant, same as the application table")
    if not has_label:
        return con

    raw_rate, final_rate = default_rate(con, "raw_application"), default_rate(con, "features")
    if raw_rate != final_rate:
        raise ValueError(f"default rate changed: {raw_rate} -> {final_rate}")
    print(f"default rate unchanged: {final_rate:.4f}")
    return con


def save_features(con, path=FEATURES_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    con.sql(f"COPY features TO '{path.as_posix()}' (FORMAT parquet)")
    shown = path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path
    print(f"saved {shown}")


def check_test_matches_train(test_path=FEATURES_TEST_PATH, train_path=FEATURES_PATH):
    """The test table must have the training columns, minus TARGET, with the same types.

    Read from parquet metadata only, so no rows of either table are loaded.
    """
    train_schema = pq.read_schema(train_path)
    test_schema = pq.read_schema(test_path)
    expected = [(f.name, f.type) for f in train_schema if f.name != "TARGET"]
    actual = [(f.name, f.type) for f in test_schema]
    if actual != expected:
        differences = set(actual) ^ set(expected)
        raise ValueError(f"test features differ from training features: {sorted(map(str, differences))[:10]}")
    print(f"test columns match training columns minus TARGET ({len(actual)} columns, same types)")


def build_test_features(path=FEATURES_TEST_PATH):
    """The application_test feature table, for the population shift check only.

    Built with exactly the same SQL as the training table. It has no label and
    is never used to fit or choose anything.
    """
    con = build_features("application_test.csv", has_label=False)
    save_features(con, path)
    check_test_matches_train(path)


# ---------------------------------------------------------------------------
# Feature dictionary
# ---------------------------------------------------------------------------

# Raw application columns that need more than the Kaggle description.
RAW_COLUMN_NOTES = {
    "SK_ID_CURR": "**Key, not a feature.** ",
    "TARGET": "**Label, not a feature.** ",
    "CODE_GENDER": "**Not a model input; kept for the fairness check only.** XNA means unknown. ",
    "DAYS_EMPLOYED": "365243 placeholder replaced by NULL (see days_employed_anomaly_flag). ",
}

APPLICANT_LEVEL = "applicant"
NO_HISTORY_NULL = "NULL when the applicant has no rows in the source table"
NO_HISTORY_ZERO = "0 when the applicant has no rows in the source table"

# (feature, source table, aggregation level, definition, missing policy)
ENGINEERED_FEATURES = [
    ("days_employed_anomaly_flag", "application_train", APPLICANT_LEVEL,
     "1 if DAYS_EMPLOYED was the 365243 placeholder, else 0", "Never missing"),
    ("credit_to_income", "application_train", APPLICANT_LEVEL,
     "AMT_CREDIT / AMT_INCOME_TOTAL", "NULL if either input is missing or the denominator is 0"),
    ("annuity_to_income", "application_train", APPLICANT_LEVEL,
     "AMT_ANNUITY / AMT_INCOME_TOTAL", "NULL if either input is missing or the denominator is 0"),
    ("credit_to_goods_price", "application_train", APPLICANT_LEVEL,
     "AMT_CREDIT / AMT_GOODS_PRICE", "NULL if either input is missing or the denominator is 0"),
    ("annuity_to_credit", "application_train", APPLICANT_LEVEL,
     "AMT_ANNUITY / AMT_CREDIT", "NULL if either input is missing or the denominator is 0"),
    ("age_years", "application_train", APPLICANT_LEVEL,
     "-DAYS_BIRTH / 365.25", "Never missing"),
    ("years_employed", "application_train", APPLICANT_LEVEL,
     "-DAYS_EMPLOYED / 365.25", "NULL when DAYS_EMPLOYED was the 365243 placeholder"),
    ("ext_source_mean", "application_train", APPLICANT_LEVEL,
     "Mean of the available EXT_SOURCE_1..3", "NULL only if all three sources are missing"),
    ("ext_source_min", "application_train", APPLICANT_LEVEL,
     "Minimum of the available EXT_SOURCE_1..3", "NULL only if all three sources are missing"),
    ("ext_source_product", "application_train", APPLICANT_LEVEL,
     "EXT_SOURCE_1 * EXT_SOURCE_2 * EXT_SOURCE_3", "NULL if any source is missing"),
    ("document_count", "application_train", APPLICANT_LEVEL,
     "Number of FLAG_DOCUMENT_2..21 set to 1", "Never missing"),
    ("contact_count", "application_train", APPLICANT_LEVEL,
     "Sum of FLAG_MOBIL, FLAG_EMP_PHONE, FLAG_WORK_PHONE, FLAG_CONT_MOBILE, FLAG_PHONE, FLAG_EMAIL",
     "Never missing"),

    ("bur_loan_count", "bureau", "bureau loan -> applicant",
     "Number of loans reported by the credit bureau", NO_HISTORY_ZERO),
    ("bur_active_count", "bureau", "bureau loan -> applicant",
     "Number of bureau loans with CREDIT_ACTIVE = 'Active'", NO_HISTORY_ZERO),
    ("bur_max_days_overdue", "bureau", "bureau loan -> applicant",
     "Maximum CREDIT_DAY_OVERDUE across bureau loans", NO_HISTORY_NULL),
    ("bur_total_debt", "bureau", "bureau loan -> applicant",
     "Sum of AMT_CREDIT_SUM_DEBT across bureau loans",
     NO_HISTORY_NULL + "; also NULL if debt is missing on every loan"),
    ("bur_active_utilization", "bureau", "bureau loan -> applicant",
     "Sum of AMT_CREDIT_SUM_DEBT / sum of AMT_CREDIT_SUM, active loans only",
     NO_HISTORY_NULL + "; also NULL with no active loan or a zero credit sum"),
    ("bur_total_overdue", "bureau", "bureau loan -> applicant",
     "Sum of AMT_CREDIT_SUM_OVERDUE across bureau loans", NO_HISTORY_NULL),
    ("bur_loans_last_12m", "bureau", "bureau loan -> applicant",
     "Number of bureau loans opened in the 365 days before the application (DAYS_CREDIT >= -365)",
     NO_HISTORY_ZERO),
    ("bur_closed_share", "bureau", "bureau loan -> applicant",
     "Share of bureau loans with CREDIT_ACTIVE = 'Closed'", NO_HISTORY_NULL),

    ("bb_late_month_share", "bureau_balance", "month -> bureau loan -> applicant",
     "Months with STATUS 1 to 5 / months with a known status (0, 1 to 5, C), pooled over all bureau loans",
     NO_HISTORY_NULL + "; also NULL if every month has STATUS X"),
    ("bb_worst_status", "bureau_balance", "month -> bureau loan -> applicant",
     "Highest monthly lateness level (0 = on time or closed, 1 = 1-30 days late, ..., 5 = 120+ days or written off)",
     NO_HISTORY_NULL + "; also NULL if every month has STATUS X"),
    ("bb_months_history", "bureau_balance", "month -> bureau loan -> applicant",
     "Longest monthly history of a single bureau loan, in months", NO_HISTORY_ZERO),

    ("prev_count", "previous_application", "previous application -> applicant",
     "Number of previous Home Credit applications", NO_HISTORY_ZERO),
    ("prev_approval_rate", "previous_application", "previous application -> applicant",
     "Share of previous applications with NAME_CONTRACT_STATUS = 'Approved'", NO_HISTORY_NULL),
    ("prev_refusal_rate", "previous_application", "previous application -> applicant",
     "Share of previous applications with NAME_CONTRACT_STATUS = 'Refused'", NO_HISTORY_NULL),
    ("prev_mean_amount_requested", "previous_application", "previous application -> applicant",
     "Mean AMT_APPLICATION over previous applications", NO_HISTORY_NULL),
    ("prev_mean_amount_granted", "previous_application", "previous application -> applicant",
     "Mean AMT_CREDIT over approved previous applications",
     NO_HISTORY_NULL + "; also NULL if none was approved"),
    ("prev_days_since_last", "previous_application", "previous application -> applicant",
     "Days between the most recent previous decision and this application (-max DAYS_DECISION)",
     NO_HISTORY_NULL),
    ("prev_last_decision", "previous_application", "previous application -> applicant",
     "NAME_CONTRACT_STATUS of the most recent previous application (ties broken by SK_ID_PREV); categorical",
     NO_HISTORY_NULL),

    ("inst_late_share", "installments_payments", "payment -> installment -> applicant",
     "Share of installments whose last payment came after the due date",
     NO_HISTORY_NULL + "; unpaid installments (no payment date) are left out"),
    ("inst_max_days_late", "installments_payments", "payment -> installment -> applicant",
     "Maximum days between due date and last payment, early payments counted as 0",
     NO_HISTORY_NULL + "; unpaid installments are left out"),
    ("inst_paid_to_due_ratio", "installments_payments", "payment -> installment -> applicant",
     "Total amount paid / total amount due", NO_HISTORY_NULL + "; unpaid installments count as paid 0"),
    ("inst_late_share_12m", "installments_payments", "payment -> installment -> applicant",
     "inst_late_share for installments due in the last 365 days (DAYS_INSTALMENT >= -365)",
     NO_HISTORY_NULL + " or nothing was due in the window"),
    ("inst_max_days_late_12m", "installments_payments", "payment -> installment -> applicant",
     "inst_max_days_late for installments due in the last 365 days",
     NO_HISTORY_NULL + " or nothing was due in the window"),
    ("inst_paid_to_due_ratio_12m", "installments_payments", "payment -> installment -> applicant",
     "inst_paid_to_due_ratio for installments due in the last 365 days",
     NO_HISTORY_NULL + " or nothing was due in the window"),
    ("inst_late_share_6m", "installments_payments", "payment -> installment -> applicant",
     "inst_late_share for installments due in the last 180 days (DAYS_INSTALMENT >= -180)",
     NO_HISTORY_NULL + " or nothing was due in the window"),
    ("inst_max_days_late_6m", "installments_payments", "payment -> installment -> applicant",
     "inst_max_days_late for installments due in the last 180 days",
     NO_HISTORY_NULL + " or nothing was due in the window"),
    ("inst_paid_to_due_ratio_6m", "installments_payments", "payment -> installment -> applicant",
     "inst_paid_to_due_ratio for installments due in the last 180 days",
     NO_HISTORY_NULL + " or nothing was due in the window"),

    ("pos_mean_dpd", "POS_CASH_balance", "loan-month -> applicant",
     "Mean SK_DPD (days past due) over all loan-months", NO_HISTORY_NULL),
    ("pos_max_dpd", "POS_CASH_balance", "loan-month -> applicant",
     "Maximum SK_DPD over all loan-months", NO_HISTORY_NULL),
    ("pos_past_due_month_share", "POS_CASH_balance", "loan-month -> applicant",
     "Share of loan-months with SK_DPD > 0", NO_HISTORY_NULL),
    ("pos_months_history", "POS_CASH_balance", "loan-month -> applicant",
     "Number of distinct months with POS or cash loan records", NO_HISTORY_ZERO),

    ("cc_mean_utilization", "credit_card_balance", "card-month -> applicant",
     "Mean of AMT_BALANCE / AMT_CREDIT_LIMIT_ACTUAL over card-months",
     NO_HISTORY_NULL + "; months with a zero limit are left out"),
    ("cc_min_payment_miss_share", "credit_card_balance", "card-month -> applicant",
     "Share of card-months with a minimum due where AMT_PAYMENT_CURRENT < AMT_INST_MIN_REGULARITY "
     "(no payment counts as 0)",
     NO_HISTORY_NULL + "; also NULL if no minimum was ever due"),
    ("cc_drawings_per_month", "credit_card_balance", "card-month -> applicant",
     "Mean CNT_DRAWINGS_CURRENT per card-month", NO_HISTORY_NULL),
]


def markdown_cell(text):
    """Make text safe for a markdown table cell."""
    return str(text).replace("|", "/").replace("\u2026", "...").strip()


def raw_column_rows(columns, null_share):
    """Dictionary rows for raw application columns, using the Kaggle descriptions."""
    descriptions = pd.read_csv(COLUMN_DESCRIPTIONS_PATH, encoding="windows-1252")
    descriptions = descriptions[descriptions["Table"].str.startswith("application")]
    description_of = dict(zip(descriptions["Row"], descriptions["Description"]))
    # Raw columns are not imputed here: anything learned from data is fit inside CV folds later.
    return [
        (column, "application_train", APPLICANT_LEVEL,
         RAW_COLUMN_NOTES.get(column, "") + markdown_cell(description_of[column]),
         "Kept as NULL" if null_share[column] > 0 else "Never missing")
        for column in columns
    ]


def development_null_share():
    """Percent of NULLs per column, measured on the development set only.

    Only the development set is described, so the holdout stays unexamined.
    """
    dev = load_development_set().drop(columns="fold")
    return dev.isna().mean() * 100


def write_feature_dictionary(path=DICTIONARY_PATH):
    """Write the dictionary for every column of the features table and fail on any gap."""
    null_share = development_null_share()
    table_columns = list(null_share.index)
    engineered = {row[0]: row for row in ENGINEERED_FEATURES}

    undocumented_raw = [c for c in table_columns if c not in engineered]
    rows = raw_column_rows(undocumented_raw, null_share) + list(ENGINEERED_FEATURES)
    documented = {row[0] for row in rows}
    if documented != set(table_columns):
        raise ValueError(f"dictionary and table differ: {documented ^ set(table_columns)}")

    lines = [
        "# Feature dictionary",
        "",
        "One row per column of data/processed/features.parquet (one row per applicant in application_train).",
        "This file is rewritten by `python -m src.features`, so it always matches the table.",
        "",
        "- Raw application columns keep their original upper-case names and the Kaggle description.",
        "- Engineered features are lower case. The prefix names the source: `bur_` bureau, `bb_` bureau_balance,",
        "  `prev_` previous_application, `inst_` installments_payments, `pos_` POS_CASH_balance, `cc_` credit_card_balance.",
        "- All DAYS_* inputs are negative days before the application date.",
        "- No feature is derived from TARGET. SK_ID_CURR is the key and is never used as a predictor.",
        "- \"Missing in dev\" is the share of NULL values in the development set (the 80% of application_train",
        "  outside the holdout). The holdout is not examined until the final evaluation.",
        "",
        "| Feature | Source table | Aggregation level | Definition | Missing policy | Missing in dev |",
        "|---|---|---|---|---|---|",
    ]
    for name, source, level, definition, missing_policy in rows:
        lines.append(
            f"| {name} | {source} | {level} | {markdown_cell(definition)} "
            f"| {missing_policy} | {null_share[name]:.2f}% |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(PROJECT_ROOT)} ({len(rows)} columns)")


if __name__ == "__main__":
    if "--test" in sys.argv:
        build_test_features()
        sys.exit()
    connection = build_features()
    save_features(connection)
    # The dictionary reports missing shares on the development set, so the split must exist first.
    ensure_split()
    write_feature_dictionary()
