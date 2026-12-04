"""Build the applicant feature table from the raw Kaggle CSVs with DuckDB.

Each file in sql/ aggregates one source table to one row per SK_ID_CURR.
The final join puts them onto the application table and the result is saved
as data/processed/features.parquet.

Run from the project root:  python -m src.features
"""

from pathlib import Path

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
SQL_DIR = PROJECT_ROOT / "sql"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FEATURES_PATH = PROCESSED_DIR / "features.parquet"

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


def connect(application_csv="application_train.csv"):
    """Open an in-memory DuckDB connection with views over the raw CSVs.

    The SQL files only refer to these views, so they hold no file paths and the
    same SQL can later be pointed at application_test.csv.
    """
    con = duckdb.connect()
    sources = {"application": application_csv}
    sources.update({table: f"{table}.csv" for table in HISTORY_TABLES})
    for view_name, file_name in sources.items():
        path = (RAW_DIR / file_name).as_posix()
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


def summarize(con, table):
    """Min, max, mean and null share per column, to spot implausible values."""
    return con.sql(
        f"SELECT column_name, min, max, avg, null_percentage FROM (SUMMARIZE {table})"
    ).df()


def default_rate(con, table):
    return con.sql(f"SELECT AVG(TARGET) FROM {table}").fetchall()[0][0]


def check_left_join_keeps_rows(con, table, expected_rows):
    """A left join onto the application table must not add or drop applicants."""
    rows = con.sql(
        f"SELECT COUNT(*) FROM application_features LEFT JOIN {table} USING (SK_ID_CURR)"
    ).fetchall()[0][0]
    if rows != expected_rows:
        raise ValueError(f"joining {table}: {rows} rows, expected {expected_rows}")


def build_features():
    """Run every SQL file and the final join, checking each step. Returns the connection."""
    con = connect()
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

    raw_rate, final_rate = default_rate(con, "raw_application"), default_rate(con, "features")
    if raw_rate != final_rate:
        raise ValueError(f"default rate changed: {raw_rate} -> {final_rate}")
    print(f"default rate unchanged: {final_rate:.4f}")
    return con


def save_features(con, path=FEATURES_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    con.sql(f"COPY features TO '{path.as_posix()}' (FORMAT parquet)")
    print(f"saved {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    connection = build_features()
    save_features(connection)
