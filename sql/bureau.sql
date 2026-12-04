-- Bureau features: loans reported by other lenders, one row per applicant.

CREATE OR REPLACE TABLE bureau_features AS
SELECT
    SK_ID_CURR,
    COUNT(*) AS bur_loan_count,
    COUNT(*) FILTER (WHERE CREDIT_ACTIVE = 'Active') AS bur_active_count,
    MAX(CREDIT_DAY_OVERDUE) AS bur_max_days_overdue,
    SUM(AMT_CREDIT_SUM_DEBT) AS bur_total_debt,
    -- Utilization only makes sense for loans still running: closed loans have no debt left.
    SUM(AMT_CREDIT_SUM_DEBT) FILTER (WHERE CREDIT_ACTIVE = 'Active')
        / NULLIF(SUM(AMT_CREDIT_SUM) FILTER (WHERE CREDIT_ACTIVE = 'Active'), 0)
        AS bur_active_utilization,
    SUM(AMT_CREDIT_SUM_OVERDUE) AS bur_total_overdue,
    -- DAYS_CREDIT is negative days before the current application.
    COUNT(*) FILTER (WHERE DAYS_CREDIT >= -365) AS bur_loans_last_12m,
    AVG(CASE WHEN CREDIT_ACTIVE = 'Closed' THEN 1.0 ELSE 0.0 END) AS bur_closed_share
FROM raw_bureau
GROUP BY SK_ID_CURR;
