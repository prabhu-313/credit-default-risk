-- Installment payment features: how punctually and fully past installments were paid.
-- Overall, and for installments due in the last 6 and 12 months before the application.

CREATE OR REPLACE TABLE installments_payments_features AS
WITH per_installment AS (
    -- One installment can be paid in several parts, each part on its own row.
    -- Collapse to one row per installment: the amount due repeats on every part,
    -- the payments add up, and the installment counts as paid on its last part.
    SELECT
        SK_ID_CURR,
        MAX(DAYS_INSTALMENT) AS due_day,
        MAX(AMT_INSTALMENT) AS amount_due,
        COALESCE(SUM(AMT_PAYMENT), 0) AS amount_paid,
        -- NULL when no payment was ever recorded (2,905 raw rows): lateness unknown.
        MAX(DAYS_ENTRY_PAYMENT) - MAX(DAYS_INSTALMENT) AS days_late
    FROM raw_installments_payments
    GROUP BY SK_ID_CURR, SK_ID_PREV, NUM_INSTALMENT_VERSION, NUM_INSTALMENT_NUMBER
),

flagged AS (
    SELECT
        *,
        -- NULL days_late stays NULL here, so unpaid installments drop out of the late share.
        CASE WHEN days_late > 0 THEN 1.0 WHEN days_late <= 0 THEN 0.0 END AS is_late,
        -- Early payment is not "negative lateness": floor at zero. Written as CASE rather than
        -- GREATEST because DuckDB's GREATEST skips NULLs and would turn unpaid installments into 0.
        CASE WHEN days_late > 0 THEN days_late WHEN days_late <= 0 THEN 0 END AS days_late_floored
    FROM per_installment
)

SELECT
    SK_ID_CURR,
    AVG(is_late) AS inst_late_share,
    MAX(days_late_floored) AS inst_max_days_late,
    SUM(amount_paid) / NULLIF(SUM(amount_due), 0) AS inst_paid_to_due_ratio,

    -- due_day is negative days before the application, so >= -365 means the last 12 months.
    AVG(is_late) FILTER (WHERE due_day >= -365) AS inst_late_share_12m,
    MAX(days_late_floored) FILTER (WHERE due_day >= -365) AS inst_max_days_late_12m,
    SUM(amount_paid) FILTER (WHERE due_day >= -365)
        / NULLIF(SUM(amount_due) FILTER (WHERE due_day >= -365), 0) AS inst_paid_to_due_ratio_12m,

    AVG(is_late) FILTER (WHERE due_day >= -180) AS inst_late_share_6m,
    MAX(days_late_floored) FILTER (WHERE due_day >= -180) AS inst_max_days_late_6m,
    SUM(amount_paid) FILTER (WHERE due_day >= -180)
        / NULLIF(SUM(amount_due) FILTER (WHERE due_day >= -180), 0) AS inst_paid_to_due_ratio_6m
FROM flagged
GROUP BY SK_ID_CURR;
