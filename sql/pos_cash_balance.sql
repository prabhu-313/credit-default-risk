-- POS and cash loan features: monthly snapshots of previous Home Credit loans.
-- Each row is one loan in one month; SK_DPD is days past due in that month.

CREATE OR REPLACE TABLE pos_cash_balance_features AS
SELECT
    SK_ID_CURR,
    AVG(SK_DPD) AS pos_mean_dpd,
    MAX(SK_DPD) AS pos_max_dpd,
    AVG(CASE WHEN SK_DPD > 0 THEN 1.0 ELSE 0.0 END) AS pos_past_due_month_share,
    -- Distinct calendar months, so overlapping loans do not inflate the history length.
    COUNT(DISTINCT MONTHS_BALANCE) AS pos_months_history
FROM raw_pos_cash_balance
GROUP BY SK_ID_CURR;
