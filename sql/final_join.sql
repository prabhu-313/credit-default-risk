-- Final feature table: every history aggregate left-joined onto the application table.
-- Left joins keep every applicant; one row per SK_ID_CURR on both sides keeps the row count fixed.
--
-- Missing policy: counts become 0 when an applicant has no history in a table
-- (no bureau loans means zero bureau loans). Rates, ratios and amounts stay NULL,
-- so "no history" remains visible to the models.

CREATE OR REPLACE TABLE features AS
SELECT
    a.*,
    bur.* EXCLUDE (SK_ID_CURR) REPLACE (
        COALESCE(bur_loan_count, 0) AS bur_loan_count,
        COALESCE(bur_active_count, 0) AS bur_active_count,
        COALESCE(bur_loans_last_12m, 0) AS bur_loans_last_12m
    ),
    bb.* EXCLUDE (SK_ID_CURR) REPLACE (
        COALESCE(bb_months_history, 0) AS bb_months_history
    ),
    prev.* EXCLUDE (SK_ID_CURR) REPLACE (
        COALESCE(prev_count, 0) AS prev_count
    ),
    inst.* EXCLUDE (SK_ID_CURR),
    pos.* EXCLUDE (SK_ID_CURR) REPLACE (
        COALESCE(pos_months_history, 0) AS pos_months_history
    ),
    cc.* EXCLUDE (SK_ID_CURR)
FROM application_features AS a
LEFT JOIN bureau_features AS bur ON bur.SK_ID_CURR = a.SK_ID_CURR
LEFT JOIN bureau_balance_features AS bb ON bb.SK_ID_CURR = a.SK_ID_CURR
LEFT JOIN previous_application_features AS prev ON prev.SK_ID_CURR = a.SK_ID_CURR
LEFT JOIN installments_payments_features AS inst ON inst.SK_ID_CURR = a.SK_ID_CURR
LEFT JOIN pos_cash_balance_features AS pos ON pos.SK_ID_CURR = a.SK_ID_CURR
LEFT JOIN credit_card_balance_features AS cc ON cc.SK_ID_CURR = a.SK_ID_CURR
ORDER BY a.SK_ID_CURR;
