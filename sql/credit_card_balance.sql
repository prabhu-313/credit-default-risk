-- Credit card features: monthly snapshots of previous Home Credit credit cards.
-- Each row is one card in one month.

CREATE OR REPLACE TABLE credit_card_balance_features AS
SELECT
    SK_ID_CURR,
    -- Months with a zero limit have no meaningful utilization and drop out via NULLIF.
    AVG(AMT_BALANCE / NULLIF(AMT_CREDIT_LIMIT_ACTUAL, 0)) AS cc_mean_utilization,
    -- A miss: paid less than the minimum instalment in a month where one was due.
    -- No recorded payment in such a month counts as paying zero.
    AVG(CASE WHEN COALESCE(AMT_PAYMENT_CURRENT, 0) < AMT_INST_MIN_REGULARITY THEN 1.0 ELSE 0.0 END)
        FILTER (WHERE AMT_INST_MIN_REGULARITY > 0) AS cc_min_payment_miss_share,
    AVG(CNT_DRAWINGS_CURRENT) AS cc_drawings_per_month
FROM raw_credit_card_balance
GROUP BY SK_ID_CURR;
