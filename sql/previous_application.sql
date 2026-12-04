-- Previous application features: the applicant's earlier applications at Home Credit.

CREATE OR REPLACE TABLE previous_application_features AS
WITH ranked AS (
    SELECT
        *,
        -- Most recent first; SK_ID_PREV breaks ties so the result is deterministic.
        ROW_NUMBER() OVER (
            PARTITION BY SK_ID_CURR ORDER BY DAYS_DECISION DESC, SK_ID_PREV DESC
        ) AS recency_rank
    FROM raw_previous_application
)

SELECT
    SK_ID_CURR,
    COUNT(*) AS prev_count,
    AVG(CASE WHEN NAME_CONTRACT_STATUS = 'Approved' THEN 1.0 ELSE 0.0 END) AS prev_approval_rate,
    AVG(CASE WHEN NAME_CONTRACT_STATUS = 'Refused' THEN 1.0 ELSE 0.0 END) AS prev_refusal_rate,
    AVG(AMT_APPLICATION) AS prev_mean_amount_requested,
    -- Only approved applications were actually granted credit.
    AVG(AMT_CREDIT) FILTER (WHERE NAME_CONTRACT_STATUS = 'Approved') AS prev_mean_amount_granted,
    -- DAYS_DECISION is negative days before the current application.
    -MAX(DAYS_DECISION) AS prev_days_since_last,
    MAX(NAME_CONTRACT_STATUS) FILTER (WHERE recency_rank = 1) AS prev_last_decision
FROM ranked
GROUP BY SK_ID_CURR;
