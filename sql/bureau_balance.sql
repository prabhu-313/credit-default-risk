-- Bureau balance features: monthly status of bureau loans, rolled up in two stages.
-- STATUS: 0 = on time, 1..5 = increasingly late (1 = 1-30 days, ..., 5 = 120+ days or written off),
-- C = closed (treated as a known, on-time month), X = unknown (excluded from rates).

CREATE OR REPLACE TABLE bureau_balance_features AS
WITH monthly AS (
    SELECT
        SK_ID_BUREAU,
        CASE
            WHEN STATUS IN ('1', '2', '3', '4', '5') THEN CAST(STATUS AS INTEGER)
            WHEN STATUS IN ('0', 'C') THEN 0
        END AS months_late_level  -- NULL for X
    FROM raw_bureau_balance
),

-- Stage 1: one row per bureau loan.
per_loan AS (
    SELECT
        SK_ID_BUREAU,
        COUNT(*) AS months_reported,
        COUNT(months_late_level) AS months_known,
        COUNT(*) FILTER (WHERE months_late_level > 0) AS months_late,
        MAX(months_late_level) AS worst_status
    FROM monthly
    GROUP BY SK_ID_BUREAU
)

-- Stage 2: one row per applicant, through the bureau table.
SELECT
    b.SK_ID_CURR,
    -- Pool months across loans so a long clean loan outweighs a short late one.
    SUM(p.months_late) / NULLIF(SUM(p.months_known), 0) AS bb_late_month_share,
    MAX(p.worst_status) AS bb_worst_status,
    MAX(p.months_reported) AS bb_months_history
FROM per_loan AS p
INNER JOIN raw_bureau AS b ON b.SK_ID_BUREAU = p.SK_ID_BUREAU
GROUP BY b.SK_ID_CURR;
