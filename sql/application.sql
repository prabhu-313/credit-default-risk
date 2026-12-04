-- Application features: one row per applicant from application_train.
-- All raw columns are kept; DAYS_EMPLOYED is cleaned in place and new ratios are added.

CREATE OR REPLACE TABLE application_features AS
SELECT
    -- 365243 is a placeholder (mostly pensioners), not a real employment length.
    * REPLACE (CASE WHEN DAYS_EMPLOYED = 365243 THEN NULL ELSE DAYS_EMPLOYED END AS DAYS_EMPLOYED),
    CASE WHEN DAYS_EMPLOYED = 365243 THEN 1 ELSE 0 END AS days_employed_anomaly_flag,

    -- Affordability ratios. NULLIF turns a zero denominator into NULL instead of an error or infinity.
    AMT_CREDIT / NULLIF(AMT_INCOME_TOTAL, 0) AS credit_to_income,
    AMT_ANNUITY / NULLIF(AMT_INCOME_TOTAL, 0) AS annuity_to_income,
    AMT_CREDIT / NULLIF(AMT_GOODS_PRICE, 0) AS credit_to_goods_price,
    AMT_ANNUITY / NULLIF(AMT_CREDIT, 0) AS annuity_to_credit,

    -- DAYS_* count backwards from the application date, so flip the sign.
    -DAYS_BIRTH / 365.25 AS age_years,
    CASE WHEN DAYS_EMPLOYED = 365243 THEN NULL ELSE -DAYS_EMPLOYED / 365.25 END AS years_employed,

    -- External scores: mean and min use whatever sources are present;
    -- the product is only defined when all three are present.
    list_avg([EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3]) AS ext_source_mean,
    list_min([EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3]) AS ext_source_min,
    EXT_SOURCE_1 * EXT_SOURCE_2 * EXT_SOURCE_3 AS ext_source_product,

    FLAG_DOCUMENT_2 + FLAG_DOCUMENT_3 + FLAG_DOCUMENT_4 + FLAG_DOCUMENT_5 + FLAG_DOCUMENT_6
        + FLAG_DOCUMENT_7 + FLAG_DOCUMENT_8 + FLAG_DOCUMENT_9 + FLAG_DOCUMENT_10 + FLAG_DOCUMENT_11
        + FLAG_DOCUMENT_12 + FLAG_DOCUMENT_13 + FLAG_DOCUMENT_14 + FLAG_DOCUMENT_15 + FLAG_DOCUMENT_16
        + FLAG_DOCUMENT_17 + FLAG_DOCUMENT_18 + FLAG_DOCUMENT_19 + FLAG_DOCUMENT_20 + FLAG_DOCUMENT_21
        AS document_count,
    FLAG_MOBIL + FLAG_EMP_PHONE + FLAG_WORK_PHONE + FLAG_CONT_MOBILE + FLAG_PHONE + FLAG_EMAIL
        AS contact_count
FROM raw_application;
