-- Daily BTC spent from old coins, by script type and coin age, between @start_ts and @end_ts.
-- This is the time series the canary watches (qcanary.canary.FLOW_COLUMNS).
WITH ins AS (
  SELECT
    DATE(i.block_timestamp) AS day,
    i.type AS script_type,
    CAST(i.value AS FLOAT64) / 1e8 AS btc,
    i.spent_transaction_hash,
    i.block_timestamp
  FROM `bigquery-public-data.crypto_bitcoin.inputs` AS i
  WHERE i.block_timestamp >= @start_ts AND i.block_timestamp < @end_ts
),
born AS (
  SELECT `hash` AS spent_transaction_hash, block_timestamp AS created_ts
  FROM `bigquery-public-data.crypto_bitcoin.transactions`
  WHERE block_timestamp < @end_ts
)
SELECT
  ins.day,
  ins.script_type,
  CASE
    WHEN TIMESTAMP_DIFF(ins.block_timestamp, b.created_ts, DAY) < 365 THEN '<1y'
    WHEN TIMESTAMP_DIFF(ins.block_timestamp, b.created_ts, DAY) < 5 * 365 THEN '1-5y'
    WHEN TIMESTAMP_DIFF(ins.block_timestamp, b.created_ts, DAY) < 10 * 365 THEN '5-10y'
    ELSE '>=10y'
  END AS age_bucket,
  COUNT(*) AS n_inputs,
  SUM(ins.btc) AS btc
FROM ins
JOIN born AS b USING (spent_transaction_hash)
WHERE TIMESTAMP_DIFF(ins.block_timestamp, b.created_ts, DAY) >= 365
GROUP BY 1, 2, 3
ORDER BY 1;
