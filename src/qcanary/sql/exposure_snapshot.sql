-- Quantum exposure of the Bitcoin UTXO set at @snapshot_ts, grouped into cohorts.
-- Output columns match qcanary.exposure.COHORT_COLUMNS (a few thousand rows).
-- Run `qcanary bq --dry-run` first: the cost guard refuses scans above the free tier budget.
WITH spent AS (
  SELECT spent_transaction_hash AS h, spent_output_index AS i
  FROM `bigquery-public-data.crypto_bitcoin.inputs`
  WHERE block_timestamp < @snapshot_ts
),
utxo AS (
  SELECT
    o.type AS script_type,
    o.addresses[SAFE_OFFSET(0)] AS address,
    CAST(o.value AS FLOAT64) / 1e8 AS value_btc,
    o.block_timestamp AS created_ts
  FROM `bigquery-public-data.crypto_bitcoin.outputs` AS o
  LEFT JOIN spent AS s
    ON s.h = o.transaction_hash AND s.i = o.index
  WHERE o.block_timestamp < @snapshot_ts
    AND s.h IS NULL
    AND o.value > 0
    AND o.type != 'nulldata'
),
-- An address that spent at least once has published its public key (or redeem script).
addr_spends AS (
  SELECT a AS address, MAX(block_timestamp) AS last_spend_ts
  FROM `bigquery-public-data.crypto_bitcoin.inputs`, UNNEST(addresses) AS a
  WHERE block_timestamp < @snapshot_ts
  GROUP BY a
),
classified AS (
  SELECT
    u.script_type,
    CASE
      WHEN u.script_type IN ('pubkey', 'multisig', 'witness_v1_taproot') THEN 'always'
      WHEN u.script_type IN ('pubkeyhash', 'witness_v0_keyhash', 'scripthash',
                             'witness_v0_scripthash')
        THEN IF(a.address IS NOT NULL, 'reused', 'hidden')
      ELSE 'none'
    END AS exposure,
    EXTRACT(YEAR FROM u.created_ts) AS created_year,
    u.value_btc,
    TIMESTAMP_DIFF(@snapshot_ts, GREATEST(u.created_ts, IFNULL(a.last_spend_ts, u.created_ts)),
                   DAY) / 365.25 AS dormant_years
  FROM utxo AS u
  LEFT JOIN addr_spends AS a USING (address)
)
SELECT
  script_type,
  exposure,
  created_year,
  CASE
    WHEN value_btc < 0.01 THEN '<0.01'
    WHEN value_btc < 0.1 THEN '0.01-0.1'
    WHEN value_btc < 1 THEN '0.1-1'
    WHEN value_btc < 10 THEN '1-10'
    WHEN value_btc < 100 THEN '10-100'
    WHEN value_btc < 1000 THEN '100-1k'
    WHEN value_btc < 10000 THEN '1k-10k'
    ELSE '>=10k'
  END AS value_bucket,
  CASE
    WHEN dormant_years < 1 THEN '<1y'
    WHEN dormant_years < 3 THEN '1-3y'
    WHEN dormant_years < 5 THEN '3-5y'
    WHEN dormant_years < 10 THEN '5-10y'
    ELSE '>=10y'
  END AS dormancy_bucket,
  COUNT(*) AS n_utxo,
  SUM(value_btc) AS btc
FROM classified
GROUP BY 1, 2, 3, 4, 5
ORDER BY btc DESC;
