-- Step 0: is the public dataset up to date? Scans ~1 MB thanks to the partition filter.
SELECT MAX(block_timestamp) AS last_block_ts, MAX(number) AS last_block
FROM `bigquery-public-data.crypto_bitcoin.blocks`
WHERE timestamp_month >= DATE_SUB(CURRENT_DATE(), INTERVAL 2 MONTH);
