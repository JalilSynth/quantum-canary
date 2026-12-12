"""Run the SQL in ``qcanary/sql`` on BigQuery's free public Bitcoin dataset, within budget.

The BigQuery sandbox (no credit card) gives 1 TB of query scanning a month; a Kaggle notebook
with the BigQuery integration works too. Every query is dry-run first and refused when it would
scan more than ``max_gb`` (default 400 GB), so a mistake can never burn the month's quota.

Requires the optional extra ``pip install quantum-canary[bigquery]`` and Google credentials
(``gcloud auth application-default login`` or the Kaggle integration).
"""

from __future__ import annotations

from datetime import datetime
from importlib import resources
from pathlib import Path

import pandas as pd


def load_sql(name: str) -> str:
    return resources.files("qcanary.sql").joinpath(f"{name}.sql").read_text()


def _client(project: str | None):
    try:
        from google.cloud import bigquery
    except ImportError as e:  # pragma: no cover - optional dependency
        raise SystemExit("pip install 'quantum-canary[bigquery]' to query BigQuery") from e
    return bigquery, bigquery.Client(project=project)


def _params(bigquery, params: dict[str, datetime]):
    return [bigquery.ScalarQueryParameter(k, "TIMESTAMP", v) for k, v in params.items()]


def estimate_gb(name: str, params: dict[str, datetime], project: str | None = None) -> float:
    bigquery, client = _client(project)
    cfg = bigquery.QueryJobConfig(
        dry_run=True, use_query_cache=False, query_parameters=_params(bigquery, params)
    )
    job = client.query(load_sql(name), job_config=cfg)
    return job.total_bytes_processed / 1e9


def run(
    name: str,
    params: dict[str, datetime],
    out: Path,
    project: str | None = None,
    max_gb: float = 400.0,
) -> pd.DataFrame:
    gb = estimate_gb(name, params, project)
    if gb > max_gb:
        raise SystemExit(f"{name}: dry run says {gb:,.0f} GB > budget {max_gb:,.0f} GB; refusing")
    bigquery, client = _client(project)
    cfg = bigquery.QueryJobConfig(query_parameters=_params(bigquery, params))
    df = client.query(load_sql(name), job_config=cfg).to_dataframe()
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return df
