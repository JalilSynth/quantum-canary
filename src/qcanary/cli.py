"""``qcanary`` command line."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import typer

app = typer.Typer(add_completion=False, help="Quantum Canary: Bitcoin's quantum exposure.")

COHORTS = typer.Option(None, help="Parquet from exposure_snapshot.sql (default: synthetic)")
FLOWS = typer.Option(None, help="Parquet from dormant_flows.sql (default: synthetic)")


def _obs(cohorts: Path | None, flows: Path | None):
    from qcanary.observatory import Observatory

    return Observatory.from_files(cohorts, flows) if cohorts else Observatory.synthetic()


def _print(d) -> None:
    typer.echo(json.dumps(d, indent=1, default=str))


@app.command()
def report(cohorts: Path | None = COHORTS, flows: Path | None = FLOWS) -> None:
    """Headline exposure, migration time, Q-day odds and canary status."""
    o = _obs(cohorts, flows)
    _print(
        {
            "exposure": o.exposure_headline(),
            "migration_25pct_blockspace": o.migration_estimate(),
            "qday": {k: v for k, v in o.qday_forecast().items() if k != "assumptions"},
            "value_at_risk": o.value_at_risk(),
            "canary": o.canary_status(),
        }
    )


@app.command()
def bench(
    trials: int = 20, flows: Path | None = FLOWS, out: Path = Path("reports/canarybench.csv")
) -> None:
    """CanaryBench: detection rate and delay for simulated quantum attacks."""
    import pandas as pd

    from qcanary.canary import IsolationForestDetector, RobustZDetector, benchmark
    from qcanary.observatory import flows_from_long
    from qcanary.synthetic import synthetic_flows

    f = flows_from_long(pd.read_parquet(flows)) if flows else synthetic_flows()
    res = benchmark(f, [RobustZDetector(), IsolationForestDetector()], trials=trials)
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)
    typer.echo(res.round(2).to_string(index=False))


@app.command()
def ask(
    question: str,
    llm: str | None = typer.Option(
        None,
        help="fake, ollama, groq, gemini, openrouter, a chain like groq,gemini, or replay:<file>",
    ),
    record: Path | None = typer.Option(None, help="Append real model answers to this JSONL"),
    attack: str | None = typer.Option(
        None, help="Inject a CanaryBench scenario into the last days first (demo)"
    ),
    cohorts: Path | None = COHORTS,
    flows: Path | None = FLOWS,
) -> None:
    """Ask the analyst agent a question (or have it triage an injected attack)."""
    from qcanary.agents.graph import ask as run
    from qcanary.agents.graph import render
    from qcanary.agents.llm import RecordingLLM, llm_from_env

    o = _obs(cohorts, flows)
    if attack:
        o, day = demo_attack(o, attack)
        question = f"{question} (alarm day {day})"
    model = llm_from_env(llm)
    if record:
        model = RecordingLLM(model, record)
    typer.echo(render(run(question, o, model)))


def demo_attack(o, scenario: str, days_running: int | None = None):
    """Start ``scenario`` so it has been running for a few days at the end of the data and
    return the observatory plus the last day (the day the analyst is asked about)."""
    from qcanary.canary import SCENARIOS, inject

    atk = {a.name: a for a in SCENARIOS}[scenario]
    running = days_running or min(atk.days, 14)
    flows = inject(o.flows, atk, len(o.flows) - running)
    return o.with_flows(flows), str(o.flows.index[-1].date())


@app.command()
def bq(
    query: str = typer.Argument(..., help="freshness, exposure_snapshot or dormant_flows"),
    out: Path = typer.Option(Path("data/out.parquet")),
    snapshot: str = typer.Option(datetime.now(UTC).strftime("%Y-%m-01")),
    start: str = typer.Option("2019-01-01", help="dormant_flows start"),
    project: str | None = typer.Option(None, help="GCP project for billing (sandbox is free)"),
    max_gb: float = 400.0,
    dry_run: bool = typer.Option(False, "--dry-run"),
) -> None:
    """Run one of the SQL files on BigQuery's public crypto_bitcoin dataset."""
    from qcanary import bq as bqm

    ts = lambda s: datetime.fromisoformat(s).replace(tzinfo=UTC)  # noqa: E731
    params = {
        "freshness": {},
        "exposure_snapshot": {"snapshot_ts": ts(snapshot)},
        "dormant_flows": {"start_ts": ts(start), "end_ts": ts(snapshot)},
    }[query]
    if dry_run:
        typer.echo(f"{query}: {bqm.estimate_gb(query, params, project):,.1f} GB")
        return
    df = bqm.run(query, params, out, project, max_gb)
    typer.echo(f"{len(df):,} rows -> {out}")


@app.command()
def mcp() -> None:
    """Serve the tools over MCP (stdio)."""
    from qcanary.agents.mcp_server import main

    main()


if __name__ == "__main__":  # pragma: no cover
    app()
