# 🐤 Quantum Canary

**How much Bitcoin could a quantum computer steal, how fast could the network move to post-quantum
signatures, and would anyone notice the first attack?**

> ⚠️ **v0.1 runs on synthetic data, not on chain data.** Every figure, chart and detection rate this
> repo computes comes from a generated dataset whose totals are calibrated to
> [DefiLlama's](https://defillama.com/quantum-readiness/bitcoin) December 2026 aggregates. Its shape
> (by year, value and dormancy) and its daily flows are assumptions, so read the results as a test of
> the method, not as measurements of Bitcoin.
>
> **Still missing for real results:** the BigQuery SQL is written but has never been run against the
> real tables. Someone with a free BigQuery sandbox or a Kaggle account has to run
> [`notebooks/01_bigquery_snapshot.ipynb`](notebooks/01_bigquery_snapshot.ipynb), save
> `cohorts.parquet` and `flows.parquet` in `data/`, and then recompute the figures and CanaryBench.
> The commands are in [Quick start](#quick-start).

Quantum Canary is an agentic data-science project on Bitcoin's quantum risk. It has SQL designed to
classify the full UTXO set, three models, and an LLM analyst that quotes only numbers it can trace
back to a tool result:

| Module | Question | Method |
|---|---|---|
| **Exposure observatory** | Which coins have a public key on chain right now? | SQL over BigQuery's free `crypto_bitcoin` dataset, classified by script type and address reuse |
| **Migration simulator** | How many days of block space to move exposed coins to BIP-360 (P2MR) outputs? What is left of throughput with ML-DSA, SLH-DSA or Falcon? | BIP-141 weight accounting over the cohort table |
| **Q-day Monte Carlo** | When could a machine break secp256k1, and how much BTC is still exposed then? | 20k-path simulation of hardware growth vs. falling qubit requirements, with migration scenarios |
| **The canary** | Would we see an attacker draining Satoshi-era coins? | Robust z-score + CUSUM and an Isolation Forest on daily old-coin flows, scored on **CanaryBench** (injected attacks with known start dates) |
| **Analyst agent** | Any of the above, in plain English, or triage an alarm | LangGraph plan → tools → brief → **grounding check**, free LLMs (Ollama, Groq, Gemini), also served over **MCP** |

![Exposure](docs/exposure.png)
*Console on synthetic data.*

## Why now

* In 2026 Google Quantum AI, with Dan Boneh and Justin Drake, estimated that 256-bit elliptic-curve
  keys could be broken with **under 1,200 logical qubits, or under 500,000 physical qubits, in
  minutes** ([arXiv:2603.28846](https://arxiv.org/abs/2603.28846)).
* About **6.5M BTC (a third of the supply)** sits in outputs whose public key is already visible
  ([DefiLlama quantum readiness](https://defillama.com/quantum-readiness/bitcoin),
  [Glassnode](https://research.glassnode.com/measuring-bitcoins-quantum-exposed-supply/)).
* Bitcoin's fix, **BIP-360 (Pay-to-Merkle-Root)**, is still a proposal, and BIP-361 asks the
  uncomfortable question of freezing coins that never migrate.

Existing trackers publish a number. This repo publishes the **pipeline, the models and the
evaluation**, so anyone can run them on the chain once the
BigQuery step above is done.

### Myth vs. reality: P vs NP

The threat is **Shor's algorithm** running on a fault-tolerant quantum computer. It solves the
discrete-log problem behind ECDSA and Schnorr, and it is in BQP. It needs no proof that P = NP.
Nobody expects such a proof, and if one came, Bitcoin's hash functions would be the bigger worry.
Grover's algorithm only halves the security of SHA-256, which still leaves a comfortable margin.

## What counts as "exposed"

Shor recovers a private key from its **public** key, so a coin is open to an at-rest
("long-range") attack once its key is on chain:

| Script | Key visible? |
|---|---|
| P2PK (Satoshi-era coinbase), bare multisig, **P2TR (Taproot)** | Always: the key is in the output |
| P2PKH, P2WPKH, P2SH, P2WSH | Only after the address has spent once (**address reuse**) |

Every other coin is still exposed for the minutes a spend waits in the mempool ("short-range"
attack). The Q-day model covers that case.

## Results

> The numbers below come from **synthetic data calibrated to the published Dec 2026 aggregates**,
> so the repo runs with no credentials. Run [`notebooks/01_bigquery_snapshot.ipynb`](notebooks/01_bigquery_snapshot.ipynb)
> (free BigQuery sandbox or Kaggle) and the console switches to chain data on its own.

**Migration** (exposed coins only, value-first, one UTXO per transaction):

| Block space for migration | 90% of exposed value | Every exposed UTXO |
|---|---|---|
| 25% | ~15 days | ~172 days |
| 100% | ~4 days | ~43 days |

**After migration** a 1-input, 2-output payment grows from ~165 vB (ECDSA) to ~540 vB with
FN-DSA-512 (Falcon), ~1,080 vB with ML-DSA-44 and ~2,120 vB with SLH-DSA-128s. That is **3x to 13x fewer
payments per block**, the hidden cost of going post-quantum.

**Q-day** (default assumptions, which are sliders in the demo): P(by 2030) ≈ 0.2%,
P(by 2035) ≈ 22%, P(by 2040) ≈ 63%, median ≈ 2039. With a soft fork in 2029 and 35% of active
exposed coins migrating each year, the **median exposed at Q-day is ~1.7M BTC**. Almost all of it
is the floor of probably-lost dormant coins that will never migrate. That is the real policy
problem.

**CanaryBench** (20 random start dates per scenario; thresholds calibrated to 2 false alarms per
year on two clean years; false alarms measured out-of-sample):

| Scenario | Robust-z + CUSUM: caught | days to alarm | Isolation Forest: caught |
|---|---|---|---|
| smash-and-grab (30k BTC of P2PK in 2 days) | **100%** | 0 | 65% |
| slow-drain (100 BTC/day of P2PK, 90 days) | **95%** | 4 | 65% |
| mimicry (spread across all old-coin series) | 35% | 23 | 15% |
| reused-whale (one 6k BTC dormant address) | 0% | – | 5% |
| stealth-drain (12 BTC/day, under the noise) | 0% | – | 0% |
| *false alarm episodes per year* | *4.0* | | *3.0* |

The domain-shaped detector beats the generic one on the attacks that matter. The two misses are the
finding: **flow totals cannot see a patient attacker**. The next step is address-level signals,
such as the number of distinct Satoshi-era keys spent per day and how fresh the destinations are.

![Canary](docs/canary.png)
*Console on synthetic data with an injected attack.*

## The agent

```
plan (LLM picks tools) → act (Python) → brief (LLM, JSON schema) → check (every number must
appear in a tool result; one retry, then ungrounded numbers are stripped and flagged)
```

* Ten tools (`exposure_headline`, `attack_targets`, `migration_estimate`, `pq_capacity`,
  `qday_forecast`, `value_at_risk`, `canary_status`, `explain_alarm`, …), the same ones exposed by
  `qcanary mcp` to any MCP client (Claude Desktop, Cursor, your own agents).
* One OpenAI-compatible client covers **Ollama, Groq, Gemini and OpenRouter free tiers**. A list such
  as `CANARY_LLM=groq,gemini` falls back when a free tier rate-limits. `--record` saves
  answers so the public demo can **replay** a real model without keys.
* Alarm triage classifies *likely quantum attack* vs. *legitimate whale wake-up* from the
  evidence.

![Agent](docs/agent.png)

## Quick start

```bash
pip install -e ".[agents,demo,dev]"
qcanary report                                   # headline numbers (synthetic until you add data)
qcanary bench                                    # CanaryBench -> reports/canarybench.csv
qcanary ask "How long would a post-quantum migration take?"
qcanary ask "Triage this canary alarm" --attack slow-drain
CANARY_LLM=ollama qcanary ask "Which coins would an attacker target first?"   # local qwen3:8b
streamlit run streamlit_app.py
qcanary mcp                                      # MCP server over stdio
```

Real chain data (free, no card; **not yet tested end to end**): create a BigQuery sandbox project, then

```bash
pip install -e ".[bigquery]" && gcloud auth application-default login
qcanary bq freshness --project YOUR_PROJECT
qcanary bq exposure_snapshot --dry-run --project YOUR_PROJECT   # cost estimate first
qcanary bq exposure_snapshot --out data/cohorts.parquet --project YOUR_PROJECT
qcanary bq dormant_flows --out data/flows.parquet --project YOUR_PROJECT
```

Every query is dry-run first and refused above `--max-gb` (400 GB by default), so a typo cannot
burn the free monthly terabyte.

## Layout

```
src/qcanary/
  taxonomy.py      exposure rules per script type, signature sizes (FIPS 204/205/206)
  exposure.py      classify UTXOs, cohort reports, attack-target ranking
  sql/             BigQuery: freshness, exposure_snapshot, dormant_flows
  migration.py     block-space and throughput simulator
  qday.py          Q-day Monte Carlo and value at risk
  canary.py        detectors, attack scenarios, CanaryBench
  observatory.py   one API used by CLI, console, agent and MCP
  agents/          LangGraph analyst, free-tier LLM client, MCP server
streamlit_app.py   console (Streamlit Community Cloud)
notebooks/         BigQuery / Kaggle notebook for chain data
```

## Limits, stated plainly

* The BigQuery queries have not been run on the real tables, and the tests do not cover them.
* Synthetic numbers are calibrated to the published totals, but their shapes (by year, value,
  dormancy) are assumptions until the BigQuery snapshot replaces them.
* Transaction weights are typical sizes, good to about 10%.
* The Q-day model is a scenario tool. Its value is showing how the answer moves with the inputs,
  not giving a date.
* The canary sees aggregate flows only. CanaryBench shows exactly which attacks that misses.

Part of a portfolio with [Sentinel](https://github.com/JalilSynth/sentinel-fraud-detection)
(fraud and AML with GNNs and agents) and [Lever](https://github.com/JalilSynth/lever-causal-agent)
(agentic causal inference). MIT license.
