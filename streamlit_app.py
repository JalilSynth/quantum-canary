"""Quantum Canary console (Streamlit Community Cloud entry point).

Runs keyless: the analyst uses the offline rules baseline, or replays recorded real-model answers
from ``demo/answers.jsonl``. Add ``GROQ_API_KEY`` / ``GEMINI_API_KEY`` to the app's secrets to use a
live free-tier model. Put BigQuery parquet files in ``data/`` to show chain numbers.
"""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from qcanary import exposure, migration, qday
from qcanary.canary import SCENARIOS, RobustZDetector, inject
from qcanary.observatory import Observatory

st.set_page_config(page_title="Quantum Canary", page_icon="🐤", layout="wide")

# Reference palette (dataviz skill): categorical slots in fixed order.
S1, S2, S3 = "#257de0", "#f47230", "#00b894"
EXPOSURE_COLORS = {"always": S1, "reused": S2, "hidden": S3, "none": "#9c9c9c"}
DATA = Path("data")


def _layout(fig: go.Figure, title: str, y: str = "", x: str = "") -> go.Figure:
    fig.update_layout(
        title=title,
        template="plotly_white",
        height=360,
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", y=-0.15, x=0, yanchor="top"),
        bargap=0.25,
        yaxis_title=y,
        xaxis_title=x,
        hovermode="x unified",
    )
    fig.update_yaxes(gridcolor="#eeeeee")
    return fig


@st.cache_resource
def load() -> Observatory:
    c, f = DATA / "cohorts.parquet", DATA / "flows.parquet"
    if c.exists():
        return Observatory.from_files(c, f if f.exists() else None)
    return Observatory.synthetic()


obs = load()
st.title("🐤 Quantum Canary")
st.caption(
    "How much Bitcoin a quantum computer could steal, how fast the network could migrate to "
    "post-quantum signatures, and a canary that watches for the first attack. "
    f"Data: **{obs.source}**."
)
if "synthetic" in obs.source:
    st.info(
        "Demo mode: numbers come from synthetic data calibrated to published Dec 2026 aggregates. "
        "Run `qcanary bq exposure_snapshot` (free BigQuery sandbox) for chain numbers.",
        icon="ℹ️",
    )

tab_exp, tab_mig, tab_q, tab_can, tab_agent = st.tabs(
    ["Exposure", "Migration", "Q-day", "Canary", "Analyst agent"]
)

# ------------------------------------------------------------------ exposure
with tab_exp:
    h = obs.exposure_headline()
    k = st.columns(4)
    k[0].metric(
        "Exposed BTC",
        f"{h['exposed_btc'] / 1e6:.2f}M",
        f"{h['exposed_share_pct']}% of supply",
        delta_color="off",
    )
    k[1].metric("In P2PK (Satoshi era)", f"{h['p2pk_btc'] / 1e6:.2f}M")
    k[2].metric("In reused addresses", f"{h['reused_exposed_btc'] / 1e6:.2f}M")
    k[3].metric("Exposed and dormant 5y+", f"{h['dormant_exposed_btc'] / 1e6:.2f}M")

    c1, c2 = st.columns(2)
    t = exposure.by_script_type(obs.cohorts)
    fig = go.Figure()
    for e in ["always", "reused", "hidden"]:
        fig.add_bar(
            y=t.index,
            x=t[e] / 1e6,
            name=e,
            orientation="h",
            marker_color=EXPOSURE_COLORS[e],
            marker_line=dict(color="white", width=2),
            hovertemplate="%{y}: %{x:.2f}M BTC<extra>" + e + "</extra>",
        )
    fig.update_layout(barmode="stack")
    c1.plotly_chart(
        _layout(fig, "BTC by script type and exposure", x="million BTC"), use_container_width=True
    )

    y = exposure.by_created_year(obs.cohorts)
    fig = go.Figure()
    fig.add_bar(
        x=y.index,
        y=y["exposed_btc"] / 1e6,
        name="exposed",
        marker_color=S1,
        hovertemplate="%{x}: %{y:.2f}M BTC exposed<extra></extra>",
    )
    fig.add_bar(
        x=y.index,
        y=(y["btc"] - y["exposed_btc"]) / 1e6,
        name="hidden",
        marker_color=S3,
        hovertemplate="%{x}: %{y:.2f}M BTC hidden<extra></extra>",
    )
    fig.update_layout(barmode="stack")
    c2.plotly_chart(
        _layout(fig, "Unspent BTC by year it was created", y="million BTC"),
        use_container_width=True,
    )

    st.subheader("What an attacker cracks first")
    st.caption("Exposed cohorts ranked by BTC per key: one cracked key is worth the whole UTXO.")
    st.dataframe(
        pd.DataFrame(obs.attack_targets(10)["rows"]), use_container_width=True, hide_index=True
    )

# ------------------------------------------------------------------ migration
with tab_mig:
    c1, c2, c3 = st.columns(3)
    share = c1.slider("Block space given to migration", 0.05, 1.0, 0.25, 0.05)
    batch = c2.slider("UTXOs consolidated per transaction", 1, 20, 1)
    everything = c3.toggle("Migrate every UTXO, not only exposed ones")
    m = obs.migration_estimate(share, batch, not everything)
    k = st.columns(3)
    k[0].metric("UTXOs to move", f"{m['utxos_to_migrate'] / 1e6:.1f}M")
    k[1].metric("Days for 90% of the value", f"{m['days_90pct_value']:,.1f}")
    k[2].metric("Days for every UTXO", f"{m['days_all']:,.0f}")
    st.caption(
        "Assumes value-first ordering and typical input weights (BIP-141 weight units); "
        "migration transactions still sign with today's keys into BIP-360 P2MR outputs."
    )

    cap = migration.capacity_table()
    fig = go.Figure()
    fig.add_bar(
        x=cap["scheme"],
        y=cap["tps"],
        marker_color=[S2 if not q else S1 for q in cap["quantum_safe"]],
        marker_line=dict(color="white", width=2),
        text=cap["tps"].round(1),
        textposition="outside",
        hovertemplate="%{x}: %{y:.2f} payments/s<extra></extra>",
    )
    st.plotly_chart(
        _layout(
            fig,
            "Throughput after migration: 1-input, 2-output payments per second "
            "(orange = not quantum-safe)",
            y="tx / second",
        ),
        use_container_width=True,
    )
    st.dataframe(
        cap[
            ["scheme", "standard", "sig_bytes", "pubkey_bytes", "tx_vbytes", "tps", "vs_ecdsa"]
        ].round(2),
        use_container_width=True,
        hide_index=True,
    )

# ------------------------------------------------------------------ Q-day
with tab_q:
    st.caption(
        "A scenario tool, not a prediction. Defaults follow Babbush, Gidney, Boneh et al. "
        "(arXiv:2603.28846): under 500k physical qubits to break 256-bit ECDLP in minutes."
    )
    c1, c2, c3, c4 = st.columns(4)
    req = c1.select_slider(
        "Qubits needed today (median)",
        [100_000, 250_000, 500_000, 1_000_000, 2_000_000, 5_000_000],
        500_000,
    )
    dbl = c2.slider("Hardware doubling time (years)", 0.5, 5.0, (0.9, 3.0), 0.1)
    gain = c3.slider("Algorithmic gain per year (max)", 0.0, 0.4, 0.2, 0.05)
    stall = c4.slider("Chance scaling stalls for good", 0.0, 0.6, 0.15, 0.05)
    a = replace(
        qday.QDayAssumptions(),
        requirement_median=req,
        doubling_years_low=dbl[0],
        doubling_years_high=dbl[1],
        algo_gain_high=gain,
        stall_probability=stall,
    )
    sims = qday.simulate(a)
    s = qday.summary(sims)
    k = st.columns(4)
    k[0].metric("P(Q-day by 2030)", f"{100 * s['p_by_2030']:.1f}%")
    k[1].metric("P(Q-day by 2035)", f"{100 * s['p_by_2035']:.1f}%")
    k[2].metric("P(Q-day by 2040)", f"{100 * s['p_by_2040']:.1f}%")
    k[3].metric(
        "Median year",
        "after 2050" if s["median_year"] == float("inf") else f"{s['median_year']:.0f}",
    )
    cd = qday.cdf(sims, a)
    fig = go.Figure(
        go.Scatter(
            x=cd["year"],
            y=cd["p_qday_by_year"],
            mode="lines",
            line=dict(color=S1, width=2),
            hovertemplate="%{x}: %{y:.0%}<extra></extra>",
        )
    )
    fig.update_yaxes(tickformat=".0%", range=[0, 1])
    st.plotly_chart(
        _layout(fig, "Probability a quantum computer can break secp256k1 by year"),
        use_container_width=True,
    )

    st.subheader("BTC still exposed when Q-day arrives")
    c1, c2 = st.columns(2)
    start = c1.slider("Post-quantum soft fork activates in", 2027, 2040, 2029)
    rate = c2.slider("Share of active exposed coins migrated per year", 0.05, 0.9, 0.35, 0.05)
    hh = exposure.headline(obs.cohorts)
    v = qday.value_at_risk(
        sims, hh["exposed_btc"], hh["dormant_exposed_btc"], qday.MigrationScenario(start, rate)
    )["btc_at_risk"].dropna()
    k = st.columns(3)
    k[0].metric("Median BTC exposed at Q-day", f"{v.median() / 1e6:.2f}M")
    k[1].metric("90th percentile", f"{v.quantile(0.9) / 1e6:.2f}M")
    k[2].metric(
        "Floor: probably-lost coins",
        f"{hh['dormant_exposed_btc'] * 0.8 / 1e6:.2f}M",
        help="Dormant 10y+ coins whose keys are likely lost never migrate; only a freeze "
        "(BIP-361 style) or a 'digital salvage' policy removes this floor.",
    )
    st.caption(
        "Why not P vs NP? Breaking ECDSA needs Shor's algorithm on a quantum computer, not "
        "a proof that P = NP; nobody expects one, and it is not needed for this threat."
    )

# ------------------------------------------------------------------ canary
with tab_can:
    c1, c2 = st.columns([2, 1])
    scenario = c1.selectbox(
        "Inject a simulated quantum attack", ["none"] + [x.name for x in SCENARIOS]
    )
    days_ago = c2.slider("Attack started (days before the end of the data)", 5, 200, 60)
    flows = obs.flows
    if scenario != "none":
        atk = next(x for x in SCENARIOS if x.name == scenario)
        st.caption(atk.description)
        flows = inject(flows, atk, len(flows) - days_ago)
    det = RobustZDetector().calibrate(obs.flows.iloc[: obs.train_days])
    sc = det.score(flows)
    alarms = (sc["spike"] > det.z_threshold) | (sc["cusum"] > det.h_threshold)
    view = flows.iloc[-365:]
    fig = go.Figure()
    fig.add_scatter(
        x=view.index,
        y=view["p2pk_10y"],
        mode="lines",
        name="P2PK coins 10y+ moved",
        line=dict(color=S1, width=2),
        hovertemplate="%{y:,.0f} BTC<extra></extra>",
    )
    al = view.index[alarms.iloc[-365:].to_numpy()]
    fig.add_scatter(
        x=al,
        y=view.loc[al, "p2pk_10y"],
        mode="markers",
        name="alarm (any watched series)",
        marker=dict(color=S2, size=9, line=dict(color="white", width=2)),
        hovertemplate="ALARM %{x|%Y-%m-%d}<extra></extra>",
    )
    fig.update_yaxes(type="log", dtick=1)
    st.plotly_chart(
        _layout(
            fig, "Daily BTC moved from Satoshi-era P2PK outputs (last 365 days, log)", y="BTC/day"
        ),
        use_container_width=True,
    )
    if scenario != "none":
        start_day = flows.index[len(flows) - days_ago]
        caught = [d for d in al if d >= start_day]
        if caught:
            st.success(f"Caught {(caught[0] - start_day).days} days after the attack started.")
        else:
            st.error("Not caught. Flow data alone cannot see this attack (see CanaryBench below).")
    bench = Path("reports/canarybench.csv")
    if bench.exists():
        st.subheader(
            "CanaryBench: 20 random start dates per scenario; thresholds calibrated to 2 "
            "false alarms/year on the training years (the last column is out-of-sample)"
        )
        st.dataframe(pd.read_csv(bench).round(2), use_container_width=True, hide_index=True)

# ------------------------------------------------------------------ agent
with tab_agent:
    from qcanary.agents.fake import FakeLLM
    from qcanary.agents.graph import ask, fmt_number
    from qcanary.agents.llm import ReplayLLM, llm_from_env

    replay = Path("demo/answers.jsonl")
    options = ["offline rules baseline"]
    if replay.exists():
        options.insert(0, "replay of a real model")

    def _secret(key: str) -> str | None:
        try:
            return st.secrets.get(key) or os.getenv(key)
        except Exception:  # no secrets.toml
            return os.getenv(key)

    for key, name in [("GROQ_API_KEY", "groq"), ("GEMINI_API_KEY", "gemini")]:
        if val := _secret(key):
            os.environ[key] = val
            options.insert(0, name)
    mode = st.radio("Model", options, horizontal=True)
    examples = [
        "How much BTC could a quantum computer steal, and when?",
        "How long would a post-quantum migration take, and what does it cost in throughput?",
        "Which coins would an attacker target first?",
    ]
    q = st.selectbox("Question", examples + ["(write your own)"])
    if q == "(write your own)":
        q = st.text_input("Your question", "Is Taproot safer than P2PKH against quantum attacks?")
    attack = st.selectbox("…or triage an injected attack", ["none"] + [x.name for x in SCENARIOS])
    if st.button("Run the analyst", type="primary"):
        o = obs
        if attack != "none":
            from qcanary.cli import demo_attack

            o, day = demo_attack(obs, attack)
            q = f"Triage this canary alarm (alarm day {day})"
        llm = (
            ReplayLLM(replay, fallback=FakeLLM())
            if mode.startswith("replay")
            else FakeLLM()
            if mode.startswith("offline")
            else llm_from_env(mode)
        )
        with st.spinner("plan → tools → brief → grounding check"):
            state = ask(q, o, llm)
        b = state["brief"]
        st.markdown(f"**[{b['verdict']}]** {b['headline']}")
        st.markdown(
            "\n".join(
                f"- {k['label']}: **{fmt_number(k['value'])}** {k['unit']}"
                for k in b["key_numbers"]
            )
        )
        st.write(b["explanation"])
        st.markdown("**Actions**\n" + "\n".join(f"- {a}" for a in b["recommended_actions"]))
        st.caption(
            " · ".join(b["caveats"])
            + f" · tools: {', '.join(r['tool'] for r in state['results'])}"
            + f" · grounded: {state.get('grounded')}"
        )
        with st.expander("Tool calls and raw results"):
            st.json(state["results"])
