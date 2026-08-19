"""
Day 3 Practical — Enhanced Production Dashboard (SOLUTION)
Digital Transformation and AI in Oil & Gas | Enriched Edition

Run with:
    streamlit run day3_dashboard_ENHANCED.py

Three tabs:
  1. Production Dashboard — the original KPI/filter dashboard, enhanced
     (field filter, 3-month rolling trend, watercut chart)
  2. LAS Log Viewer — the unstructured-data pipeline made real:
     raw LAS file -> lasio -> structured DataFrame -> multi-track plot
  3. Ask the Data (AI chatbot) — answers by querying the REAL dataframe
     through function-calling, never from the LLM's imagination.
     Backends: rule-based (offline, always works) or a local Ollama model.

Files expected next to this script:
    well_production.csv   (run make_day3_data.py if missing)
    NFR-01_sample.las     (run make_sample_las.py if missing)
"""

import json
import re

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Field Operations Hub", layout="wide")

# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("well_production.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df = df[df["Well_Type"] == "Producer"]
    # Clean the known Activity-1 data-quality issues -> trustworthy view
    df = df[df["Oil_bbl"] >= 0]          # impossible negative readings
    df = df.drop_duplicates()
    return df

df = load_data()

st.title("🛢️ Field Operations Hub")
st.caption("Day 3 Enriched — dashboard, well logs, and an honest AI assistant in one app")

tab_dash, tab_las, tab_chat = st.tabs(
    ["📊 Production Dashboard", "📈 LAS Log Viewer", "🤖 Ask the Data"]
)

# ======================================================================
# TAB 1 — PRODUCTION DASHBOARD (enhanced)
# ======================================================================
with tab_dash:
    st.sidebar.header("Filters")

    fields = sorted(df["Field"].unique())
    selected_fields = st.sidebar.multiselect("Field", fields, default=fields)

    wells = sorted(df[df["Field"].isin(selected_fields)]["Well_ID"].unique())
    selected_wells = st.sidebar.multiselect("Wells", wells, default=wells)

    min_date, max_date = df["Date"].min(), df["Date"].max()
    date_range = st.sidebar.date_input(
        "Date range", value=(min_date, max_date),
        min_value=min_date, max_value=max_date,
    )
    show_rolling = st.sidebar.toggle("3-month rolling average", value=True)

    filtered = df[df["Well_ID"].isin(selected_wells)]
    if len(date_range) == 2:
        start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        filtered = filtered[(filtered["Date"] >= start) & (filtered["Date"] <= end)]

    # ---- KPI cards ----
    c1, c2, c3, c4 = st.columns(4)
    latest = filtered[filtered["Date"] == filtered["Date"].max()]
    with c1:
        st.metric("Wells Online", filtered["Well_ID"].nunique())
    with c2:
        st.metric("Current Month Oil (bbl)", f"{latest['Oil_bbl'].sum():,.0f}")
    with c3:
        st.metric("Avg Watercut", f"{filtered['Watercut'].mean():.1%}")
    with c4:
        st.metric("Total Oil in Range (bbl)", f"{filtered['Oil_bbl'].sum():,.0f}")

    st.divider()

    left, right = st.columns([2, 1])
    with left:
        st.subheader("Production Trend")
        monthly = filtered.groupby("Date")["Oil_bbl"].sum().reset_index()
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=monthly["Date"], y=monthly["Oil_bbl"],
            mode="lines+markers", name="Monthly oil",
            line=dict(color="#00C9B1", width=2),
            hovertemplate="%{x|%b %Y}<br>%{y:,.0f} bbl<extra></extra>",
        ))
        if show_rolling and len(monthly) >= 3:
            # rolling() = the signal-vs-noise fix from the theory, in code
            monthly["rolling3"] = monthly["Oil_bbl"].rolling(3).mean()
            fig.add_trace(go.Scatter(
                x=monthly["Date"], y=monthly["rolling3"],
                mode="lines", name="3-mo rolling avg",
                line=dict(color="#F5A623", width=3, dash="dot"),
            ))
        fig.update_layout(template="plotly_dark", height=380,
                          xaxis_title="Date", yaxis_title="Oil (bbl)")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Watercut Trend")
        wc = filtered.groupby("Date")["Watercut"].mean().reset_index()
        fig3 = go.Figure(go.Scatter(
            x=wc["Date"], y=wc["Watercut"], fill="tozeroy",
            line=dict(color="#3E8ED0"),
            hovertemplate="%{x|%b %Y}<br>%{y:.1%}<extra></extra>",
        ))
        fig3.update_layout(template="plotly_dark", height=260,
                           xaxis_title="Date", yaxis_title="Watercut",
                           yaxis_tickformat=".0%")
        st.plotly_chart(fig3, use_container_width=True)

    with right:
        st.subheader("Top Wells")
        totals = filtered.groupby("Well_ID")["Oil_bbl"].sum().sort_values()
        fig2 = go.Figure(go.Bar(
            x=totals.values, y=totals.index, orientation="h",
            marker_color="#8B6FC9",
        ))
        fig2.update_layout(template="plotly_dark", height=680,
                           xaxis_title="Total Oil (bbl)")
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Raw Data (Filtered)")
    st.dataframe(filtered.sort_values("Date", ascending=False),
                 use_container_width=True)

# ======================================================================
# TAB 2 — LAS LOG VIEWER
# The four-step unstructured pipeline, live:
#   ingest (lasio) -> extract (curves) -> land (DataFrame) -> visualize
# ======================================================================
with tab_las:
    st.subheader("Multi-Track Petrophysical Log Viewer")
    st.caption("Upload any LAS 2.0 file, or use the bundled sample (NFR-01_sample.las)")

    uploaded = st.file_uploader("LAS file", type=["las"])

    try:
        import lasio
    except ImportError:
        st.error("lasio is not installed. Run:  pip install lasio")
        st.stop()

    import io
    try:
        if uploaded is not None:
            las = lasio.read(io.StringIO(uploaded.getvalue().decode("utf-8", errors="ignore")))
        else:
            las = lasio.read("NFR-01_sample.las")
    except FileNotFoundError:
        st.warning("NFR-01_sample.las not found — run make_sample_las.py first, or upload a file.")
        st.stop()

    # Step 2-3 of the pipeline: extract curves, land them in a DataFrame
    log_df = las.df().reset_index()
    depth_col = log_df.columns[0]

    meta1, meta2, meta3 = st.columns(3)
    meta1.metric("Well", str(las.well.WELL.value) if "WELL" in las.well else "—")
    meta2.metric("Depth range (m)", f"{log_df[depth_col].min():.0f} – {log_df[depth_col].max():.0f}")
    meta3.metric("Curves", ", ".join(c.mnemonic for c in las.curves[1:]))

    # ---- Standard 3-track layout: GR | RHOB + NPHI | CALI ----
    import matplotlib.pyplot as plt
    plt.style.use("dark_background")

    available = [c.mnemonic for c in las.curves[1:]]
    fig, axes = plt.subplots(1, 3, figsize=(10, 11), sharey=True)
    depth = log_df[depth_col]

    # Track 1 — Gamma Ray (sand/shale)
    ax = axes[0]
    if "GR" in available:
        ax.plot(log_df["GR"], depth, color="#2ECC71", lw=0.9)
        ax.fill_betweenx(depth, log_df["GR"], 75,
                         where=(log_df["GR"] < 75), color="#F5D76E", alpha=0.35)
    ax.set_xlabel("GR (gAPI)")
    ax.set_title("Track 1 — GR")
    ax.invert_yaxis()
    ax.set_ylabel("Depth (m)")
    ax.grid(alpha=0.25)

    # Track 2 — Density + Neutron overlay (the classic gas-crossover track)
    ax = axes[1]
    if "RHOB" in available:
        ax.plot(log_df["RHOB"], depth, color="#E74C3C", lw=0.9, label="RHOB (g/cc)")
        ax.set_xlim(1.95, 2.95)
    ax.set_xlabel("RHOB (g/cc)", color="#E74C3C")
    if "NPHI" in available:
        ax2 = ax.twiny()
        ax2.plot(log_df["NPHI"], depth, color="#3498DB", lw=0.9, label="NPHI (v/v)")
        ax2.set_xlim(0.45, -0.15)   # reversed neutron scale — industry convention
        ax2.set_xlabel("NPHI (v/v)", color="#3498DB")
    ax.set_title("Track 2 — RHOB / NPHI")
    ax.grid(alpha=0.25)

    # Track 3 — Caliper (hole condition)
    ax = axes[2]
    if "CALI" in available:
        ax.plot(log_df["CALI"], depth, color="#95A5A6", lw=0.9)
        ax.axvline(8.5, color="#F5A623", ls="--", lw=0.8, alpha=0.7)
    ax.set_xlabel("CALI (in)")
    ax.set_title("Track 3 — CALI")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    st.pyplot(fig, use_container_width=False)

    with st.expander("What am I looking at? (for non-petrophysicists)"):
        st.markdown(
            "- **Track 1 (GR):** low gamma ray = clean sand (shaded), high = shale.\n"
            "- **Track 2 (RHOB/NPHI):** where the red density curve moves left while the "
            "blue neutron moves right, the curves *cross over* — the classic gas signature "
            "(visible in the lower sand of the sample file).\n"
            "- **Track 3 (CALI):** hole diameter. The bump near 1585 m is a washout — "
            "log readings there are less reliable.\n\n"
            "This tab **is** the unstructured-data pipeline from the theory deck: "
            "raw LAS text → `lasio` → structured DataFrame → analysis-ready plot."
        )

    st.dataframe(log_df.head(20), use_container_width=True)

# ======================================================================
# TAB 3 — ASK THE DATA (honest AI chatbot)
# Design rule from the theory deck: the bot answers by CALLING FUNCTIONS
# that query the real dataframe. The LLM only (a) picks the function and
# (b) phrases the answer. It never invents numbers.
# ======================================================================
with tab_chat:
    st.subheader("Ask the Data")
    st.caption("An honest chatbot: every number comes from a pandas query on the real data.")

    backend = st.radio(
        "Answer engine",
        ["Ollama (local LLM, free)", "Rule-based (offline, no LLM)"],
        horizontal=True,
    )
    ollama_model = st.text_input("Ollama model", "llama3",
                                 disabled=not backend.startswith("Ollama"))

    # ---------------- the TOOLS: real pandas queries ----------------
    def tool_total_oil(well: str | None = None) -> dict:
        d = df if not well else df[df["Well_ID"] == well.upper()]
        if d.empty:
            return {"error": f"no data for well {well}"}
        return {"well": well or "ALL", "total_oil_bbl": round(float(d["Oil_bbl"].sum()), 0)}

    def tool_top_wells(n: int = 3) -> dict:
        top = df.groupby("Well_ID")["Oil_bbl"].sum().sort_values(ascending=False).head(int(n))
        return {"top_wells": {k: round(float(v), 0) for k, v in top.items()}}

    def tool_avg_watercut(well: str | None = None) -> dict:
        d = df if not well else df[df["Well_ID"] == well.upper()]
        if d.empty:
            return {"error": f"no data for well {well}"}
        return {"well": well or "ALL", "avg_watercut": round(float(d["Watercut"].mean()), 3)}

    def tool_diagnose_drop() -> dict:
        """Which wells drove the change in the latest month? (mini diagnostic analytics)"""
        monthly = df.pivot_table(index="Date", columns="Well_ID",
                                 values="Oil_bbl", aggfunc="sum")
        if len(monthly) < 2:
            return {"error": "not enough history"}
        delta = (monthly.iloc[-1] - monthly.iloc[-2]).sort_values()
        total = float(delta.sum())
        worst = {k: round(float(v), 0) for k, v in delta.head(3).items()}
        return {"month": str(monthly.index[-1].date()),
                "field_change_bbl": round(total, 0),
                "biggest_declines": worst}

    TOOLS = {
        "total_oil": {"fn": tool_total_oil,
                      "desc": "Total oil production, optionally for one well. Args: well (optional, e.g. 'W-03')"},
        "top_wells": {"fn": tool_top_wells,
                      "desc": "Top N wells by cumulative oil. Args: n (default 3)"},
        "avg_watercut": {"fn": tool_avg_watercut,
                         "desc": "Average watercut, optionally for one well. Args: well (optional)"},
        "diagnose_drop": {"fn": tool_diagnose_drop,
                          "desc": "Explain the latest month-over-month production change and which wells drove it. Args: none"},
    }

    # ---------------- router 1: rule-based (always available) ----------------
    def route_rules(question: str) -> tuple[str, dict]:
        q = question.lower()
        well_match = re.search(r"w[- ]?(\d{1,2})", q)
        well = f"W-{int(well_match.group(1)):02d}" if well_match else None
        if any(k in q for k in ["drop", "decline", "why", "decrease", "down"]):
            return "diagnose_drop", {}
        if any(k in q for k in ["top", "best", "highest", "rank"]):
            n_match = re.search(r"top\s*(\d+)", q)
            return "top_wells", {"n": int(n_match.group(1)) if n_match else 3}
        if "watercut" in q or "water cut" in q:
            return "avg_watercut", {"well": well}
        return "total_oil", {"well": well}

    # ---------------- router 2: Ollama picks the tool ----------------
    def route_ollama(question: str) -> tuple[str, dict]:
        import requests
        tool_list = "\n".join(f"- {k}: {v['desc']}" for k, v in TOOLS.items())
        system = (
            "You route oilfield data questions to ONE tool. Tools:\n" + tool_list +
            "\nReply with ONLY a JSON object: {\"tool\": \"<name>\", \"args\": {...}}"
        )
        r = requests.post("http://localhost:11434/api/chat", json={
            "model": ollama_model, "stream": False, "format": "json",
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": question}],
        }, timeout=60)
        r.raise_for_status()
        choice = json.loads(r.json()["message"]["content"])
        tool = choice.get("tool", "total_oil")
        args = choice.get("args", {}) or {}
        if tool not in TOOLS:
            tool, args = "total_oil", {}
        return tool, args

    def phrase_ollama(question: str, tool: str, result: dict) -> str:
        import requests
        r = requests.post("http://localhost:11434/api/chat", json={
            "model": ollama_model, "stream": False,
            "messages": [
                {"role": "system", "content":
                 "Answer the user's question in 1-3 friendly sentences using ONLY the numbers "
                 "in this JSON tool result. Do not invent or estimate any number.\n"
                 f"Tool: {tool}\nResult: {json.dumps(result)}"},
                {"role": "user", "content": question},
            ],
        }, timeout=60)
        r.raise_for_status()
        return r.json()["message"]["content"]

    def phrase_rules(tool: str, result: dict) -> str:
        if "error" in result:
            return f"Sorry — {result['error']}."
        if tool == "total_oil":
            return f"Total oil for **{result['well']}**: **{result['total_oil_bbl']:,.0f} bbl** over the full period."
        if tool == "top_wells":
            lines = [f"{i+1}. **{w}** — {v:,.0f} bbl"
                     for i, (w, v) in enumerate(result["top_wells"].items())]
            return "Top wells by cumulative oil:\n\n" + "\n".join(lines)
        if tool == "avg_watercut":
            return f"Average watercut for **{result['well']}**: **{result['avg_watercut']:.1%}**."
        if tool == "diagnose_drop":
            declines = "\n".join(f"- **{w}**: {v:,.0f} bbl"
                                 for w, v in result["biggest_declines"].items())
            direction = "down" if result["field_change_bbl"] < 0 else "up"
            return (f"In **{result['month']}** the field moved **{direction} "
                    f"{abs(result['field_change_bbl']):,.0f} bbl** vs the prior month. "
                    f"Biggest movers:\n\n{declines}")
        return json.dumps(result)

    # ---------------- chat loop ----------------
    if "chat" not in st.session_state:
        st.session_state.chat = []

    for role, msg in st.session_state.chat:
        st.chat_message(role).markdown(msg)

    question = st.chat_input(
        "Try: 'Why did production drop?' · 'Top 5 wells' · 'Watercut for W-03'")
    if question:
        st.chat_message("user").markdown(question)
        st.session_state.chat.append(("user", question))
        try:
            if backend.startswith("Ollama"):
                tool, args = route_ollama(question)
            else:
                tool, args = route_rules(question)
            result = TOOLS[tool]["fn"](**args)
            if backend.startswith("Ollama"):
                answer = phrase_ollama(question, tool, result)
            else:
                answer = phrase_rules(tool, result)
            answer += f"\n\n`tool: {tool}({args})` — computed from well_production.csv"
        except Exception as e:
            answer = (f"Backend error: {e}\n\nTip: for the Ollama backend, make sure "
                      f"`ollama serve` is running and the model is pulled "
                      f"(`ollama pull {ollama_model}`). Or switch to the rule-based engine — it always works offline.")
        st.chat_message("assistant").markdown(answer)
        st.session_state.chat.append(("assistant", answer))
