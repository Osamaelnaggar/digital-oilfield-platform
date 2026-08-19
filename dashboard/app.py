"""
dashboard/app.py

Digital Oilfield Platform — Capstone Dashboard
================================================
Run with:
    streamlit run dashboard/app.py

--------------------------------------------------------------------------
Real data (Volve North Sea data swap)
--------------------------------------------------------------------------
This dashboard used to run on fully synthetic data (5 fictional fields, 32
fabricated wells). It now runs on Equinor's real, public Volve field
dataset: one real field ("VOLVE"), 7 real production/injection wellbores,
and 3 real logged wellbores (15/9-19's sidetracks A/BT2/SR) with LAS/DLIS
logs but no production history in this dataset. See
dashboard/data_access.py's module docstring for the full real-vs-synthetic
breakdown — the short version: production volumes, pressure/temperature,
LAS/DLIS logs and lithofacies are real; per-well map coordinates are a real
field center with synthetic per-well offsets; events/PVT/wellbore
trajectory have no real source in this dataset and are left empty rather
than fabricated.

Reads primarily from PostgreSQL (the platform's own pipeline output, now
fed by the real Volve workbook via etl/extract.py). Falls back to local
CSV/parquet files automatically if the database isn't reachable — see
dashboard/data_access.py.

Tabs
----
 1. KPIs                     7. Production vs Pressure
 2. Production Trend         8. LAS Log Viewer
 3. Forecast (all 6 models)  9. DLIS Viewer
 4. Well Performance        10. Ask the Data (Ollama LLM)
 5. Pressure / SCADA        11. Geospatial Analysis
 6. Map (well locations)    12. Data Explorer (upload CSV or LAS)
"""

import io
import json
import re as _re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import data_access as da

st.set_page_config(page_title="Digital Oilfield Platform — Capstone Dashboard",
                    page_icon="🛢️", layout="wide")


def normalize_volve_well_name(name: str) -> str:
    """LAS/DLIS well names come back as e.g. 'NO_15/9-19_A' or
    'NO 15/9-19_BT2'; wells_master/lithofacies/wellbores use '15/9-19 A' /
    '15/9-19 BT2' / '15/9-19 SR'. This reconciles the two so a loaded LAS
    or DLIS file can be matched back to the right wells_master/lithofacies
    row. Real string, just normalized — not a data transformation."""
    if not name:
        return name
    n = str(name).strip()
    n = _re.sub(r"^NO[_ ]", "", n, flags=_re.IGNORECASE)
    n = n.replace("_", " ")
    return n.strip()


# --------------------------------------------------------------------------
# Load everything once, up front, so tabs share the same filtered context
# --------------------------------------------------------------------------
wells_master, wells_src = da.load_wells_master()
production, prod_src = da.load_production()
forecast, forecast_src = da.load_forecast()
sensors, sensors_src = da.load_sensors()
events, events_src = da.load_events()
pvt, pvt_src = da.load_pvt()
wellbores, wellbores_src = da.load_wellbores()
lithofacies, lith_src = da.load_lithofacies()

# Six-model comparison (Random Forest, XGBoost, Arps, ARIMA, RNN, LSTM) —
# see ml/model_utils.py for the shared backtest/forecast methodology and
# dashboard/data_access.py's loaders for what each file actually contains.
model_forecasts, model_forecasts_src = da.load_all_model_forecasts()
model_comparison, model_comparison_src = da.load_model_comparison()
model_comparison_summary, _ = da.load_model_comparison_summary()
tree_learning_curves, _ = da.load_learning_curves()
dl_learning_curves, _ = da.load_deep_learning_curves()
arima_order_selection, _ = da.load_arima_order_selection()
arps_params, _ = da.load_arps_params()
arps_fit_diagnostics, _ = da.load_arps_fit_diagnostics()

# Shared color mapping for the 6 forecast models — used by both the
# Forecast tab and the Model Comparison tab so a model's color is
# consistent across the whole dashboard.
MODEL_COLORS = {
    "RandomForest": "#2E8B57", "XGBoost": "#8E44AD", "Arps": "#D35400",
    "ARIMA": "#2471A3", "RNN": "#C0392B", "LSTM": "#F2A541",
}

# data_access.load_production() already normalizes both the DB and CSV
# branches onto one schema (date/well_id/oil/water/gas/watercut/...) — no
# further renaming needed here. prod_n name kept for minimal diff against
# the rest of this file's tab logic.
prod_n = production.copy() if production is not None else pd.DataFrame()
if len(prod_n) and "watercut" not in prod_n.columns and {"oil", "water"}.issubset(prod_n.columns):
    prod_n["watercut"] = (prod_n["water"] / (prod_n["oil"] + prod_n["water"]).replace(0, np.nan)).fillna(0)

# --------------------------------------------------------------------------
# Sidebar — global filters + data source status
# --------------------------------------------------------------------------
st.sidebar.title("🛢️ Digital Oilfield")
st.sidebar.caption("Real Volve North Sea data")

with st.sidebar.expander("Data source status", expanded=False):
    st.write(f"Wells master: **{wells_src}**")
    st.write(f"Production (Volve, real): **{prod_src}**")
    st.write(f"Forecast (LSTM production feed): **{forecast_src}**")
    st.write(f"Forecast (all 6 models): **{model_forecasts_src}**")
    st.write(f"Pressure/temp (real, daily): **{sensors_src}**")
    st.write(f"Lithofacies (real CPI flags): **{lith_src}**")
    if da.get_engine() is None:
        st.warning("No PostgreSQL connection — showing CSV/parquet fallback data. "
                   "Start the project's Docker stack to see live pipeline data.")

    try:
        import requests as _requests
        _r = _requests.get(f"{da.get_ollama_url()}/api/tags", timeout=1.5)
        ollama_ok = _r.status_code == 200
    except Exception:
        ollama_ok = False
    if ollama_ok:
        st.success(f"Ollama: reachable at {da.get_ollama_url()}")
    else:
        st.info(f"Ollama: not reachable at {da.get_ollama_url()} — the 'Ask the Data' tab's "
                "rule-based engine still works without it. Start Ollama (`ollama serve`, or the "
                "`ollama` service in docker-compose.yml) to enable the LLM engine.")

st.sidebar.markdown("### Filters")
all_fields = sorted(wells_master["field"].dropna().unique()) if "field" in wells_master.columns else []
sel_fields = st.sidebar.multiselect("Field", all_fields, default=all_fields)

wells_in_field = wells_master[wells_master["field"].isin(sel_fields)]["well_id"].unique() if sel_fields else wells_master["well_id"].unique()
all_wells_for_filter = sorted(set(prod_n.get("well_id", pd.Series(dtype=str))))
default_wells = [w for w in all_wells_for_filter if w in wells_in_field] or all_wells_for_filter
sel_wells = st.sidebar.multiselect("Wells", all_wells_for_filter, default=default_wells)

date_candidates = prod_n.get("date", pd.Series(dtype="datetime64[ns]"))
if len(date_candidates):
    dmin, dmax = date_candidates.min(), date_candidates.max()
    date_range = st.sidebar.date_input("Date range", [dmin.date(), dmax.date()],
                                        min_value=dmin.date(), max_value=dmax.date())
else:
    date_range = None

st.sidebar.caption("Filters apply to Production, KPI, Well Performance and Pressure tabs.")


def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    out = df
    if "well_id" in out.columns and sel_wells:
        out = out[out["well_id"].isin(sel_wells)]
    if "date" in out.columns and date_range and len(date_range) == 2:
        out = out[(out["date"] >= pd.Timestamp(date_range[0])) & (out["date"] <= pd.Timestamp(date_range[1]))]
    return out


f_prod = apply_filters(prod_n)
f_prod_all = f_prod  # kept for minimal diff — there is only one real production feed now

st.title("Digital Oilfield Platform")
st.caption("Real Volve North Sea field data — unified view across the pipeline, real pressure "
           "telemetry, well logs (LAS/DLIS), and AI models")

TAB_NAMES = ["📊 KPIs", "📈 Production Trend", "🔮 Forecast", "🏆 Well Performance",
             "📉 Pressure / SCADA", "🗺️ Map", "🔬 Production vs Pressure", "🪨 LAS Viewer",
             "🧬 DLIS Viewer", "🤖 Ask the Data", "🌍 Geospatial", "📁 Data Explorer",
             "⚖️ Model Comparison"]
(tab_kpi, tab_trend, tab_forecast, tab_perf, tab_pressure, tab_map,
 tab_analysis, tab_las, tab_dlis, tab_llm, tab_geo, tab_explorer, tab_compare) = st.tabs(TAB_NAMES)

# ==========================================================================
# TAB 1 — KPIs
# ==========================================================================
with tab_kpi:
    st.subheader("Field KPIs")
    if f_prod_all.empty:
        st.info("No production data for the current filter selection.")
    else:
        latest_date = f_prod_all["date"].max()
        latest = f_prod_all[f_prod_all["date"] == latest_date]
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Active wells", f_prod_all["well_id"].nunique())
        c2.metric("Total oil (period)", f"{f_prod_all['oil'].sum():,.0f} bbl" if "oil" in f_prod_all else "N/A")
        c3.metric("Total gas (period)", f"{f_prod_all['gas'].sum():,.0f} Mscf" if "gas" in f_prod_all else "N/A")
        avg_wc = f_prod_all["watercut"].mean() if "watercut" in f_prod_all.columns else None
        c4.metric("Avg water cut", f"{avg_wc:.1%}" if avg_wc is not None else "N/A")
        c5.metric("Latest report date", str(latest_date.date()) if pd.notna(latest_date) else "N/A")

        st.divider()
        left, right = st.columns([2, 1])
        with left:
            st.markdown("**Oil production by field (period total)**")
            # wells_master is the authoritative source for field assignment.
            merged = f_prod_all.drop(columns=["field"], errors="ignore").merge(
                wells_master[["well_id", "field"]], on="well_id", how="left")
            by_field = merged.groupby("field", dropna=False)["oil"].sum().reset_index()
            fig = px.bar(by_field, x="field", y="oil", color="field")
            fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Oil (bbl)")
            st.plotly_chart(fig, width='stretch')
        with right:
            st.markdown("**Data quality**")
            qlog, qsrc = da.load_quality_log()
            if len(qlog):
                st.dataframe(qlog.tail(10), width='stretch', hide_index=True)
                st.caption("Real anomalies found in the source Volve spreadsheet — see "
                           "digital_oilfield_well_id_fix/ and data_access.py for details.")
            else:
                st.caption("No data_quality_log rows available yet — run the quality DAG.")

        st.markdown("**Recent well events**")
        if len(events):
            f_events = events[events["well_id"].isin(sel_wells)] if sel_wells and "well_id" in events.columns else events
            st.dataframe(f_events.sort_values("timestamp", ascending=False).head(10),
                         width='stretch', hide_index=True)
        else:
            st.caption("No real operational-events/intervention log was supplied for Volve in "
                       "this dataset — left empty rather than fabricated.")

# ==========================================================================
# TAB 2 — Production Trend
# ==========================================================================
with tab_trend:
    st.subheader("Production Trend")
    plot_df = f_prod_all

    if plot_df is None or plot_df.empty or "oil" not in plot_df.columns:
        st.warning("No production rows for this selection.")
        st.info("Widen or clear the well/date filters in the sidebar.")
    else:
        rolling = st.toggle("Show 7-point rolling average", value=True)
        daily = plot_df.groupby("date")["oil"].sum().reset_index()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=daily["date"], y=daily["oil"], mode="lines",
                                  name="Oil", line=dict(color="#1C7293")))
        if rolling and len(daily) >= 7:
            daily["roll"] = daily["oil"].rolling(7).mean()
            fig.add_trace(go.Scatter(x=daily["date"], y=daily["roll"], mode="lines",
                                      name="7-pt rolling avg", line=dict(color="#F2A541", dash="dot")))
        fig.update_layout(height=380, xaxis_title="Date", yaxis_title="Oil (bbl)")
        st.plotly_chart(fig, width='stretch')

        st.caption("Zero-oil stretches are real — they're days a well was shut in or on test "
                   "(ON_STREAM_HRS = 0 in the source data), not missing data.")

        st.markdown("**By well**")
        fig2 = px.line(plot_df, x="date", y="oil", color="well_id")
        fig2.update_layout(height=380)
        st.plotly_chart(fig2, width='stretch')

        if "watercut" in plot_df.columns:
            st.markdown("**Water cut trend**")
            wc = plot_df.groupby("date")["watercut"].mean().reset_index()
            fig3 = px.area(wc, x="date", y="watercut")
            fig3.update_layout(height=260, yaxis_tickformat=".0%")
            st.plotly_chart(fig3, width='stretch')

# ==========================================================================
# TAB 3 — Forecast (all 6 models)
# ==========================================================================
with tab_forecast:
    st.subheader("Production Forecast")
    st.caption(
        "Choose a well to see its forecast from any (or all) of the 6 models — Random Forest, "
        "XGBoost, Arps decline, ARIMA, RNN, LSTM — each trained/fit on real Volve production "
        "(see the Model Comparison tab for full backtest accuracy). Predictions are shown as "
        "three bands: **Low / Med / High** — each model's own prediction interval (a real "
        "statistical confidence interval for ARIMA; a ±10% band around the point forecast for "
        "the others — see ml/model_utils.py). Run the 6 scripts under `ml/` (or trigger "
        "`oilfield_forecasting_pipeline` in Airflow) to (re)generate these."
    )

    if model_forecasts is None or model_forecasts.empty:
        st.warning("No forecast data yet — run the 6 model scripts under `ml/` first (or "
                   "trigger `oilfield_forecasting_pipeline` in Airflow).")
    else:
        fc_wells = sorted(model_forecasts["well_id"].dropna().unique())
        fc_models_all = [m for m in MODEL_COLORS if m in model_forecasts["model_name"].unique()]

        c1, c2 = st.columns(2)
        with c1:
            fc_well = st.selectbox("Well", fc_wells, key="fc_well")
        with c2:
            fc_model_choice = st.selectbox("Model", ["All models"] + fc_models_all, key="fc_model_choice")

        well_fc = model_forecasts[model_forecasts["well_id"] == fc_well]
        actual_df = (f_prod[f_prod["well_id"] == fc_well].sort_values("date")
                     if "well_id" in f_prod.columns else pd.DataFrame())
        last_real_date = actual_df["date"].max() if len(actual_df) else None

        future_fc = well_fc[well_fc["is_backtest"] == False].copy()
        if last_real_date is not None and len(future_fc):
            max_horizon = max(int((future_fc["forecast_date"].max() - last_real_date).days), 1)
        else:
            max_horizon = 90
        horizon_days = st.slider("Days ahead", min_value=1, max_value=max_horizon,
                                  value=min(30, max_horizon), key="fc_horizon")
        target_date = (last_real_date + pd.Timedelta(days=horizon_days)) if last_real_date is not None else None

        def _nearest_row(df, target):
            if target is None or df.empty:
                return None
            idx = (df["forecast_date"] - target).abs().idxmin()
            return df.loc[idx]

        if fc_model_choice == "All models":
            st.markdown(f"#### Prediction {horizon_days} days ahead — all models")
            rows = []
            for m in fc_models_all:
                r = _nearest_row(future_fc[future_fc["model_name"] == m], target_date)
                if r is not None:
                    rows.append({"Model": m, "Date": r["forecast_date"].date(),
                                 "Low (bbl/d)": round(r["prediction_lower"], 1),
                                 "Med (bbl/d)": round(r["predicted_oil"], 1),
                                 "High (bbl/d)": round(r["prediction_upper"], 1)})
            if rows:
                st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)
            else:
                st.info("No future forecast rows near that horizon for this well yet.")

            st.markdown("#### Trend — actual vs. each model's median (Med) forecast")
            fig_all = go.Figure()
            if len(actual_df):
                fig_all.add_trace(go.Scatter(x=actual_df["date"], y=actual_df["oil"], mode="lines",
                                              name="Actual oil", line=dict(color="#1C1C1C", width=2)))
            for m in fc_models_all:
                mdf = well_fc[well_fc["model_name"] == m].sort_values("forecast_date")
                if mdf.empty:
                    continue
                fig_all.add_trace(go.Scatter(x=mdf["forecast_date"], y=mdf["predicted_oil"], mode="lines",
                                              name=m, line=dict(color=MODEL_COLORS.get(m, "#888"), width=1.8)))
            if last_real_date is not None:
                fig_all.add_vline(x=last_real_date, line_width=1, line_dash="dot", line_color="#5C7080")
            fig_all.update_layout(height=420, xaxis_title="Date", yaxis_title="Oil (bbl/d)",
                                   legend=dict(orientation="h", yanchor="bottom", y=1.06),
                                   hovermode="x unified")
            st.plotly_chart(fig_all, width='stretch')
            st.caption("Med (median) line only here to keep 6 overlapping models readable — switch "
                       "the Model dropdown above to a single model to see its full Low/Med/High band.")

        else:
            mdf = well_fc[well_fc["model_name"] == fc_model_choice].sort_values("forecast_date")
            row = _nearest_row(mdf[mdf["is_backtest"] == False], target_date)

            st.markdown(f"#### {fc_model_choice} — prediction {horizon_days} days ahead")
            if row is not None:
                m1, m2, m3 = st.columns(3)
                m1.metric("Low", f"{row['prediction_lower']:.0f} bbl/d")
                m2.metric("Med", f"{row['predicted_oil']:.0f} bbl/d")
                m3.metric("High", f"{row['prediction_upper']:.0f} bbl/d")
                st.caption(f"For {row['forecast_date'].date()}")
            else:
                st.info("No forecast row near that horizon for this model/well.")

            fig = go.Figure()
            if len(actual_df):
                fig.add_trace(go.Scatter(x=actual_df["date"], y=actual_df["oil"], mode="lines",
                                          name="Actual oil", line=dict(color="#1C7293", width=2)))
            fc_part = mdf[mdf["is_backtest"] == False]
            plot_df = mdf.sort_values("forecast_date")  # backtest + future, for chart continuity
            if len(plot_df):
                fig.add_trace(go.Scatter(x=plot_df["forecast_date"], y=plot_df["prediction_upper"],
                                          mode="lines", line=dict(width=0),
                                          hoverinfo="skip", showlegend=False))
                fig.add_trace(go.Scatter(x=plot_df["forecast_date"], y=plot_df["prediction_lower"],
                                          mode="lines", line=dict(width=0), fill="tonexty",
                                          fillcolor="rgba(242,165,65,0.25)", name="Low–High range"))
                fig.add_trace(go.Scatter(x=plot_df["forecast_date"], y=plot_df["predicted_oil"],
                                          mode="lines+markers", name="Med (predicted)",
                                          line=dict(color="#F2A541", width=2, dash="dash"),
                                          marker=dict(size=4)))
            if last_real_date is not None:
                fig.add_vline(x=last_real_date, line_width=1, line_dash="dot", line_color="#5C7080")
                fig.add_annotation(x=last_real_date, yref="paper", y=1.02, showarrow=False,
                                    text="real data ends / forecast starts", font=dict(size=11, color="#5C7080"))
            fig.update_layout(height=420, xaxis_title="Date", yaxis_title="Oil (bbl/d)",
                              legend=dict(orientation="h", yanchor="bottom", y=1.06),
                              hovermode="x unified", margin=dict(t=60))
            st.plotly_chart(fig, width='stretch')

            if len(actual_df) == 0:
                st.caption("⚠ No actuals plotted for this well — check the well filter in the sidebar.")

            with st.expander("Full future forecast table (Low / Med / High)"):
                table = fc_part[["forecast_date", "prediction_lower", "predicted_oil",
                                  "prediction_upper"]].copy()
                table.columns = ["Date", "Low (bbl/d)", "Med (bbl/d)", "High (bbl/d)"]
                table["Date"] = table["Date"].dt.date
                st.dataframe(table.round(1), width='stretch', hide_index=True)

# ==========================================================================
# TAB 4 — Well Performance
# ==========================================================================
with tab_perf:
    st.subheader("Well Performance Ranking")
    if f_prod_all.empty:
        st.info("No production data for the current filter selection.")
    else:
        perf = f_prod_all.groupby("well_id").agg(
            total_oil=("oil", "sum"),
            avg_oil=("oil", "mean"),
            avg_watercut=("watercut", "mean") if "watercut" in f_prod_all.columns else ("oil", "size"),
        ).reset_index().sort_values("total_oil", ascending=False)

        fig = px.bar(perf, x="total_oil", y="well_id", orientation="h",
                     color="avg_watercut" if "avg_watercut" in perf.columns else None,
                     color_continuous_scale="Tealrose")
        fig.update_layout(height=max(300, 28 * len(perf)), yaxis_title="", xaxis_title="Total oil (period, bbl)")
        st.plotly_chart(fig, width='stretch')

        st.markdown("**Decline curve — single well**")
        well_pick = st.selectbox("Well", perf["well_id"].tolist())
        wdf = f_prod_all[f_prod_all["well_id"] == well_pick].sort_values("date")
        fig2 = px.line(wdf, x="date", y="oil", markers=True)
        fig2.update_layout(height=320)
        st.plotly_chart(fig2, width='stretch')
        st.dataframe(perf, width='stretch', hide_index=True)

# ==========================================================================
# TAB 5 — Pressure / SCADA
# ==========================================================================
with tab_pressure:
    st.subheader("Pressure & Temperature Trends")
    st.caption(f"Source: {sensors_src} — real DAILY-AVERAGE downhole gauge pressure/temperature "
               "(falls back to wellhead WHP/WHT where the downhole gauge reading is missing), "
               "reshaped from the same real Volve production data. This is NOT continuous "
               "SCADA telemetry — the source only reports one value per well per day.")
    if sensors is None or sensors.empty:
        st.info("No pressure/temperature data available.")
    else:
        scada_wells = sorted(sensors["well_id"].unique())
        pick_wells = st.multiselect("Wells", scada_wells, default=scada_wells[:3])
        metric = st.selectbox("Metric", ["pressure_psi", "temp_c", "flowrate_bph"],
                               format_func=lambda m: {
                                   "pressure_psi": "Pressure (psi)", "temp_c": "Temperature (°C)",
                                   "flowrate_bph": "Flow rate (bbl/hr, derived)"}[m])
        sdf = sensors[sensors["well_id"].isin(pick_wells)] if pick_wells else sensors
        if date_range and len(date_range) == 2:
            sdf = sdf[(sdf["timestamp"] >= pd.Timestamp(date_range[0])) &
                      (sdf["timestamp"] <= pd.Timestamp(date_range[1]) + pd.Timedelta(days=1))]
        fig = px.line(sdf, x="timestamp", y=metric, color="well_id")
        fig.update_layout(height=440)
        st.plotly_chart(fig, width='stretch')
        c1, c2, c3 = st.columns(3)
        c1.metric("Avg pressure", f"{sdf['pressure_psi'].mean():,.0f} psi" if len(sdf) else "N/A")
        c2.metric("Avg temp", f"{sdf['temp_c'].mean():,.1f} °C" if len(sdf) else "N/A")
        c3.metric("Avg flow rate", f"{sdf['flowrate_bph'].mean():,.0f} bbl/hr" if len(sdf) else "N/A")

# ==========================================================================
# TAB 6 — Map (well locations)
# ==========================================================================
with tab_map:
    st.subheader("Well Location Map")
    st.caption("Field center (58.4443°N, 1.8909°E) is Volve's real, public NPD location. "
               "Per-well positions are synthetic offsets around that center — no per-well "
               "surface coordinates exist anywhere in the supplied dataset.")
    geo_wells = wells_master.dropna(subset=["latitude", "longitude"]) if "latitude" in wells_master.columns else pd.DataFrame()
    missing_geo = wells_master[wells_master["latitude"].isna()] if "latitude" in wells_master.columns else pd.DataFrame()

    if geo_wells.empty:
        st.info("No wells with coordinates available.")
    else:
        latest_by_well = f_prod_all.sort_values("date").groupby("well_id").last().reset_index() if not f_prod_all.empty else pd.DataFrame()
        plot_wells = geo_wells.merge(latest_by_well[["well_id", "oil"]], on="well_id", how="left") if len(latest_by_well) else geo_wells
        has_size = "oil" in plot_wells.columns and plot_wells["oil"].notna().any()
        if has_size:
            # The 3 logged-only wellbores (15/9-19 A/BT2/SR) have no production
            # rows at all — real, not a filter artifact — so they'd otherwise
            # be dropped from a size-scaled map entirely.
            plot_wells = plot_wells.copy()
            plot_wells["oil"] = plot_wells["oil"].fillna(plot_wells["oil"].median() * 0.1 if plot_wells["oil"].notna().any() else 1)
        fig = px.scatter_map(
            plot_wells, lat="latitude", lon="longitude", color="well_category" if "well_category" in plot_wells.columns else "field",
            size="oil" if has_size else None,
            hover_name="well_id", hover_data=["field", "status"], zoom=11, height=560,
        )
        fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fig, width='stretch')

    if len(missing_geo):
        st.warning(f"⚠ {len(missing_geo)} wells have no coordinates and are not shown: "
                   f"{', '.join(missing_geo['well_id'].tolist())}.")

# ==========================================================================
# TAB 7 — Production vs Pressure analysis
# ==========================================================================
with tab_analysis:
    st.subheader("Production vs Pressure Analysis")
    st.caption("Joins daily production against the real daily downhole/wellhead pressure "
               "readings for the same well/day. Since both now come from the same real Volve "
               "source, every producing well has full date overlap — unlike the old synthetic "
               "setup, where three unrelated well-ID schemes rarely matched at all.")
    common_wells = sorted(set(prod_n.get("well_id", pd.Series(dtype=str))) & set(sensors.get("well_id", pd.Series(dtype=str))))
    if not common_wells:
        st.warning("No wells have BOTH production and pressure data, so there's nothing to join.")
    else:
        awell = st.selectbox("Well", common_wells)
        pdf = prod_n[prod_n["well_id"] == awell][["date", "oil"]].copy()
        sdf2 = sensors[sensors["well_id"] == awell].copy()
        sdf2["date"] = sdf2["timestamp"].dt.floor("D")
        sdaily = sdf2.groupby("date").agg(pressure_psi=("pressure_psi", "mean"),
                                           temp_c=("temp_c", "mean"),
                                           flowrate_bph=("flowrate_bph", "mean")).reset_index()
        merged = pdf.merge(sdaily, on="date", how="inner")

        if merged.empty:
            st.info("No overlapping dates between production and pressure readings for this well.")
        else:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=merged["date"], y=merged["oil"], name="Oil (bbl)",
                                      line=dict(color="#1C7293"), yaxis="y1"))
            fig.add_trace(go.Scatter(x=merged["date"], y=merged["pressure_psi"], name="Pressure (psi)",
                                      line=dict(color="#F2A541"), yaxis="y2"))
            fig.update_layout(
                height=420,
                yaxis=dict(title="Oil (bbl)"),
                yaxis2=dict(title="Pressure (psi)", overlaying="y", side="right"),
                legend=dict(orientation="h"),
            )
            st.plotly_chart(fig, width='stretch')

            st.markdown("**Correlation: pressure vs oil rate**")
            fig2 = px.scatter(merged, x="pressure_psi", y="oil", trendline="ols")
            st.plotly_chart(fig2, width='stretch')
            corr = merged["pressure_psi"].corr(merged["oil"])
            st.metric("Correlation coefficient (r)", f"{corr:.2f}" if pd.notna(corr) else "N/A")

# ==========================================================================
# TAB 8 — LAS Log Viewer
# ==========================================================================
with tab_las:
    st.subheader("Multi-Track Petrophysical Log Viewer")
    st.caption("Upload any LAS 2.0 file, or use one of the bundled real Volve CPI logs "
               "(well 15/9-19 and its sidetracks A/BT2/SR — VSH, PHIF, SW, KLOGH).")

    VOLVE_LAS_SAMPLES = {
        "15/9-19 A (real)": da.VOLVE_DIR / "LAS" / "15_9-19_A_CPI.las",
        "15/9-19 BT2 (real)": da.VOLVE_DIR / "LAS" / "15_9-19_BT2_CPI.las",
        "15/9-19 SR (real)": da.VOLVE_DIR / "LAS" / "15_9-19_SR_CPI.las",
    }
    sample_choice = st.selectbox("Sample well", list(VOLVE_LAS_SAMPLES.keys()))
    las_upload = st.file_uploader("Or upload your own LAS file", type=["las"], key="las_uploader")
    try:
        if las_upload is not None:
            las, log_df, well_name = da.load_las_file(las_upload)
        else:
            las, log_df, well_name = da.load_las_file(VOLVE_LAS_SAMPLES[sample_choice])
    except Exception as e:
        st.error(f"Could not read LAS file: {e}")
        las, log_df, well_name = None, pd.DataFrame(), None

    if las is not None:
        depth_col = log_df.columns[0]
        available = [c.mnemonic for c in las.curves[1:]]
        well_key = normalize_volve_well_name(well_name)

        m1, m2, m3 = st.columns(3)
        m1.metric("Well", well_name)
        m2.metric("Depth range", f"{log_df[depth_col].min():.0f} – {log_df[depth_col].max():.0f} ft")
        m3.metric("Curves", str(len(available)))

        import matplotlib.pyplot as plt
        plt.style.use("dark_background")

        # The real Volve CPI logs carry VSH/PHIF/SW/KLOGH consistently across
        # all 3 sidetracks — a different curve set than a generic synthetic
        # LAS (GR/RHOB/NPHI/RES_DEEP), so track selection is dynamic based on
        # what the loaded file actually has, rather than 3 hardcoded curves.
        is_volve_cpi = {"VSH", "PHIF", "SW"}.issubset(set(available))

        if is_volve_cpi:
            n_tracks = 3
            fig, axes = plt.subplots(1, n_tracks, figsize=(9, 10), sharey=True)
            depth = log_df[depth_col]

            ax = axes[0]
            ax.plot(log_df["VSH"], depth, color="#2ECC71", lw=0.9)
            ax.fill_betweenx(depth, log_df["VSH"], 0, color="#8B7355", alpha=0.3)
            ax.set_xlabel("VSH (v/v, shale volume)"); ax.set_title("VSH"); ax.invert_yaxis()
            ax.set_ylabel("Depth (ft)"); ax.grid(alpha=0.25); ax.set_xlim(0, 1)

            ax = axes[1]
            ax.plot(log_df["PHIF"], depth, color="#3498DB", lw=0.9)
            ax.set_xlabel("PHIF (v/v)", color="#3498DB"); ax.set_xlim(0.4, 0)
            if "SW" in log_df.columns:
                ax2 = ax.twiny()
                ax2.plot(log_df["SW"], depth, color="#E74C3C", lw=0.9)
                ax2.set_xlim(0, 1)
                ax2.set_xlabel("SW (v/v, water sat.)", color="#E74C3C")
            ax.set_title("Porosity / Sw"); ax.grid(alpha=0.25)

            ax = axes[2]
            if "KLOGH" in log_df.columns:
                k = log_df["KLOGH"].clip(lower=0.01)
                ax.semilogx(k, depth, color="#F5A623", lw=0.9)
            ax.set_xlabel("KLOGH (mD, log-derived perm.)"); ax.set_title("Permeability")
            ax.grid(alpha=0.25, which="both")
        else:
            # Fallback layout for a non-Volve / generic LAS upload.
            n_tracks = 3
            fig, axes = plt.subplots(1, n_tracks, figsize=(9, 10), sharey=True)
            depth = log_df[depth_col]

            ax = axes[0]
            if "GR" in available:
                ax.plot(log_df["GR"], depth, color="#2ECC71", lw=0.9)
                ax.fill_betweenx(depth, log_df["GR"], 75, where=(log_df["GR"] < 75), color="#F5D76E", alpha=0.35)
            ax.set_xlabel("GR (gAPI)"); ax.set_title("GR"); ax.invert_yaxis()
            ax.set_ylabel("Depth"); ax.grid(alpha=0.25)

            ax = axes[1]
            if "RHOB" in available:
                ax.plot(log_df["RHOB"], depth, color="#E74C3C", lw=0.9)
                ax.set_xlim(1.95, 2.95)
            ax.set_xlabel("RHOB (g/cc)", color="#E74C3C")
            if "NPHI" in available:
                ax2 = ax.twiny()
                ax2.plot(log_df["NPHI"], depth, color="#3498DB", lw=0.9)
                ax2.set_xlim(0.45, -0.15)
                ax2.set_xlabel("NPHI (v/v)", color="#3498DB")
            ax.set_title("RHOB / NPHI"); ax.grid(alpha=0.25)

            ax = axes[2]
            if "RES_DEEP" in available:
                ax.semilogx(log_df["RES_DEEP"].clip(lower=0.1), depth, color="#F5A623", lw=0.9)
            ax.set_xlabel("RES_DEEP (ohm-m)"); ax.set_title("Resistivity"); ax.grid(alpha=0.25, which="both")

        plt.tight_layout()
        st.pyplot(fig, width='content')

        with st.expander("What am I looking at?"):
            if is_volve_cpi:
                st.markdown(
                    "- **VSH track:** shale volume fraction from the operator's composite "
                    "petrophysical interpretation (CPI) — shaded portion.\n"
                    "- **Porosity/Sw track:** effective porosity (PHIF, blue) vs water "
                    "saturation (SW, red, same 0-1 scale).\n"
                    "- **Permeability track:** KLOGH — log-derived horizontal permeability "
                    "(mD), log scale.\n\n"
                    "These are real, operator-interpreted curves from Equinor's public Volve "
                    "dataset — not synthetic and not ML-predicted."
                )
            else:
                st.markdown(
                    "- **GR track:** low gamma ray = clean sand (shaded), high = shale.\n"
                    "- **RHOB/NPHI track:** density (red) vs neutron porosity (blue, reversed scale) — "
                    "crossover can indicate gas.\n"
                    "- **Resistivity track:** high resistivity can indicate hydrocarbons; low resistivity "
                    "usually means water-bearing rock.\n\n"
                    "Raw LAS text → `lasio` → structured DataFrame → analysis-ready plot."
                )

        if lithofacies is not None and len(lithofacies) and well_key in lithofacies.get("well_id", pd.Series()).unique():
            st.markdown("**Lithofacies for this well** (derived from real CPI SAND_FLAG/"
                        "CARB_FLAG/COAL_FLAG interpretation — not an ML prediction)")
            lf = lithofacies[lithofacies["well_id"] == well_key].sort_values(
                "depth_ft" if "depth_ft" in lithofacies.columns else "DEPT")
            depth_lf = lf["depth_ft"] if "depth_ft" in lf.columns else lf["DEPT"]
            facies_col = "lithofacies" if "lithofacies" in lf.columns else "Lithofacies"
            fig_lf = px.scatter(lf, x=[0]*len(lf), y=depth_lf, color=facies_col, height=500)
            fig_lf.update_yaxes(autorange="reversed", title="Depth (ft)")
            fig_lf.update_xaxes(visible=False)
            fig_lf.update_traces(marker=dict(size=6, symbol="square"))
            st.plotly_chart(fig_lf, width='stretch')
        elif not is_volve_cpi:
            st.caption("⚠ No lithofacies available for this well — lithofacies is only derived "
                       "for the real Volve CPI logs (15/9-19 A/BT2/SR).")

        st.dataframe(log_df.head(30), width='stretch')

# ==========================================================================
# TAB 9 — DLIS Viewer (new — real raw wireline/MWD/mud-log data)
# ==========================================================================
with tab_dlis:
    st.subheader("DLIS Raw Log Viewer")
    st.caption("Real raw wireline/MWD/mud-log data in DLIS format — some files are for logged "
               "well 15/9-19 (same well as the LAS tab), others are cased-hole perforation/CCL "
               "and mud-log runs for real producing well 15/9-F-15 D. No DLIS viewer existed "
               "before the Volve data swap; this is new.")

    with st.spinner("Cataloging DLIS files..."):
        try:
            dlis_catalog = da.load_dlis_catalog()
        except Exception as e:
            dlis_catalog = pd.DataFrame()
            st.error(f"Could not catalog DLIS files: {e}")

    if dlis_catalog.empty:
        st.info("No DLIS files found under 'Volove Data North Sea/DLIS/'.")
    else:
        ok = dlis_catalog[dlis_catalog["error"].isna()]
        bad = dlis_catalog[dlis_catalog["error"].notna()]

        well_pick = st.selectbox("Well", ["(all)"] + sorted(ok["well_id"].dropna().unique().tolist()))
        view = ok if well_pick == "(all)" else ok[ok["well_id"] == well_pick]

        st.dataframe(view[["file", "well_id", "field", "frame", "n_channels", "channels_preview"]],
                     width='stretch', hide_index=True)

        if len(bad):
            with st.expander(f"⚠ {len(bad)} file(s)/frame(s) failed to parse"):
                st.dataframe(bad[["file", "error"]], width='stretch', hide_index=True)

        st.divider()
        st.markdown("**Plot channels from one file/frame**")
        if len(view):
            file_pick = st.selectbox("File", sorted(view["file"].unique()))
            frames_for_file = view[view["file"] == file_pick]
            frame_pick = st.selectbox("Frame", frames_for_file["frame"].dropna().unique().tolist())
            chan_preview = frames_for_file[frames_for_file["frame"] == frame_pick]["channels_preview"].iloc[0]
            all_chans = [c.strip().rstrip(".") for c in chan_preview.replace("...", "").split(",") if c.strip()]
            chan_pick = st.multiselect("Channels to plot (vs. the frame's index channel)",
                                        all_chans, default=all_chans[:3])

            if chan_pick and st.button("Load curves"):
                with st.spinner(f"Reading {file_pick} / {frame_pick}..."):
                    try:
                        cdf, index_name = da.load_dlis_curves(file_pick, frame_pick, chan_pick)
                    except Exception as e:
                        cdf, index_name = pd.DataFrame(), None
                        st.error(f"Could not read curves: {e}")

                if len(cdf) and index_name:
                    st.caption(f"{len(cdf):,} samples plotted against index channel **{index_name}** "
                               "(downsampled for display if the raw frame was longer).")
                    fig = go.Figure()
                    for c in chan_pick:
                        if c in cdf.columns and c != index_name:
                            fig.add_trace(go.Scatter(x=cdf[index_name], y=cdf[c], mode="lines", name=c))
                    fig.update_layout(height=440, xaxis_title=index_name, legend=dict(orientation="h"))
                    st.plotly_chart(fig, width='stretch')
                    st.dataframe(cdf.head(50), width='stretch')
                elif len(cdf) == 0:
                    st.warning("No data returned for the selected channels/frame.")
        else:
            st.info("No parseable files for this well.")

# ==========================================================================
# TAB 10 — Ask the Data (Ollama LLM, function-calling — never invents numbers)
# ==========================================================================
with tab_llm:
    st.subheader("Ask the Data")
    st.caption("Every number in an answer comes from a real query on the pipeline data — "
               "the LLM only picks which query to run and phrases the result.")

    backend = st.radio("Answer engine", ["Rule-based (offline, no LLM)", "Ollama (local LLM)"], horizontal=True)
    ollama_model = st.text_input("Ollama model", "llama3", disabled=backend.startswith("Rule"))

    ALL_WELL_IDS = sorted(wells_master["well_id"].dropna().unique().tolist()) if len(wells_master) else []

    def _match_well(question: str):
        """Real Volve well IDs ('15/9-F-1 C', '15/9-19 A', ...) don't fit a
        tidy regex the way the old synthetic 'NZB-A01'-style IDs did, so this
        matches by checking whether any known well_id (or its no-space/
        no-punctuation form) appears in the question."""
        q = question.lower()
        q_compact = _re.sub(r"[^a-z0-9]", "", q)
        for wid in ALL_WELL_IDS:
            wid_l = wid.lower()
            if wid_l in q:
                return wid
            if _re.sub(r"[^a-z0-9]", "", wid_l) in q_compact:
                return wid
        return None

    def tool_total_oil(well: str = None) -> dict:
        d = f_prod_all if not well else f_prod_all[f_prod_all["well_id"] == well]
        if d.empty:
            return {"error": f"no data for well {well}"}
        return {"well": well or "ALL (filtered)", "total_oil": round(float(d["oil"].sum()), 0)}

    def tool_top_wells(n: int = 3) -> dict:
        top = f_prod_all.groupby("well_id")["oil"].sum().sort_values(ascending=False).head(int(n))
        return {"top_wells": {k: round(float(v), 0) for k, v in top.items()}}

    def tool_avg_watercut(well: str = None) -> dict:
        if "watercut" not in f_prod_all.columns:
            return {"error": "no watercut column in current selection"}
        d = f_prod_all if not well else f_prod_all[f_prod_all["well_id"] == well]
        if d.empty:
            return {"error": f"no data for well {well}"}
        return {"well": well or "ALL (filtered)", "avg_watercut": round(float(d["watercut"].mean()), 3)}

    def tool_avg_pressure(well: str = None) -> dict:
        d = sensors if not well else sensors[sensors["well_id"] == well]
        if d.empty:
            return {"error": f"no pressure data for well {well}"}
        return {"well": well or "ALL", "avg_pressure_psi": round(float(d["pressure_psi"].mean()), 1)}

    def tool_well_info(well: str) -> dict:
        row = wells_master[wells_master["well_id"] == well]
        if row.empty:
            return {"error": f"well {well} not found"}
        r = row.iloc[0]
        return {"well_id": r["well_id"], "field": r.get("field"), "status": r.get("status"),
                "latitude": r.get("latitude"), "longitude": r.get("longitude")}

    def tool_recent_events(well: str = None, n: int = 5) -> dict:
        if events.empty:
            return {"events": [], "note": "no real events/interventions log was supplied for Volve"}
        d = events if not well else events[events["well_id"] == well]
        d = d.sort_values("timestamp", ascending=False).head(int(n))
        return {"events": d[["timestamp", "well_id", "event_type", "severity"]].astype(str).to_dict("records")}

    TOOLS = {
        "total_oil": {"fn": tool_total_oil, "desc": "Total oil for a well (optional) or all filtered wells. Args: well"},
        "top_wells": {"fn": tool_top_wells, "desc": "Top N wells by cumulative oil. Args: n (default 3)"},
        "avg_watercut": {"fn": tool_avg_watercut, "desc": "Average watercut. Args: well (optional)"},
        "avg_pressure": {"fn": tool_avg_pressure, "desc": "Average pressure (real daily data). Args: well (optional)"},
        "well_info": {"fn": tool_well_info, "desc": "Field, status, coordinates for one well. Args: well (required)"},
        "recent_events": {"fn": tool_recent_events, "desc": "Recent operational events. Args: well (optional), n (default 5)"},
    }

    def route_rules(question: str):
        q = question.lower()
        well = _match_well(question)
        if "event" in q or "alarm" in q or "workover" in q:
            return "recent_events", {"well": well}
        if "pressure" in q:
            return "avg_pressure", {"well": well}
        if "watercut" in q or "water cut" in q:
            return "avg_watercut", {"well": well}
        if any(k in q for k in ["top", "best", "highest", "rank"]):
            n_match = _re.search(r"top\s*(\d+)", q)
            return "top_wells", {"n": int(n_match.group(1)) if n_match else 3}
        if "info" in q or "where is" in q or "location" in q or "field" in q:
            return "well_info", {"well": well or (ALL_WELL_IDS[0] if ALL_WELL_IDS else None)}
        return "total_oil", {"well": well}

    def route_ollama(question: str):
        import requests
        tool_list = "\n".join(f"- {k}: {v['desc']}" for k, v in TOOLS.items())
        system = ("You route oilfield data questions to ONE tool. Tools:\n" + tool_list +
                  "\nReply with ONLY JSON: {\"tool\": \"<name>\", \"args\": {...}}")
        r = requests.post(f"{da.get_ollama_url()}/api/chat", json={
            "model": ollama_model, "stream": False, "format": "json",
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": question}],
        }, timeout=60)
        r.raise_for_status()
        choice = json.loads(r.json()["message"]["content"])
        tool, args = choice.get("tool", "total_oil"), choice.get("args", {}) or {}
        return (tool, args) if tool in TOOLS else ("total_oil", {})

    def phrase_ollama(question: str, tool: str, result: dict) -> str:
        import requests
        r = requests.post(f"{da.get_ollama_url()}/api/chat", json={
            "model": ollama_model, "stream": False,
            "messages": [{"role": "system", "content":
                          "Answer in 1-3 friendly sentences using ONLY the numbers in this JSON. "
                          f"Never invent a number.\nTool: {tool}\nResult: {json.dumps(result, default=str)}"},
                         {"role": "user", "content": question}],
        }, timeout=60)
        r.raise_for_status()
        return r.json()["message"]["content"]

    def phrase_rules(tool: str, result: dict) -> str:
        if "error" in result:
            return f"Sorry — {result['error']}."
        if tool == "total_oil":
            return f"Total oil for **{result['well']}**: **{result['total_oil']:,.0f} bbl**."
        if tool == "top_wells":
            return "Top wells:\n\n" + "\n".join(f"{i+1}. **{w}** — {v:,.0f} bbl"
                                                  for i, (w, v) in enumerate(result["top_wells"].items()))
        if tool == "avg_watercut":
            return f"Average watercut for **{result['well']}**: **{result['avg_watercut']:.1%}**."
        if tool == "avg_pressure":
            return f"Average pressure for **{result['well']}**: **{result['avg_pressure_psi']:,.1f} psi**."
        if tool == "well_info":
            return (f"**{result['well_id']}** — field: {result['field']}, status: {result['status']}, "
                    f"location: ({result['latitude']}, {result['longitude']}).")
        if tool == "recent_events":
            if not result["events"]:
                return result.get("note", "No matching events found.")
            lines = [f"- {e['timestamp']} · **{e['well_id']}** · {e['event_type']} ({e['severity']})"
                     for e in result["events"]]
            return "Recent events:\n\n" + "\n".join(lines)
        return json.dumps(result, default=str)

    if "chat" not in st.session_state:
        st.session_state.chat = []
    for role, msg in st.session_state.chat:
        st.chat_message(role).markdown(msg)

    question = st.chat_input("Try: 'top 5 wells' · 'watercut for 15/9-F-12' · 'pressure for 15/9-F-14'")
    if question:
        st.chat_message("user").markdown(question)
        st.session_state.chat.append(("user", question))
        try:
            tool, args = route_ollama(question) if backend.startswith("Ollama") else route_rules(question)
            result = TOOLS[tool]["fn"](**args)
            answer = phrase_ollama(question, tool, result) if backend.startswith("Ollama") else phrase_rules(tool, result)
            answer += f"\n\n`tool: {tool}({args})`"
        except Exception as e:
            answer = (f"Backend error: {e}\n\nFor Ollama, make sure `ollama serve` is running and "
                      f"the model is pulled (`ollama pull {ollama_model}`). The rule-based engine "
                      f"always works offline.")
        st.chat_message("assistant").markdown(answer)
        st.session_state.chat.append(("assistant", answer))

# ==========================================================================
# TAB 11 — Geospatial Analysis
# ==========================================================================
with tab_geo:
    st.subheader("Geospatial Analysis")
    st.caption("Real Volve field center + synthetic per-well offsets (see the Map tab caption). "
               "All 7 production wells and the Mærsk Inspirer platform sit on one real subsea "
               "template — there's no real multi-pad grouping in this dataset, unlike the old "
               "synthetic setup's fictional 'real pads vs KMeans' comparison.")

    loc, loc_src = da.load_well_locations_geo()
    fsum, fsum_src = da.load_field_geo_summary()
    st.caption(f"Source: {loc_src} — {len(loc)} wells")

    if len(fsum):
        cols = st.columns(len(fsum))
        for c, (_, row) in zip(cols, fsum.iterrows()):
            c.metric(row["field"], f"{int(row['wells'])} wells",
                      f"{row['producers']} producers / {row['injectors']} injectors")

    fig = go.Figure()
    fig.add_trace(go.Scattermap(
        lat=loc["latitude"], lon=loc["longitude"], mode="markers+text",
        text=loc["well_id"], name="Wells",
        marker=dict(size=12, color=(loc["status"] == "Injector").map({True: "#3498DB", False: "#F2A541"})),
    ))
    fig.update_layout(map=dict(zoom=11, center=dict(lat=loc["latitude"].mean(), lon=loc["longitude"].mean())),
                      height=560, margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig, width='stretch')

    st.markdown("**Cumulative oil by well**")
    if len(f_prod_all):
        cum = f_prod_all.groupby("well_id")["oil"].sum().reset_index().rename(columns={"oil": "total_oil_bbl"})
        summary = loc.merge(cum, on="well_id", how="left")
        st.dataframe(summary[["well_id", "status", "total_oil_bbl"]].sort_values(
            "total_oil_bbl", ascending=False), width='stretch', hide_index=True)

    with st.expander("Propose a hypothetical subsea manifold grouping (KMeans, illustrative only)"):
        st.caption("There is no real pad/manifold grouping in this dataset — Volve's 7 wells "
                   "all tie back to one subsea template feeding the Mærsk Inspirer. This is a "
                   "methodology demo only, run on synthetic per-well offsets, so the groupings "
                   "it proposes are not physically meaningful.")
        producers_only = loc[loc["well_id"].isin(
            wells_master[wells_master["well_category"] == "production"]["well_id"])]
        if len(producers_only) >= 3:
            n_clusters = st.slider("Number of hypothetical groups (KMeans clusters)", 2,
                                    min(4, len(producers_only)), 2)
            from sklearn.cluster import KMeans
            coords = producers_only[["latitude", "longitude"]].values
            km = KMeans(n_clusters=n_clusters, n_init=10, random_state=42).fit(coords)
            demo = producers_only.copy()
            demo["group"] = [f"Group {c+1}" for c in km.labels_]
            fig2 = px.scatter(demo, x="longitude", y="latitude", color="group", text="well_id", height=420)
            fig2.update_traces(textposition="top center", marker=dict(size=14))
            st.plotly_chart(fig2, width='stretch')

# ==========================================================================
# TAB 12 — Data Explorer (upload / browse any CSV or LAS)
# ==========================================================================
with tab_explorer:
    st.subheader("Data Explorer")
    st.caption("Browse any CSV or LAS file — from this project or your own — outside the fixed tabs above.")

    explore_type = st.radio("File type", ["CSV", "LAS"], horizontal=True)

    if explore_type == "CSV":
        bundled = {
            "wells_master_unified.csv (real)": da.INTEGRATION_DIR / "output" / "wells_master_unified.csv",
            "daily_production.csv (real)": da.INTEGRATION_DIR / "daily_production.csv",
            "monthly_production.csv (real)": da.INTEGRATION_DIR / "monthly_production.csv",
            "sensors.csv (real, daily)": da.INTEGRATION_DIR / "sensors.csv",
            "well_locations.csv (real center + synthetic offsets)": da.INTEGRATION_DIR / "well_locations.csv",
            "data_quality_log.csv (real findings)": da.INTEGRATION_DIR / "data_quality_log.csv",
            "wellbores.csv (real, LAS-derived)": da.INTEGRATION_DIR / "wellbores.csv",
            "lithofacies_labeled_log.csv (real CPI flags)": da.ML_DIR / "output" / "lithofacies_labeled_log.csv",
            "events.csv (empty — no real source)": da.INTEGRATION_DIR / "events.csv",
            "pvt.csv (empty — no real source)": da.INTEGRATION_DIR / "pvt.csv",
        }
        choice = st.selectbox("Use a bundled file, or upload your own below", ["(upload my own)"] + list(bundled.keys()))
        up = st.file_uploader("Upload CSV", type=["csv"])
        if up is not None:
            edf = pd.read_csv(up)
        elif choice != "(upload my own)" and bundled[choice].exists():
            edf = pd.read_csv(bundled[choice])
        else:
            edf = pd.DataFrame()

        if len(edf):
            st.write(f"{edf.shape[0]:,} rows × {edf.shape[1]} columns")
            st.dataframe(edf, width='stretch')
            num_cols = edf.select_dtypes(include=np.number).columns.tolist()
            if len(num_cols) >= 1:
                c1, c2 = st.columns(2)
                with c1:
                    y_col = st.selectbox("Y", num_cols)
                with c2:
                    x_col = st.selectbox("X", edf.columns.tolist())
                st.plotly_chart(px.line(edf, x=x_col, y=y_col), width='stretch')
        else:
            st.info("Choose a bundled file or upload a CSV to explore it. (events.csv/pvt.csv are "
                    "genuinely empty — no real source was supplied for Volve in this dataset.)")

    else:  # LAS
        up_las = st.file_uploader("Upload LAS file", type=["las"], key="explorer_las")
        if up_las is not None:
            try:
                _, ldf, wname = da.load_las_file(up_las)
                st.write(f"Well: **{wname}** — {ldf.shape[0]:,} depth samples, {ldf.shape[1]} curves")
                st.dataframe(ldf, width='stretch')
            except Exception as e:
                st.error(f"Could not parse LAS file: {e}")
        else:
            st.info("Upload a LAS file, or use the bundled real Volve logs in the LAS Viewer tab.")

# ==========================================================================
# TAB 13 — Model Comparison (Random Forest, XGBoost, Arps, ARIMA, RNN, LSTM)
# ==========================================================================
with tab_compare:
    st.subheader("Six-Model Oil Forecast Comparison")
    st.caption(
        "Random Forest, XGBoost, Arps decline, ARIMA, RNN and LSTM — all trained/fit on the "
        "SAME real Volve production, backtested the SAME way: the last 60 real days per well "
        "held out and scored against real actuals (MAE/RMSE/MAPE/R²), then a genuine 90-day "
        "forecast beyond the real data. See ml/model_utils.py for the shared methodology, and "
        "each ml/*.py module docstring for what's model-specific. Run ml/random_forest.py, "
        "ml/xgboost_model.py, ml/arps_decline.py, ml/arima_model.py, ml/rnn_forecast.py and "
        "ml/lstm_forecast.py (or trigger the forecasting DAG) to (re)generate these results."
    )

    if model_forecasts is None or model_forecasts.empty:
        st.warning("No six-model forecast data yet — run the 6 model scripts under `ml/` first "
                   "(or trigger `oilfield_forecasting_pipeline` in Airflow).")
    else:
        cmp_wells = sorted(model_forecasts["well_id"].dropna().unique())
        cmp_well = st.selectbox("Well", cmp_wells, key="cmp_well")

        # ------------------------------------------------------------
        # Trend + forecast chart — actuals + all 6 models overlaid
        # ------------------------------------------------------------
        st.markdown("#### Oil trend — actual vs. all 6 models (backtest + future forecast)")
        actual_w = (f_prod[f_prod["well_id"] == cmp_well].sort_values("date")
                    if "well_id" in f_prod.columns else pd.DataFrame())
        mf_well = model_forecasts[model_forecasts["well_id"] == cmp_well]

        fig_cmp = go.Figure()
        if len(actual_w):
            fig_cmp.add_trace(go.Scatter(x=actual_w["date"], y=actual_w["oil"], mode="lines",
                                          name="Actual oil", line=dict(color="#1C1C1C", width=2)))
        for model_name, color in MODEL_COLORS.items():
            mdf = mf_well[mf_well["model_name"] == model_name].sort_values("forecast_date")
            if mdf.empty:
                continue
            bt = mdf[mdf["is_backtest"] == True]
            fc = mdf[mdf["is_backtest"] == False]
            if len(bt):
                fig_cmp.add_trace(go.Scatter(
                    x=bt["forecast_date"], y=bt["predicted_oil"], mode="lines",
                    name=f"{model_name} (backtest)", line=dict(color=color, width=1.5, dash="dot"),
                    legendgroup=model_name))
            if len(fc):
                fig_cmp.add_trace(go.Scatter(
                    x=fc["forecast_date"], y=fc["predicted_oil"], mode="lines",
                    name=f"{model_name} (forecast)", line=dict(color=color, width=2, dash="dash"),
                    legendgroup=model_name))
        if len(actual_w):
            split_x = actual_w["date"].max()
            fig_cmp.add_vline(x=split_x, line_width=1, line_dash="dot", line_color="#5C7080")
            fig_cmp.add_annotation(x=split_x, yref="paper", y=1.02, showarrow=False,
                                    text="real data ends / forecast starts",
                                    font=dict(size=11, color="#5C7080"))
        fig_cmp.update_layout(height=480, xaxis_title="Date", yaxis_title="Oil (bbl/d)",
                               legend=dict(orientation="h", yanchor="bottom", y=1.08, font=dict(size=10)),
                               hovermode="x unified", margin=dict(t=70))
        st.plotly_chart(fig_cmp, width='stretch')
        st.caption("Dotted lines (within the real-data range) are each model's 60-day BACKTEST — "
                   "predictions for real dates that already happened, scored against real actuals. "
                   "Dashed lines beyond the vertical marker are the genuine FUTURE forecast, with "
                   "no real actuals to compare against yet.")

        # ------------------------------------------------------------
        # Comparison metrics — bar charts
        # ------------------------------------------------------------
        st.markdown("#### Model comparison — real 60-day backtest accuracy")
        if model_comparison_summary is not None and not model_comparison_summary.empty:
            c1, c2 = st.columns(2)
            with c1:
                fig_rmse = px.bar(model_comparison_summary.sort_values("rmse_mean"),
                                   x="model_name", y="rmse_mean", color="model_name",
                                   color_discrete_map=MODEL_COLORS,
                                   title="Mean RMSE across all backtested wells (lower = better)")
                fig_rmse.update_layout(showlegend=False, height=340)
                st.plotly_chart(fig_rmse, width='stretch')
            with c2:
                fig_mape = px.bar(model_comparison_summary.sort_values("mape_mean"),
                                   x="model_name", y="mape_mean", color="model_name",
                                   color_discrete_map=MODEL_COLORS,
                                   title="Mean MAPE % across all backtested wells (lower = better)")
                fig_mape.update_layout(showlegend=False, height=340)
                st.plotly_chart(fig_mape, width='stretch')

            best = model_comparison_summary.sort_values("overall_rank").iloc[0]
            st.success(f"Best model by mean backtest RMSE across all wells: **{best['model_name']}** "
                       f"(RMSE={best['rmse_mean']:.1f}, MAPE={best['mape_mean']:.1f}%)")
            st.dataframe(model_comparison_summary, width='stretch', hide_index=True)
        else:
            st.info("Comparison summary not generated yet — run ml/compare_models.py's "
                    "run_six_model_comparison() after training the 6 models.")

        with st.expander("Per-well backtest metrics (all 6 models)"):
            if model_comparison is not None and not model_comparison.empty:
                st.dataframe(model_comparison[model_comparison["well_id"] == cmp_well]
                             .sort_values("rmse_rank_in_well"), width='stretch', hide_index=True)
            else:
                st.info("Not generated yet.")

        # ------------------------------------------------------------
        # Learning curves — one panel per model family
        # ------------------------------------------------------------
        st.markdown("#### Learning curves")
        lc_tab_rf, lc_tab_dl, lc_tab_arima, lc_tab_arps = st.tabs(
            ["Random Forest / XGBoost", "RNN / LSTM", "ARIMA (order selection)", "Arps (fit diagnostics)"])

        with lc_tab_rf:
            if tree_learning_curves is not None and not tree_learning_curves.empty:
                fig_lc = go.Figure()
                for m in tree_learning_curves["model_name"].unique():
                    sub = tree_learning_curves[tree_learning_curves["model_name"] == m].sort_values("train_size")
                    color = MODEL_COLORS.get(m, "#888")
                    fig_lc.add_trace(go.Scatter(x=sub["train_size"], y=sub["train_rmse_mean"],
                                                 mode="lines+markers", name=f"{m} train RMSE",
                                                 line=dict(color=color, dash="dot")))
                    fig_lc.add_trace(go.Scatter(x=sub["train_size"], y=sub["val_rmse_mean"],
                                                 mode="lines+markers", name=f"{m} validation RMSE",
                                                 line=dict(color=color)))
                fig_lc.update_layout(height=380, xaxis_title="Training set size (rows)", yaxis_title="RMSE",
                                      legend=dict(orientation="h", yanchor="bottom", y=1.05))
                st.plotly_chart(fig_lc, width='stretch')
                st.caption("Bias/variance diagnostic (sklearn `learning_curve`, 3-fold CV) on the "
                           "global row-level model, not the per-well recursive forecaster above — "
                           "shows whether more training data would help (train/val RMSE still "
                           "converging) or the model has plateaued.")
            else:
                st.info("Not generated yet — run random_forest.run_learning_curve() / "
                        "xgboost_model.run_learning_curve().")

        with lc_tab_dl:
            if dl_learning_curves is not None and not dl_learning_curves.empty:
                dl_well_options = sorted(dl_learning_curves["well_id"].dropna().unique())
                dl_well = st.selectbox(
                    "Well", dl_well_options,
                    index=dl_well_options.index(cmp_well) if cmp_well in dl_well_options else 0,
                    key="dl_lc_well")
                sub = dl_learning_curves[dl_learning_curves["well_id"] == dl_well]
                fig_dl = go.Figure()
                for m in sub["model_name"].unique():
                    s2 = sub[sub["model_name"] == m].sort_values("epoch")
                    color = MODEL_COLORS.get(m, "#888")
                    fig_dl.add_trace(go.Scatter(x=s2["epoch"], y=s2["loss"], mode="lines+markers",
                                                 name=f"{m} training loss", line=dict(color=color)))
                    if s2["val_loss"].notna().any():
                        fig_dl.add_trace(go.Scatter(x=s2["epoch"], y=s2["val_loss"], mode="lines+markers",
                                                     name=f"{m} validation loss",
                                                     line=dict(color=color, dash="dot")))
                fig_dl.update_layout(height=380, xaxis_title="Epoch", yaxis_title="MSE loss (scaled)",
                                      legend=dict(orientation="h", yanchor="bottom", y=1.05))
                st.plotly_chart(fig_dl, width='stretch')
                st.caption("Real per-epoch training/validation loss from the backtest training run "
                           "for the selected well (10 epochs, MinMax-scaled oil rate).")
            else:
                st.info("Not generated yet — run ml/rnn_forecast.py / "
                        "ml/lstm_forecast.py's run_lstm_backtest_and_learning_curve().")

        with lc_tab_arima:
            if arima_order_selection is not None and not arima_order_selection.empty:
                sub = arima_order_selection[arima_order_selection["well_id"] == cmp_well].copy()
                if len(sub):
                    sub["order"] = sub.apply(lambda r: f"({int(r['p'])},{int(r['d'])},{int(r['q'])})", axis=1)
                    sub = sub.sort_values("aic")
                    fig_arima = px.bar(sub, x="order", y="aic", title=f"AIC by (p,d,q) — {cmp_well}")
                    fig_arima.update_layout(height=360)
                    st.plotly_chart(fig_arima, width='stretch')
                    st.caption("ARIMA is fit in closed form (MLE), not trained iteratively — there's "
                               "no per-epoch loss curve. This is its closest analogue: every "
                               "candidate (p,d,q) order tried and its AIC; the lowest-AIC order "
                               "(leftmost bar) is the one actually used for this well's forecast.")
                else:
                    st.info(f"No order-selection data for {cmp_well}.")
            else:
                st.info("Not generated yet — run ml/arima_model.py.")

        with lc_tab_arps:
            if arps_fit_diagnostics is not None and not arps_fit_diagnostics.empty:
                st.dataframe(arps_fit_diagnostics, width='stretch', hide_index=True)
                note_text = (arps_fit_diagnostics["note"].iloc[0] if len(arps_fit_diagnostics) else
                             "Arps is a direct nonlinear curve fit — no iterative training, so no learning curve.")
                st.caption(note_text)
            else:
                st.info("Not generated yet — run ml/arps_decline.py.")

        # ------------------------------------------------------------
        # Arps b-exponent interactive tuner
        # ------------------------------------------------------------
        st.markdown("#### Arps decline-curve tuner")
        st.caption("Tune qi (initial rate), Di (initial decline) and b (hyperbolic exponent — "
                   "0=exponential, 1=harmonic) for the selected well and see the decline curve "
                   "redraw over real production history. Starting values are the real fitted "
                   "parameters from ml/arps_decline.py.")

        arps_row = (arps_params[arps_params["well_id"] == cmp_well]
                    if arps_params is not None and not arps_params.empty else pd.DataFrame())
        if arps_row.empty:
            st.info("No fitted Arps parameters for this well yet — run ml/arps_decline.py.")
        else:
            arps_row = arps_row.iloc[0]
            qi_fit = float(arps_row["qi_bpd"])
            di_fit = float(arps_row["Di_per_day"])
            b_fit = float(arps_row["b_exponent"])

            key_qi, key_di, key_b = f"arps_qi_{cmp_well}", f"arps_di_{cmp_well}", f"arps_b_{cmp_well}"
            if st.button("Reset sliders to fitted values", key=f"arps_reset_{cmp_well}"):
                st.session_state[key_qi] = qi_fit
                st.session_state[key_di] = di_fit
                st.session_state[key_b] = b_fit
            st.session_state.setdefault(key_qi, qi_fit)
            st.session_state.setdefault(key_di, di_fit)
            st.session_state.setdefault(key_b, b_fit)

            c1, c2, c3 = st.columns(3)
            with c1:
                st.slider("qi — initial rate (bbl/d)", min_value=0.0,
                          max_value=max(qi_fit * 2, 100.0), key=key_qi)
            with c2:
                st.slider("Di — initial decline rate (/day)", min_value=0.0, max_value=0.05,
                          step=0.0005, format="%.4f", key=key_di)
            with c3:
                st.slider("b — hyperbolic exponent", min_value=0.0, max_value=1.5, step=0.01, key=key_b)

            qi_val, di_val, b_val = (st.session_state[key_qi], st.session_state[key_di],
                                      st.session_state[key_b])

            well_hist = (f_prod[f_prod["well_id"] == cmp_well].sort_values("date")
                         if "well_id" in f_prod.columns else pd.DataFrame())
            if len(well_hist):
                t_days = (well_hist["date"] - well_hist["date"].min()).dt.days.values.astype(float)
                b_safe = max(b_val, 1e-4)
                q_tuned = qi_val / np.power(1.0 + b_safe * di_val * t_days, 1.0 / b_safe)

                fig_arps = go.Figure()
                fig_arps.add_trace(go.Scatter(x=well_hist["date"], y=well_hist["oil"], mode="lines",
                                               name="Actual oil", line=dict(color="#1C1C1C", width=2)))
                fig_arps.add_trace(go.Scatter(x=well_hist["date"], y=q_tuned, mode="lines",
                                               name="Arps (tuned)",
                                               line=dict(color="#D35400", width=2, dash="dash")))
                fig_arps.update_layout(height=400, xaxis_title="Date", yaxis_title="Oil (bbl/d)",
                                        legend=dict(orientation="h", yanchor="bottom", y=1.05),
                                        hovermode="x unified")
                st.plotly_chart(fig_arps, width='stretch')
            else:
                st.info("No production history to overlay for this well.")
