"""Pulse Capital — Analizador Inteligente de Cartera e Inversiones (MVP)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ai_advisor import build_html_report, generate_ai_report
from analytics import (
    compute_asset_risk_return,
    compute_holdings_table,
    compute_metrics,
    compute_portfolio_series,
    compute_real_vs_nominal,
    generate_rule_diagnostics,
    run_monte_carlo,
)
from backtester import run_backtest
from market_data import (
    CEDEAR_RATIOS,
    PERIOD_OPTIONS,
    POPULAR_ASSETS,
    PORTFOLIO_PRESETS,
    fetch_argentina_fx,
    fetch_argentina_macro_history,
    fetch_market_data,
)


st.set_page_config(
    page_title="Pulse Capital · Analizador de Cartera",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom Fintech Styling ---
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; }
    .hero-box {
        background: linear-gradient(135deg, #0F172A 0%, #111827 60%, #064E3B 100%);
        border: 1px solid #1E293B;
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.25rem;
    }
    .hero-title { font-size: 1.75rem; font-weight: 700; color: #F8FAFC; margin: 0; }
    .hero-sub { font-size: 0.95rem; color: #CBD5E1; margin-top: 0.3rem; margin-bottom: 0; }
    .badge {
        display: inline-block;
        background: rgba(0, 212, 170, 0.14);
        color: #00D4AA;
        border: 1px solid rgba(0, 212, 170, 0.35);
        border-radius: 999px;
        padding: 2px 10px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-bottom: 0.4rem;
    }
    div[data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #1F2937;
        padding: 0.85rem 1rem;
        border-radius: 12px;
    }
    .pro-card {
        background: #111827;
        border: 1px solid #1F2937;
        border-radius: 12px;
        padding: 1.25rem;
        height: 100%;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


DEFAULT_CSV_PATH = Path(__file__).parent / "sample_portfolio.csv"
BENCHMARKS: Dict[str, str] = {
    "S&P 500 (SPY)": "SPY",
    "Nasdaq 100 (QQQ)": "QQQ",
    "Oro (GLD)": "GLD",
}


def load_default_portfolio() -> pd.DataFrame:
    if DEFAULT_CSV_PATH.exists():
        return pd.read_csv(DEFAULT_CSV_PATH)
    return pd.DataFrame(
        [
            {"ticker": "AAPL", "nombre": "Apple Inc.", "categoria": "Tecnología", "cantidad": 12.0, "precio_compra": 185.0},
            {"ticker": "MSFT", "nombre": "Microsoft Corp.", "categoria": "Tecnología", "cantidad": 6.0, "precio_compra": 390.0},
            {"ticker": "NVDA", "nombre": "NVIDIA Corp.", "categoria": "Semiconductores", "cantidad": 15.0, "precio_compra": 95.0},
            {"ticker": "MELI", "nombre": "MercadoLibre Inc.", "categoria": "LatAm / E-Commerce", "cantidad": 2.0, "precio_compra": 1650.0},
            {"ticker": "SPY", "nombre": "SPDR S&P 500 ETF", "categoria": "ETF Índice", "cantidad": 8.0, "precio_compra": 510.0},
            {"ticker": "KO", "nombre": "The Coca-Cola Co.", "categoria": "Consumo Defensivo", "cantidad": 30.0, "precio_compra": 61.5},
            {"ticker": "YPF", "nombre": "YPF S.A. (ADR)", "categoria": "Energía Argentina", "cantidad": 45.0, "precio_compra": 21.0},
        ]
    )


if "portfolio_df" not in st.session_state:
    st.session_state.portfolio_df = load_default_portfolio()
if "ai_report" not in st.session_state:
    st.session_state.ai_report = ""


# --- Live Argentina FX ---
fx = fetch_argentina_fx()

# --- Sidebar ---
with st.sidebar:
    st.markdown("### 🇦🇷 Mercado Argentino & Moneda")
    currency_mode = st.selectbox(
        "Ver montos en:",
        ["USD (Dólares)", "ARS (al Dólar CCL)", "ARS (al Dólar MEP)"],
        index=0,
    )
    if currency_mode == "ARS (al Dólar CCL)":
        fx_mult, curr_symbol = fx.ccl, "ARS"
    elif currency_mode == "ARS (al Dólar MEP)":
        fx_mult, curr_symbol = fx.mep, "ARS"
    else:
        fx_mult, curr_symbol = 1.0, "USD"

    st.caption(
        f"Dólar MEP: **${fx.mep:,.1f}** · CCL: **${fx.ccl:,.1f}** · Brecha: **{fx.brecha_ccl_oficial_pct:.1f}%**"
    )

    st.divider()
    st.markdown("### ⚙️ Configuración del Análisis")
    preset_choice = st.selectbox("Cargar cartera modelo", list(PORTFOLIO_PRESETS.keys()), index=0)
    if st.button("📥 Aplicar cartera modelo", use_container_width=True):
        st.session_state.portfolio_df = pd.DataFrame(PORTFOLIO_PRESETS[preset_choice])
        st.session_state.ai_report = ""
        st.rerun()

    period_label = st.selectbox("Horizonte histórico", list(PERIOD_OPTIONS.keys()), index=1)
    period_code = PERIOD_OPTIONS[period_label]

    bench_label = st.selectbox("Benchmark de comparación", list(BENCHMARKS.keys()), index=0)
    bench_ticker = BENCHMARKS[bench_label]

    rf_pct = st.slider("Tasa libre de riesgo anual (%)", min_value=0.0, max_value=8.0, value=4.25, step=0.25)
    investor_profile = st.selectbox("Perfil de riesgo", ["Conservador", "Moderado", "Agresivo"], index=1)

    st.divider()
    st.markdown("### 📂 Cargar tu cartera (CSV / Excel)")
    uploaded = st.file_uploader(
        "Columnas: ticker, nombre, categoria, cantidad, precio_compra",
        type=["csv", "xlsx"],
        label_visibility="visible",
    )
    if uploaded is not None:
        try:
            new_df = pd.read_csv(uploaded) if uploaded.name.endswith(".csv") else pd.read_excel(uploaded)
            required = {"ticker", "cantidad", "precio_compra"}
            new_df.columns = [c.strip().lower() for c in new_df.columns]
            if required.issubset(set(new_df.columns)):
                if "nombre" not in new_df.columns:
                    new_df["nombre"] = new_df["ticker"]
                if "categoria" not in new_df.columns:
                    new_df["categoria"] = "General"
                st.session_state.portfolio_df = new_df[["ticker", "nombre", "categoria", "cantidad", "precio_compra"]]
                st.success("Cartera cargada correctamente.")
            else:
                st.error("Faltan columnas requeridas: ticker, cantidad, precio_compra.")
        except Exception as exc:
            st.error(f"Error al leer el archivo: {exc}")

    csv_template = load_default_portfolio().to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Descargar plantilla CSV",
        data=csv_template,
        file_name="plantilla_cartera_pulsecapital.csv",
        mime="text/csv",
        use_container_width=True,
    )

    with st.expander("➕ Agregar activo rápido"):
        quick_ticker = st.selectbox("Activo popular (Acciones / CEDEARs / ADRs)", list(POPULAR_ASSETS.keys()))
        q_qty = st.number_input("Cantidad", min_value=0.01, value=5.0, step=1.0)
        q_price = st.number_input("Precio de compra (USD)", min_value=0.01, value=100.0, step=5.0)
        if st.button("Agregar a la cartera", use_container_width=True):
            name, cat = POPULAR_ASSETS[quick_ticker]
            new_row = pd.DataFrame(
                [{"ticker": quick_ticker, "nombre": name, "categoria": cat, "cantidad": q_qty, "precio_compra": q_price}]
            )
            st.session_state.portfolio_df = pd.concat([st.session_state.portfolio_df, new_row], ignore_index=True)
            st.rerun()

    if st.button("🔄 Restaurar cartera demo", use_container_width=True):
        st.session_state.portfolio_df = load_default_portfolio()
        st.session_state.ai_report = ""
        st.rerun()

    st.divider()
    st.markdown("### 🤖 Informe IA (Opcional)")
    ai_provider = st.selectbox("Proveedor", ["Gemini (Google AI Studio)", "OpenAI (GPT-4o mini)"])
    ai_api_key = st.text_input("API Key (no se guarda)", type="password", placeholder="Pega tu API key aquí...")

    st.divider()
    st.caption("Desarrollado por **Cristian Enzo Palacios** · Data & Finance Analytics")
    st.markdown(
        "[LinkedIn](https://www.linkedin.com/in/cristian-enzo-palacios-40086278/) · "
        "[GitHub](https://github.com/cristianpy21)"
    )


# --- Header ---
st.markdown(
    """
    <div class="hero-box">
      <div class="badge">PULSE CAPITAL ARGENTINA · EDUCACIÓN & DATA FINANCE</div>
      <p class="hero-title">📈 Analizador Inteligente de Cartera · MEP / CCL / CEDEARs</p>
      <p class="hero-sub">Herramienta educativa y analítica en Python + IA para medir rendimiento real, riesgo institucional (Sharpe, Beta, Drawdown), cobertura cambiaria y proyecciones Monte Carlo.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Live FX Strip ---
fx1, fx2, fx3, fx4, fx5 = st.columns(5)
fx1.metric("🇦🇷 Dólar MEP", f"${fx.mep:,.1f}", "Bolsa")
fx2.metric("🌐 Dólar CCL", f"${fx.ccl:,.1f}", f"Canje vs MEP: {fx.canje_ccl_mep_pct:+.1f}%")
fx3.metric("💵 Dólar Blue", f"${fx.blue:,.1f}", "Informal")
fx4.metric("🏦 Dólar Oficial", f"${fx.oficial:,.1f}", f"Brecha CCL: {fx.brecha_ccl_oficial_pct:.1f}%")
fx5.metric("💱 Moneda Activa", curr_symbol, f"TC aplicado: ${fx_mult:,.1f}" if curr_symbol == "ARS" else "Dólares (USD)")

# --- Data Fetching & Calculations ---
portfolio_df = st.session_state.portfolio_df.copy()
portfolio_df["ticker"] = portfolio_df["ticker"].astype(str).str.upper().str.strip()
portfolio_df = portfolio_df[portfolio_df["ticker"] != ""].reset_index(drop=True)

if portfolio_df.empty:
    st.warning("Tu cartera está vacía. Agrega al menos un activo o restaura la cartera demo desde la barra lateral.")
    st.stop()

tickers_tuple = tuple(portfolio_df["ticker"].unique().tolist())
buy_prices_tuple = tuple(
    (str(r["ticker"]), float(r["precio_compra"])) for _, r in portfolio_df.iterrows()
)

with st.spinner("Descargando cotizaciones de mercado y calculando métricas..."):
    mkt = fetch_market_data(
        tickers=tickers_tuple,
        period=period_code,
        benchmark_ticker=bench_ticker,
        buy_prices_tuple=buy_prices_tuple,
    )

if mkt.is_simulated:
    st.warning(mkt.note)
if mkt.missing_tickers:
    st.info(f"No se encontraron cotizaciones para: {', '.join(mkt.missing_tickers)}. Verifica el ticker en Yahoo Finance.")

latest_prices = mkt.prices.iloc[-1]
holdings_df = compute_holdings_table(portfolio_df, latest_prices)

if holdings_df.empty:
    st.error("No hay posiciones válidas con cotización disponible.")
    st.stop()

series_bundle = compute_portfolio_series(holdings_df, mkt.prices, mkt.benchmark)
metrics = compute_metrics(holdings_df, series_bundle, risk_free_rate=rf_pct / 100.0)
asset_rr_df = compute_asset_risk_return(holdings_df, series_bundle["asset_returns"], risk_free_rate=rf_pct / 100.0)
diagnostics = generate_rule_diagnostics(metrics, len(holdings_df))

# --- Top KPIs ---
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric(
    f"Valor Actual ({curr_symbol})",
    f"{curr_symbol} {metrics.current_value * fx_mult:,.0f}",
    f"Invertido: {curr_symbol} {metrics.total_invested * fx_mult:,.0f}",
)
c2.metric(
    f"Ganancia / Pérdida ({curr_symbol})",
    f"{curr_symbol} {metrics.total_pnl * fx_mult:+,.0f}",
    f"{metrics.total_pnl_pct:+.2f}%",
)
c3.metric(
    f"Retorno ({period_label})",
    f"{metrics.period_return_pct:+.2f}%",
    f"vs {bench_ticker}: {metrics.period_return_pct - metrics.benchmark_return_pct:+.2f} pp",
)
c4.metric("Ratio de Sharpe", f"{metrics.sharpe_ratio:.2f}", f"Volatilidad: {metrics.volatility_pct:.1f}%")
c5.metric("Max Drawdown", f"{metrics.max_drawdown_pct:.2f}%", f"Beta: {metrics.beta:.2f}")

# --- Tabs ---
tab1, tab_real, tab2, tab_ar, tab_bt, tab3, tab4, tab5 = st.tabs(
    [
        "📊 Resumen & Posiciones",
        "🔥 Ilusión Nominal vs. Real (IPC)",
        "🧩 Diversificación & Riesgo",
        "🇦🇷 MEP / CCL & CEDEARs",
        "⚙️ Backtesting (Estrategias)",
        "🔮 Simulación Monte Carlo",
        "🤖 Diagnóstico & Reporte",
        "🎓 Academia & Herramientas",
    ]
)

with tab1:
    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.subheader(f"Evolución comparada (Base 100) vs. {bench_label}")
        fig_perf = go.Figure()
        fig_perf.add_trace(
            go.Scatter(
                x=series_bundle["portfolio_norm"].index,
                y=series_bundle["portfolio_norm"],
                name="Tu Cartera",
                line=dict(color="#00D4AA", width=2.5),
            )
        )
        fig_perf.add_trace(
            go.Scatter(
                x=series_bundle["bench_norm"].index,
                y=series_bundle["bench_norm"],
                name=bench_label,
                line=dict(color="#64748B", width=2, dash="dash"),
            )
        )
        fig_perf.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=10, t=20, b=10),
            height=340,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            yaxis_title="Índice (Base 100)",
        )
        st.plotly_chart(fig_perf, use_container_width=True)

    with col_right:
        st.subheader("Métricas Institucionales")
        inst_df = pd.DataFrame(
            [
                ("CAGR (Retorno anualizado)", f"{metrics.cagr_pct:+.2f}%"),
                ("Volatilidad anualizada", f"{metrics.volatility_pct:.2f}%"),
                ("Ratio de Sharpe", f"{metrics.sharpe_ratio:.2f}"),
                ("Ratio de Sortino", f"{metrics.sortino_ratio:.2f}"),
                ("Beta vs. Benchmark", f"{metrics.beta:.2f}"),
                ("Alpha anualizado", f"{metrics.alpha_pct:+.2f}%"),
                ("VaR diario (95%)", f"{metrics.var_95_daily_pct:.2f}%"),
                ("Correlación promedio", f"{metrics.avg_correlation:.2f}"),
                ("Fecha Max Drawdown", metrics.max_drawdown_date),
            ],
            columns=["Indicador", "Valor"],
        )
        st.dataframe(inst_df, use_container_width=True, hide_index=True, height=340)

    st.subheader("Drawdown Histórico (caída desde máximos)")
    fig_dd = go.Figure()
    fig_dd.add_trace(
        go.Scatter(
            x=series_bundle["drawdown"].index,
            y=series_bundle["drawdown"],
            fill="tozeroy",
            name="Drawdown (%)",
            line=dict(color="#EF4444", width=1.8),
            fillcolor="rgba(239, 68, 68, 0.22)",
        )
    )
    fig_dd.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=10, b=10),
        height=210,
        yaxis_title="Caída (%)",
    )
    st.plotly_chart(fig_dd, use_container_width=True)

    st.subheader("Detalle de Posiciones")
    display_df = holdings_df[
        ["ticker", "nombre", "categoria", "cantidad", "precio_compra", "precio_actual", "valor_actual", "ganancia_usd", "ganancia_pct", "peso_pct"]
    ].copy()
    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "ticker": "Ticker",
            "nombre": "Activo",
            "categoria": "Categoría",
            "cantidad": st.column_config.NumberColumn("Cant.", format="%.2f"),
            "precio_compra": st.column_config.NumberColumn("P. Compra", format="$%.2f"),
            "precio_actual": st.column_config.NumberColumn("P. Actual", format="$%.2f"),
            "valor_actual": st.column_config.NumberColumn("Valor Actual", format="$%.2f"),
            "ganancia_usd": st.column_config.NumberColumn("G/P (USD)", format="$%.2f"),
            "ganancia_pct": st.column_config.NumberColumn("G/P (%)", format="%.2f%%"),
            "peso_pct": st.column_config.ProgressColumn("Peso (%)", min_value=0, max_value=100, format="%.1f%%"),
        },
    )

    with st.expander("✏️ Editar cartera directamente (agrega, modifica o elimina filas)"):
        edited = st.data_editor(
            st.session_state.portfolio_df,
            num_rows="dynamic",
            use_container_width=True,
            key="portfolio_editor",
        )
        if st.button("Aplicar cambios a la cartera", type="primary"):
            st.session_state.portfolio_df = edited.dropna(subset=["ticker"]).reset_index(drop=True)
            st.rerun()


with tab_real:
    st.subheader("🔥 Ilusión Nominal vs. Rendimiento Real (Inflación IPC + Dólar CCL)")
    st.caption(
        "Casi todas las apps muestran tu ganancia nominal en pesos. Aquí descontamos la inflación oficial (IPC INDEC) y la variación real del Dólar CCL para ver cuánto creció de verdad tu poder adquisitivo."
    )

    ccl_hist, ipc_hist, macro_live = fetch_argentina_macro_history()
    if not macro_live:
        st.info("Usando serie macro de referencia offline (no se pudo conectar con ArgentinaDatos).")

    wallet_tna = st.slider(
        "Comparar contra Billetera Remunerada / Plazo Fijo (TNA promedio %)",
        min_value=10.0,
        max_value=80.0,
        value=32.0,
        step=2.0,
        help="Simula haber dejado el mismo capital inicial rindiendo en pesos a esta TNA capitalizada diariamente.",
    )

    real_res = compute_real_vs_nominal(
        portfolio_value_usd=series_bundle["portfolio_value"],
        ccl_history=ccl_hist,
        ipc_monthly_pct=ipc_hist,
        wallet_tna_pct=wallet_tna,
    )

    r1, r2, r3, r4 = st.columns(4)
    r1.metric(
        "Ilusión Nominal (en ARS)",
        f"{real_res.nominal_ars_return_pct:+.1f}%",
        "Lo que muestra una app en pesos",
    )
    r2.metric(
        "Inflación Acumulada (IPC)",
        f"{real_res.ipc_accumulated_pct:+.1f}%",
        "INDEC del período",
    )
    r3.metric(
        "Tu Retorno REAL (vs. IPC)",
        f"{real_res.real_return_vs_ipc_pct:+.1f}%",
        "Poder adquisitivo real",
    )
    r4.metric(
        "Tu Retorno en Dólares (USD)",
        f"{real_res.usd_return_pct:+.1f}%",
        f"Dólar CCL: {real_res.ccl_variation_pct:+.1f}%",
    )

    # Clear verdict banner
    if real_res.real_return_vs_ipc_pct >= 0 and real_res.usd_return_pct >= 0:
        st.success(
            f"**Ganaste en términos reales:** Tu cartera rindió **{real_res.nominal_ars_return_pct:+.1f}% nominal en ARS**, "
            f"superando a la inflación (**{real_res.ipc_accumulated_pct:+.1f}%**) con un avance real de poder adquisitivo de "
            f"**{real_res.real_return_vs_ipc_pct:+.1f}%** y un resultado en dólares de **{real_res.usd_return_pct:+.1f}%**."
        )
    elif real_res.nominal_ars_return_pct > 0 and real_res.real_return_vs_ipc_pct < 0:
        st.warning(
            f"**¡Cuidado con la ilusión nominal!** Aunque en pesos ves **{real_res.nominal_ars_return_pct:+.1f}%**, "
            f"la inflación del período fue **{real_res.ipc_accumulated_pct:+.1f}%**: en poder adquisitivo real "
            f"estás **{real_res.real_return_vs_ipc_pct:+.1f}%** (y **{real_res.usd_return_pct:+.1f}%** en USD)."
        )
    else:
        st.error(
            f"**Pérdida real en el período:** Tu cartera registró **{real_res.nominal_ars_return_pct:+.1f}% en ARS**, "
            f"**{real_res.real_return_vs_ipc_pct:+.1f}% real contra inflación (IPC)** y **{real_res.usd_return_pct:+.1f}% en USD**."
        )

    st.subheader("Evolución Real vs. Nominal (Base 100)")
    rdf = real_res.series_df
    fig_real = go.Figure()
    fig_real.add_trace(
        go.Scatter(
            x=rdf.index,
            y=rdf["Cartera ARS (Nominal)"],
            name="Cartera ARS (Nominal)",
            line=dict(color="#38BDF8", width=2.2),
        )
    )
    fig_real.add_trace(
        go.Scatter(
            x=rdf.index,
            y=rdf["Inflación (IPC INDEC)"],
            name="Inflación (IPC INDEC)",
            line=dict(color="#F59E0B", width=2.2, dash="dash"),
        )
    )
    fig_real.add_trace(
        go.Scatter(
            x=rdf.index,
            y=rdf["Dólar CCL"],
            name="Dólar CCL",
            line=dict(color="#A855F7", width=1.8, dash="dot"),
        )
    )
    fig_real.add_trace(
        go.Scatter(
            x=rdf.index,
            y=rdf["Cartera REAL (vs IPC)"],
            name="Cartera REAL (Poder Adquisitivo)",
            line=dict(color="#00D4AA", width=3.0),
        )
    )
    fig_real.add_hline(y=100, line_dash="dot", line_color="rgba(148,163,184,0.4)")
    fig_real.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=370,
        margin=dict(l=10, r=10, t=20, b=10),
        yaxis_title="Índice (Base 100)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_real, use_container_width=True)

    st.subheader(f"⚔️ Tu Cartera vs. Billetera Remunerada ({wallet_tna:.0f}% TNA)")
    comp_df = pd.DataFrame(
        [
            {
                "Estrategia": "📈 Tu Cartera Actual (CEDEARs / ADRs)",
                "Nominal en ARS": f"{real_res.nominal_ars_return_pct:+.1f}%",
                "Real vs. Inflación (IPC)": f"{real_res.real_return_vs_ipc_pct:+.1f}%",
                "Real en Dólares (USD)": f"{real_res.usd_return_pct:+.1f}%",
            },
            {
                "Estrategia": f"💳 Billetera / Plazo Fijo ({wallet_tna:.0f}% TNA)",
                "Nominal en ARS": f"{real_res.wallet_nominal_ars_pct:+.1f}%",
                "Real vs. Inflación (IPC)": f"{real_res.wallet_real_vs_ipc_pct:+.1f}%",
                "Real en Dólares (USD)": f"{real_res.wallet_usd_return_pct:+.1f}%",
            },
        ]
    )
    st.dataframe(comp_df, use_container_width=True, hide_index=True)


with tab2:
    c_a, c_b = st.columns(2)
    with c_a:
        st.subheader("Distribución por Activo")
        fig_pie1 = px.pie(
            holdings_df,
            names="ticker",
            values="valor_actual",
            hole=0.52,
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig_pie1.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=10, t=10, b=10),
            height=330,
        )
        st.plotly_chart(fig_pie1, use_container_width=True)

    with c_b:
        st.subheader("Exposición por Categoría / Sector")
        cat_df = holdings_df.groupby("categoria", as_index=False)["valor_actual"].sum()
        fig_pie2 = px.pie(
            cat_df,
            names="categoria",
            values="valor_actual",
            hole=0.52,
            color_discrete_sequence=px.colors.qualitative.Bold,
        )
        fig_pie2.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=10, t=10, b=10),
            height=330,
        )
        st.plotly_chart(fig_pie2, use_container_width=True)

    c_c, c_d = st.columns(2)
    with c_c:
        st.subheader("Mapa de Riesgo vs. Retorno por Activo")
        if not asset_rr_df.empty:
            fig_rr = px.scatter(
                asset_rr_df,
                x="volatilidad_anual_pct",
                y="retorno_anual_pct",
                size="peso_pct",
                color="categoria",
                text="ticker",
                hover_data=["nombre", "sharpe"],
                labels={
                    "volatilidad_anual_pct": "Volatilidad Anual (%)",
                    "retorno_anual_pct": "Retorno Anualizado (%)",
                },
            )
            fig_rr.update_traces(textposition="top center")
            fig_rr.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=360,
                margin=dict(l=10, r=10, t=20, b=10),
            )
            st.plotly_chart(fig_rr, use_container_width=True)

    with c_d:
        st.subheader("Matriz de Correlación")
        corr = series_bundle["corr_matrix"]
        fig_corr = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdYlGn_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
        )
        fig_corr.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            height=360,
            margin=dict(l=10, r=10, t=20, b=10),
        )
        st.plotly_chart(fig_corr, use_container_width=True)


with tab_ar:
    st.subheader("🇦🇷 Calculadora de CEDEARs y Cobertura Cambiaria (Dólar CCL / MEP)")
    st.caption(
        f"Cotizaciones tomadas en tiempo real ({fx.updated_at}). Permite entender cómo impacta el tipo de cambio CCL/MEP en tu cartera valuada en pesos."
    )

    cedear_rows = []
    for _, row in holdings_df.iterrows():
        t = str(row["ticker"])
        ratio = CEDEAR_RATIOS.get(t)
        precio_usd = float(row["precio_actual"])
        valor_usd = float(row["valor_actual"])
        valor_ars_ccl = valor_usd * fx.ccl
        if ratio:
            precio_cedear_ars = (precio_usd * fx.ccl) / ratio
            cant_cedears_eq = float(row["cantidad"]) * ratio
            tipo_inst = f"CEDEAR ({ratio}:1)"
        else:
            precio_cedear_ars = precio_usd * fx.ccl
            cant_cedears_eq = float(row["cantidad"])
            tipo_inst = "ADR / Acción USD"
        cedear_rows.append(
            {
                "Ticker": t,
                "Instrumento": tipo_inst,
                "Precio USD": precio_usd,
                "Precio Teórico ARS (CCL)": precio_cedear_ars,
                "Cant. Equivalente": cant_cedears_eq,
                "Valuación ARS (CCL)": valor_ars_ccl,
                "Valuación ARS (MEP)": valor_usd * fx.mep,
            }
        )
    cedear_df = pd.DataFrame(cedear_rows)
    st.dataframe(
        cedear_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Precio USD": st.column_config.NumberColumn(format="USD %.2f"),
            "Precio Teórico ARS (CCL)": st.column_config.NumberColumn(format="$ %.0f"),
            "Cant. Equivalente": st.column_config.NumberColumn(format="%.1f"),
            "Valuación ARS (CCL)": st.column_config.NumberColumn(format="$ %.0f"),
            "Valuación ARS (MEP)": st.column_config.NumberColumn(format="$ %.0f"),
        },
    )

    st.divider()
    st.subheader("🎛️ Simulador de Escenario Cambiario (Stress Test CCL)")
    shock_ccl = st.slider(
        "Simular variación del Dólar CCL (%)",
        min_value=-30,
        max_value=60,
        value=15,
        step=5,
        help="Muestra cuánto valdría tu cartera actual en pesos si el Dólar CCL sube o baja ese porcentaje (manteniendo constantes los precios en USD).",
    )
    sim_ccl = fx.ccl * (1.0 + shock_ccl / 100.0)
    val_actual_ars = metrics.current_value * fx.ccl
    val_sim_ars = metrics.current_value * sim_ccl
    diff_ars = val_sim_ars - val_actual_ars

    s1, s2, s3 = st.columns(3)
    s1.metric("CCL Simulado", f"${sim_ccl:,.1f}", f"{shock_ccl:+d}% vs hoy")
    s2.metric("Cartera Hoy (ARS al CCL)", f"$ {val_actual_ars:,.0f}")
    s3.metric("Cartera Simulada (ARS)", f"$ {val_sim_ars:,.0f}", f"$ {diff_ars:+,.0f}")


with tab_bt:
    st.subheader("⚙️ Laboratorio de Backtesting Cuantitativo (CEDEARs / Acciones)")
    st.caption(
        "Simula estrategias sistemáticas con ejecución al día siguiente (sin sesgo de futuro) e incluyendo comisiones reales de ALyC argentina."
    )

    avail_tickers = list(mkt.prices.columns)
    bc1, bc2, bc3 = st.columns([1.2, 1.8, 1.2])
    bt_ticker = bc1.selectbox("Activo a testear", avail_tickers, index=0, key="bt_ticker")
    bt_strategy = bc2.selectbox(
        "Estrategia cuantitativa",
        [
            "Cruce de Medias Móviles (SMA)",
            "RSI (Reversión a la Media)",
            "Tendencia (SMA) + Filtro RSI",
        ],
        index=0,
        key="bt_strategy",
    )
    bt_fee = bc3.slider(
        "Comisión ALyC por lado (%)",
        min_value=0.0,
        max_value=1.5,
        value=0.60,
        step=0.05,
        help="Incluye comisión broker + derechos de mercado + IVA (~0.50% a 0.70% típico en Argentina).",
    )

    bt_params: Dict[str, float] = {}
    if bt_strategy == "Cruce de Medias Móviles (SMA)":
        p_c1, p_c2 = st.columns(2)
        bt_params["fast"] = p_c1.slider("Media Rápida (ruedas)", 5, 50, 15, step=5)
        bt_params["slow"] = p_c2.slider("Media Lenta (ruedas)", 20, 150, 45, step=5)
        if bt_params["fast"] >= bt_params["slow"]:
            st.warning("La media rápida debe ser menor que la media lenta. Se ajustó automáticamente.")
            bt_params["slow"] = bt_params["fast"] + 15
    elif bt_strategy == "RSI (Reversión a la Media)":
        p_c1, p_c2, p_c3 = st.columns(3)
        bt_params["rsi_window"] = p_c1.slider("Período RSI", 7, 28, 14)
        bt_params["oversold"] = p_c2.slider("Nivel Sobreventa (Compra)", 15, 45, 35)
        bt_params["overbought"] = p_c3.slider("Nivel Sobrecompra (Venta)", 55, 85, 70)
    else:
        p_c1, p_c2, p_c3 = st.columns(3)
        bt_params["slow"] = p_c1.slider("Media de Tendencia (ruedas)", 20, 150, 50, step=5)
        bt_params["rsi_window"] = p_c2.slider("Período RSI", 7, 28, 14)
        bt_params["overbought"] = p_c3.slider("Filtro RSI máximo para entrar", 60, 85, 75)

    bt_res = run_backtest(
        prices=mkt.prices[bt_ticker],
        ticker=bt_ticker,
        strategy=bt_strategy,
        params=bt_params,
        fee_pct_per_side=bt_fee,
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Retorno Estrategia (Neto)",
        f"{bt_res.total_return_pct:+.1f}%",
        f"vs Buy & Hold: {bt_res.total_return_pct - bt_res.buy_hold_return_pct:+.1f} pp",
    )
    k2.metric("Retorno Buy & Hold", f"{bt_res.buy_hold_return_pct:+.1f}%", f"Sharpe B&H: {bt_res.buy_hold_sharpe:.2f}")
    k3.metric("Max Drawdown Estrategia", f"{bt_res.max_drawdown_pct:.1f}%", f"B&H: {bt_res.buy_hold_max_drawdown_pct:.1f}%")
    k4.metric("Operaciones / Win Rate", f"{bt_res.n_trades} trades", f"Acierto: {bt_res.win_rate_pct:.0f}%")
    k5.metric("Impacto Comisiones", f"-{bt_res.total_fee_drag_pct:.1f} pp", f"Sharpe: {bt_res.sharpe_ratio:.2f}")

    st.info(
        f"**Estado actual del modelo ({bt_ticker}):** `{bt_res.current_state}` · "
        f"*Simulación estrictamente educativa; no constituye señal ni recomendación de compra/venta.*"
    )

    bdf = bt_res.df
    g1, g2 = st.columns(2)
    with g1:
        st.subheader(f"Precio y Señales ({bt_ticker})")
        fig_sig = go.Figure()
        fig_sig.add_trace(
            go.Scatter(x=bdf.index, y=bdf["price"], name=f"Precio {bt_ticker}", line=dict(color="#E2E8F0", width=2))
        )
        if "sma_fast" in bdf.columns:
            fig_sig.add_trace(
                go.Scatter(x=bdf.index, y=bdf["sma_fast"], name="SMA Rápida", line=dict(color="#00D4AA", width=1.5))
            )
        if "sma_slow" in bdf.columns:
            fig_sig.add_trace(
                go.Scatter(x=bdf.index, y=bdf["sma_slow"], name="SMA Lenta", line=dict(color="#F59E0B", width=1.5, dash="dash"))
            )
        buys = bdf[bdf["trade_action"] == 1]
        sells = bdf[bdf["trade_action"] == -1]
        if not buys.empty:
            fig_sig.add_trace(
                go.Scatter(
                    x=buys.index,
                    y=buys["price"],
                    mode="markers",
                    name="Compra (Sim.)",
                    marker=dict(symbol="triangle-up", size=11, color="#10B981"),
                )
            )
        if not sells.empty:
            fig_sig.add_trace(
                go.Scatter(
                    x=sells.index,
                    y=sells["price"],
                    mode="markers",
                    name="Venta (Sim.)",
                    marker=dict(symbol="triangle-down", size=11, color="#EF4444"),
                )
            )
        fig_sig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=340,
            margin=dict(l=10, r=10, t=15, b=10),
            yaxis_title="Precio (USD)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_sig, use_container_width=True)

    with g2:
        st.subheader("Curva de Capital (Base 100): Estrategia vs. Buy & Hold")
        fig_eq = go.Figure()
        fig_eq.add_trace(
            go.Scatter(
                x=bdf.index,
                y=bdf["equity_strategy"],
                name="Estrategia (Neta de comisiones)",
                line=dict(color="#00D4AA", width=2.5),
            )
        )
        fig_eq.add_trace(
            go.Scatter(
                x=bdf.index,
                y=bdf["equity_bh"],
                name="Buy & Hold (Comprar y mantener)",
                line=dict(color="#64748B", width=2, dash="dash"),
            )
        )
        fig_eq.add_hline(y=100, line_dash="dot", line_color="rgba(148,163,184,0.35)")
        fig_eq.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=340,
            margin=dict(l=10, r=10, t=15, b=10),
            yaxis_title="Capital (Base 100)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_eq, use_container_width=True)

    st.subheader("Historial de Operaciones Simuladas (Trade Log)")
    if bt_res.trades_df.empty:
        st.caption("No se registraron operaciones completas con los parámetros elegidos en este horizonte. Prueba ajustar las ventanas o ampliar el período en la barra lateral.")
    else:
        st.dataframe(
            bt_res.trades_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Precio Entrada": st.column_config.NumberColumn(format="$%.2f"),
                "Precio Salida": st.column_config.NumberColumn(format="$%.2f"),
                "Retorno Neto (%)": st.column_config.NumberColumn(format="%.2f%%"),
            },
        )


with tab3:
    st.subheader("Simulación de Monte Carlo — Proyección a 1 Año (252 ruedas)")
    st.caption(
        "Simula 600 trayectorias futuras posibles en función del rendimiento y la volatilidad histórica de tu cartera actual."
    )
    mc = run_monte_carlo(metrics.current_value, series_bundle["portfolio_returns"], days=252, n_sims=600)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Escenario Pesimista (P10)", f"USD {mc['final_p10']:,.0f}", f"{(mc['final_p10']/metrics.current_value - 1)*100:+.1f}%")
    m2.metric("Escenario Mediano (P50)", f"USD {mc['final_p50']:,.0f}", f"{(mc['final_p50']/metrics.current_value - 1)*100:+.1f}%")
    m3.metric("Escenario Optimista (P90)", f"USD {mc['final_p90']:,.0f}", f"{(mc['final_p90']/metrics.current_value - 1)*100:+.1f}%")
    m4.metric("Prob. de retorno positivo", f"{mc['prob_gain']:.1f}%")

    fig_mc = go.Figure()
    sample_paths = mc["sample_paths"]
    for i in range(sample_paths.shape[1]):
        fig_mc.add_trace(
            go.Scatter(
                x=mc["days"],
                y=sample_paths[:, i],
                mode="lines",
                line=dict(color="rgba(148, 163, 184, 0.16)", width=1),
                showlegend=False,
                hoverinfo="skip",
            )
        )
    fig_mc.add_trace(go.Scatter(x=mc["days"], y=mc["p90"], name="Percentil 90 (Optimista)", line=dict(color="#10B981", width=2.2)))
    fig_mc.add_trace(go.Scatter(x=mc["days"], y=mc["p50"], name="Percentil 50 (Mediana)", line=dict(color="#00D4AA", width=3)))
    fig_mc.add_trace(go.Scatter(x=mc["days"], y=mc["p10"], name="Percentil 10 (Pesimista)", line=dict(color="#EF4444", width=2.2)))
    fig_mc.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=390,
        xaxis_title="Días hábiles proyectados",
        yaxis_title="Valor proyectado (USD)",
        margin=dict(l=10, r=10, t=20, b=10),
    )
    st.plotly_chart(fig_mc, use_container_width=True)


with tab4:
    st.subheader("Diagnóstico Cuantitativo Automático")
    for item in diagnostics:
        box = getattr(st, item.level, st.info)
        box(f"**{item.title}**\n\n{item.detail}\n\n👉 *Sugerencia:* {item.recommendation}")

    st.divider()
    st.subheader("🤖 Informe Ejecutivo Personalizado con IA")
    if not ai_api_key:
        st.info(
            "Ingresa una API Key de **Gemini** o **OpenAI** en la barra lateral para generar un informe ejecutivo "
            "a medida según tu perfil de riesgo y las métricas reales de esta cartera."
        )
    else:
        if st.button("✨ Generar Informe Ejecutivo con IA", type="primary"):
            with st.spinner("Generando análisis financiero personalizado..."):
                try:
                    st.session_state.ai_report = generate_ai_report(
                        provider=ai_provider,
                        api_key=ai_api_key,
                        holdings_df=holdings_df,
                        metrics=metrics,
                        diagnostics=diagnostics,
                        investor_profile=investor_profile,
                    )
                except Exception as exc:
                    st.error(f"No se pudo generar el informe con IA: {exc}")

    if st.session_state.ai_report:
        st.markdown(st.session_state.ai_report)

    st.divider()
    st.subheader("📥 Exportar Resultados")
    e1, e2 = st.columns(2)
    html_report = build_html_report(holdings_df, metrics, diagnostics, st.session_state.ai_report)
    e1.download_button(
        "📄 Descargar Reporte Ejecutivo (HTML / Imprimir a PDF)",
        data=html_report.encode("utf-8"),
        file_name="PulseCapital_Reporte_Cartera.html",
        mime="text/html",
        use_container_width=True,
    )
    e2.download_button(
        "📊 Descargar Tabla de Posiciones (CSV)",
        data=holdings_df.to_csv(index=False).encode("utf-8"),
        file_name="PulseCapital_Posiciones.csv",
        mime="text/csv",
        use_container_width=True,
    )


with tab5:
    st.subheader("🎓 Academia: IA + Python para Finanzas & Control Financiero")
    st.write(
        "Creado por **Cristian Enzo Palacios** (Estudiante avanzado de Lic. en Administración · Data Analyst & Data Scientist). "
        "Aprende a construir tus propias herramientas de análisis financiero con Python, Power BI e Inteligencia Artificial, "
        "o encarga un tablero a medida para tus finanzas personales o tu PyME."
    )
    p1, p2, p3 = st.columns(3)
    with p1:
        st.markdown(
            """
            <div class="pro-card">
              <h4>🐍 Taller: IA + Python para Finanzas</h4>
              <p>Aprende paso a paso a descargar precios de acciones/CEDEARs, conectar Dólar MEP/CCL, calcular riesgo (Sharpe, Beta, Drawdown) y usar IA para analizar reportes.</p>
              <p><strong>Formato:</strong> Clases prácticas + notebooks listos para usar.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with p2:
        st.markdown(
            """
            <div class="pro-card">
              <h4>📊 Kit de Control Financiero (Personal & PyME)</h4>
              <p>Tableros listos en Power BI / Python para controlar flujo de caja, ahorros en USD/ARS, cartera de inversiones, márgenes y gastos sin perder horas en Excel.</p>
              <p><strong>Ideal para:</strong> Profesionales, inversores y dueños de PyMEs.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with p3:
        st.markdown(
            """
            <div class="pro-card">
              <h4>⚡ Mentoría & Soluciones a Medida</h4>
              <p>Diseño de dashboards financieros personalizados, automatización de planillas y capacitación 1 a 1 en Ciencia de Datos aplicados a finanzas y negocios.</p>
              <p><strong>Modalidad:</strong> Online para Argentina y LatAm.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("")
    with st.expander("📘 Mini-Glosario Educativo: ¿Cómo leer las métricas de esta app?"):
        st.markdown(
            """
            - **Dólar MEP vs. CCL y Canje:** El MEP se opera localmente (dólar bolsa en Argentina) y el CCL permite valuar activos en el exterior (CEDEARs y ADRs). El *canje* es la diferencia porcentual entre ambos.
            - **Ratio de Sharpe:** Mide cuánto rendimiento extra obtienes por cada unidad de riesgo (volatilidad) asumida. Arriba de `1.0` suele considerarse bueno.
            - **Beta vs. S&P 500:** Si tu Beta es `1.2`, cuando el mercado sube o baja 1%, tu cartera tiende a moverse ~1.2%. Menor a `1.0` indica perfil más defensivo.
            - **Max Drawdown:** La mayor caída porcentual que sufrió tu cartera desde un pico máximo hasta un valle. Te ayuda a medir si toleras ese riesgo psicológicamente.
            - **Simulación de Monte Carlo:** Proyecta cientos de escenarios posibles a futuro usando estadística, para pensar en rangos de probabilidad (P10/P50/P90) y no en un único número.
            """
        )

    st.markdown("")
    st.link_button(
        "📩 Consultar por Cursos, Talleres o Herramientas (LinkedIn)",
        "https://www.linkedin.com/in/cristian-enzo-palacios-40086278/",
        type="primary",
    )
    st.caption(
        "Aviso legal (CNV / Uso Educativo): Pulse Capital y los contenidos formativos asociados tienen fines estrictamente educativos, "
        "informativos y de análisis de datos. No constituyen asesoramiento financiero personalizado ni recomendaciones de compra o venta de valores negociables."
    )
