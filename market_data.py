"""Market data loader using yfinance with caching and graceful fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf


# Ratios de conversión estándar de CEDEARs (cantidad de CEDEARs = 1 acción/ETF en EE.UU.)
CEDEAR_RATIOS: Dict[str, int] = {
    "AAPL": 10,
    "MSFT": 30,
    "NVDA": 24,
    "GOOGL": 58,
    "AMZN": 144,
    "META": 24,
    "TSLA": 15,
    "MELI": 60,
    "SPY": 20,
    "QQQ": 20,
    "KO": 5,
    "JNJ": 15,
    "V": 18,
    "JPM": 15,
    "BRK-B": 22,
    "XOM": 10,
    "GLD": 50,
    "NU": 2,
}

PORTFOLIO_PRESETS: Dict[str, List[Dict[str, object]]] = {
    "Mixta (CEDEARs + ADRs Arg)": [
        {"ticker": "AAPL", "nombre": "Apple Inc.", "categoria": "CEDEAR Tech", "cantidad": 12.0, "precio_compra": 185.0},
        {"ticker": "MSFT", "nombre": "Microsoft Corp.", "categoria": "CEDEAR Tech", "cantidad": 6.0, "precio_compra": 390.0},
        {"ticker": "NVDA", "nombre": "NVIDIA Corp.", "categoria": "CEDEAR Semiconductores", "cantidad": 15.0, "precio_compra": 95.0},
        {"ticker": "MELI", "nombre": "MercadoLibre Inc.", "categoria": "CEDEAR LatAm", "cantidad": 2.0, "precio_compra": 1650.0},
        {"ticker": "SPY", "nombre": "SPDR S&P 500 ETF", "categoria": "CEDEAR ETF", "cantidad": 8.0, "precio_compra": 510.0},
        {"ticker": "KO", "nombre": "The Coca-Cola Co.", "categoria": "CEDEAR Defensivo", "cantidad": 30.0, "precio_compra": 61.5},
        {"ticker": "YPF", "nombre": "YPF S.A. (ADR)", "categoria": "ADR Energía Arg", "cantidad": 45.0, "precio_compra": 21.0},
    ],
    "100% ADRs Argentinos": [
        {"ticker": "YPF", "nombre": "YPF S.A. (ADR)", "categoria": "Energía Argentina", "cantidad": 50.0, "precio_compra": 22.0},
        {"ticker": "GGAL", "nombre": "Grupo Financiero Galicia (ADR)", "categoria": "Bancos Argentina", "cantidad": 35.0, "precio_compra": 34.0},
        {"ticker": "PAM", "nombre": "Pampa Energía (ADR)", "categoria": "Energía Argentina", "cantidad": 25.0, "precio_compra": 48.0},
        {"ticker": "BMA", "nombre": "Banco Macro (ADR)", "categoria": "Bancos Argentina", "cantidad": 20.0, "precio_compra": 58.0},
        {"ticker": "VIST", "nombre": "Vista Energy (ADR)", "categoria": "Energía Argentina", "cantidad": 30.0, "precio_compra": 44.0},
        {"ticker": "MELI", "nombre": "MercadoLibre Inc.", "categoria": "Tech Argentina / LatAm", "cantidad": 2.0, "precio_compra": 1650.0},
    ],
    "Conservadora CEDEARs (Cobertura CCL)": [
        {"ticker": "SPY", "nombre": "SPDR S&P 500 ETF", "categoria": "CEDEAR ETF", "cantidad": 12.0, "precio_compra": 510.0},
        {"ticker": "KO", "nombre": "The Coca-Cola Co.", "categoria": "CEDEAR Defensivo", "cantidad": 50.0, "precio_compra": 61.5},
        {"ticker": "JNJ", "nombre": "Johnson & Johnson", "categoria": "CEDEAR Salud", "cantidad": 18.0, "precio_compra": 152.0},
        {"ticker": "BRK-B", "nombre": "Berkshire Hathaway", "categoria": "CEDEAR Holding", "cantidad": 8.0, "precio_compra": 410.0},
        {"ticker": "GLD", "nombre": "SPDR Gold Shares", "categoria": "CEDEAR Oro", "cantidad": 12.0, "precio_compra": 220.0},
    ],
}


@dataclass
class ArgentinaFX:
    oficial: float
    blue: float
    mep: float
    ccl: float
    updated_at: str
    is_live: bool

    @property
    def brecha_ccl_oficial_pct(self) -> float:
        return ((self.ccl / self.oficial) - 1.0) * 100.0 if self.oficial > 0 else 0.0

    @property
    def canje_ccl_mep_pct(self) -> float:
        return ((self.ccl / self.mep) - 1.0) * 100.0 if self.mep > 0 else 0.0


@st.cache_data(ttl=600, show_spinner=False)
def fetch_argentina_fx() -> ArgentinaFX:
    """Fetch live Argentina exchange rates (Oficial, Blue, MEP, CCL) from DolarAPI."""
    try:
        resp = requests.get("https://dolarapi.com/v1/dolares", timeout=8)
        resp.raise_for_status()
        items = {str(d.get("casa", "")).lower(): d for d in resp.json()}

        def _venta(key: str, default: float) -> float:
            val = items.get(key, {}).get("venta")
            return float(val) if val is not None else default

        updated = str(items.get("contadoconliqui", {}).get("fechaActualizacion", ""))[:16].replace("T", " ")
        return ArgentinaFX(
            oficial=_venta("oficial", 1600.0),
            blue=_venta("blue", 1650.0),
            mep=_venta("bolsa", 1650.0),
            ccl=_venta("contadoconliqui", 1740.0),
            updated_at=updated or "En vivo",
            is_live=True,
        )
    except Exception:
        return ArgentinaFX(
            oficial=1600.0,
            blue=1650.0,
            mep=1650.0,
            ccl=1740.0,
            updated_at="Referencia offline",
            is_live=False,
        )


POPULAR_ASSETS: Dict[str, Tuple[str, str]] = {
    "AAPL": ("Apple Inc.", "Tecnología"),
    "MSFT": ("Microsoft Corp.", "Tecnología"),
    "NVDA": ("NVIDIA Corp.", "Semiconductores"),
    "GOOGL": ("Alphabet Inc.", "Tecnología"),
    "AMZN": ("Amazon.com Inc.", "Consumo / Tech"),
    "META": ("Meta Platforms", "Tecnología"),
    "TSLA": ("Tesla Inc.", "Automotriz / Tech"),
    "MELI": ("MercadoLibre Inc.", "LatAm / E-Commerce"),
    "SPY": ("SPDR S&P 500 ETF", "ETF Índice"),
    "QQQ": ("Invesco QQQ Trust", "ETF Tecnología"),
    "KO": ("The Coca-Cola Co.", "Consumo Defensivo"),
    "JNJ": ("Johnson & Johnson", "Salud"),
    "V": ("Visa Inc.", "Finanzas"),
    "JPM": ("JPMorgan Chase", "Finanzas"),
    "BRK-B": ("Berkshire Hathaway", "Holding / Finanzas"),
    "XOM": ("Exxon Mobil", "Energía"),
    "GLD": ("SPDR Gold Shares", "Oro / Refugio"),
    "YPF": ("YPF S.A. (ADR)", "Energía Argentina"),
    "GGAL": ("Grupo Financiero Galicia (ADR)", "Finanzas Argentina"),
    "PAM": ("Pampa Energía (ADR)", "Energía Argentina"),
    "BMA": ("Banco Macro (ADR)", "Finanzas Argentina"),
    "VIST": ("Vista Energy (ADR)", "Energía Argentina"),
    "NU": ("Nu Holdings", "Fintech LatAm"),
    "BTC-USD": ("Bitcoin USD", "Cripto"),
}

PERIOD_OPTIONS: Dict[str, str] = {
    "6 meses": "6mo",
    "1 año": "1y",
    "2 años": "2y",
    "3 años": "3y",
    "5 años": "5y",
}


@dataclass
class MarketDataResult:
    prices: pd.DataFrame
    benchmark: pd.Series
    missing_tickers: List[str]
    is_simulated: bool
    note: str = ""


def _extract_close_df(raw: pd.DataFrame, tickers: List[str]) -> pd.DataFrame:
    """Safely extract Close/Adj Close prices across yfinance output formats."""
    if raw is None or raw.empty:
        return pd.DataFrame()

    if isinstance(raw.columns, pd.MultiIndex):
        level0 = raw.columns.get_level_values(0).unique().tolist()
        field = "Adj Close" if "Adj Close" in level0 else ("Close" if "Close" in level0 else level0[0])
        df = raw[field].copy()
    else:
        if "Adj Close" in raw.columns:
            df = raw[["Adj Close"]].copy()
            df.columns = [tickers[0]]
        elif "Close" in raw.columns:
            df = raw[["Close"]].copy()
            df.columns = [tickers[0]]
        else:
            df = raw.copy()

    if isinstance(df, pd.Series):
        df = df.to_frame(name=tickers[0])

    df.columns = [str(c).upper().strip() for c in df.columns]
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df


def _generate_fallback_prices(
    tickers: List[str],
    benchmark_ticker: str,
    period: str,
    buy_prices: Dict[str, float] | None = None,
) -> MarketDataResult:
    """Deterministic realistic fallback if Yahoo Finance is unreachable."""
    days_map = {"6mo": 126, "1y": 252, "2y": 504, "3y": 756, "5y": 1260}
    n_days = days_map.get(period, 252)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n_days)

    rng = np.random.default_rng(42)
    market_shock = rng.normal(0.00045, 0.0095, size=n_days)
    bench_prices = pd.Series(500.0 * np.exp(np.cumsum(market_shock)), index=dates, name=benchmark_ticker)

    data = {}
    for idx, t in enumerate(tickers):
        seed_rng = np.random.default_rng(100 + idx * 17)
        beta = float(seed_rng.uniform(0.65, 1.55))
        idio = seed_rng.normal(0.00015, 0.012, size=n_days)
        rets = beta * market_shock + idio
        base_price = (buy_prices or {}).get(t, 100.0)
        start_price = max(base_price * float(seed_rng.uniform(0.82, 1.05)), 5.0)
        data[t] = start_price * np.exp(np.cumsum(rets))

    prices = pd.DataFrame(data, index=dates)
    return MarketDataResult(
        prices=prices,
        benchmark=bench_prices,
        missing_tickers=[],
        is_simulated=True,
        note="Modo offline/simulado activo: no se pudo conectar con Yahoo Finance en este momento.",
    )


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_argentina_macro_history() -> Tuple[pd.Series, pd.Series, bool]:
    """Fetch historical daily CCL (ARS/USD) and monthly INDEC IPC (%) from ArgentinaDatos."""
    try:
        r_ccl = requests.get(
            "https://api.argentinadatos.com/v1/cotizaciones/dolares/contadoconliqui",
            timeout=10,
        )
        r_ipc = requests.get(
            "https://api.argentinadatos.com/v1/finanzas/indices/inflacion",
            timeout=10,
        )
        r_ccl.raise_for_status()
        r_ipc.raise_for_status()

        ccl_df = pd.DataFrame(r_ccl.json())
        ccl_df["fecha"] = pd.to_datetime(ccl_df["fecha"])
        ccl_df["venta"] = pd.to_numeric(ccl_df["venta"], errors="coerce")
        ccl_series = (
            ccl_df.dropna(subset=["fecha", "venta"])
            .drop_duplicates(subset=["fecha"], keep="last")
            .set_index("fecha")["venta"]
            .sort_index()
        )

        ipc_df = pd.DataFrame(r_ipc.json())
        ipc_df["fecha"] = pd.to_datetime(ipc_df["fecha"])
        ipc_df["valor"] = pd.to_numeric(ipc_df["valor"], errors="coerce")
        ipc_series = (
            ipc_df.dropna(subset=["fecha", "valor"])
            .drop_duplicates(subset=["fecha"], keep="last")
            .set_index("fecha")["valor"]
            .sort_index()
        )

        return ccl_series, ipc_series, True
    except Exception:
        # Graceful synthetic fallback if API is unreachable
        dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=365 * 3, freq="D")
        ccl_series = pd.Series(np.linspace(1100.0, 1740.0, len(dates)), index=dates, name="venta")
        months = pd.date_range(end=pd.Timestamp.today().normalize(), periods=36, freq="ME")
        ipc_series = pd.Series(np.full(len(months), 2.5), index=months, name="valor")
        return ccl_series, ipc_series, False


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_market_data(
    tickers: Tuple[str, ...],
    period: str = "1y",
    benchmark_ticker: str = "SPY",
    buy_prices_tuple: Tuple[Tuple[str, float], ...] = (),
) -> MarketDataResult:
    """Download historical daily prices for tickers and benchmark."""
    clean_tickers = [t.upper().strip() for t in tickers if t and t.strip()]
    benchmark_ticker = benchmark_ticker.upper().strip()
    all_symbols = list(dict.fromkeys(clean_tickers + [benchmark_ticker]))
    buy_prices = dict(buy_prices_tuple)

    try:
        raw = yf.download(
            tickers=all_symbols,
            period=period,
            auto_adjust=True,
            progress=False,
            threads=True,
        )
        df = _extract_close_df(raw, all_symbols)
        df = df.dropna(how="all").ffill().dropna(how="all")

        if df.empty or len(df) < 5:
            return _generate_fallback_prices(clean_tickers, benchmark_ticker, period, buy_prices)

        missing = [t for t in clean_tickers if t not in df.columns or df[t].dropna().empty]
        available = [t for t in clean_tickers if t not in missing]

        if not available:
            return _generate_fallback_prices(clean_tickers, benchmark_ticker, period, buy_prices)

        prices = df[available].ffill().bfill()
        if benchmark_ticker in df.columns and not df[benchmark_ticker].dropna().empty:
            benchmark = df[benchmark_ticker].ffill().bfill().reindex(prices.index).ffill().bfill()
        else:
            benchmark = prices.mean(axis=1)

        return MarketDataResult(
            prices=prices,
            benchmark=benchmark,
            missing_tickers=missing,
            is_simulated=False,
            note="",
        )
    except Exception:
        return _generate_fallback_prices(clean_tickers, benchmark_ticker, period, buy_prices)
