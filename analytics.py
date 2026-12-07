"""Portfolio risk, return, correlation, Monte Carlo, and diagnostic engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd


TRADING_DAYS = 252


@dataclass
class PortfolioMetrics:
    total_invested: float
    current_value: float
    total_pnl: float
    total_pnl_pct: float
    period_return_pct: float
    cagr_pct: float
    volatility_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown_pct: float
    max_drawdown_date: str
    beta: float
    alpha_pct: float
    var_95_daily_pct: float
    avg_correlation: float
    benchmark_return_pct: float
    top_holding_ticker: str
    top_holding_weight_pct: float
    top_category: str
    top_category_weight_pct: float


@dataclass
class DiagnosticItem:
    level: str  # "success", "warning", "error", "info"
    title: str
    detail: str
    recommendation: str


def compute_holdings_table(portfolio_df: pd.DataFrame, latest_prices: pd.Series) -> pd.DataFrame:
    """Compute per-position valuation, PnL, and portfolio weights."""
    df = portfolio_df.copy()
    df["ticker"] = df["ticker"].astype(str).str.upper().str.strip()
    df["cantidad"] = pd.to_numeric(df["cantidad"], errors="coerce").fillna(0.0)
    df["precio_compra"] = pd.to_numeric(df["precio_compra"], errors="coerce").fillna(0.0)
    df = df[df["ticker"].isin(latest_prices.index) & (df["cantidad"] > 0)].copy()

    df["precio_actual"] = df["ticker"].map(latest_prices.to_dict()).astype(float)
    df["valor_invertido"] = df["cantidad"] * df["precio_compra"]
    df["valor_actual"] = df["cantidad"] * df["precio_actual"]
    df["ganancia_usd"] = df["valor_actual"] - df["valor_invertido"]
    df["ganancia_pct"] = np.where(
        df["valor_invertido"] > 0,
        (df["ganancia_usd"] / df["valor_invertido"]) * 100.0,
        0.0,
    )
    total_val = df["valor_actual"].sum()
    df["peso_pct"] = np.where(total_val > 0, (df["valor_actual"] / total_val) * 100.0, 0.0)
    return df.sort_values("valor_actual", ascending=False).reset_index(drop=True)


def compute_portfolio_series(
    holdings_df: pd.DataFrame,
    prices: pd.DataFrame,
    benchmark: pd.Series,
) -> Dict[str, pd.Series | pd.DataFrame]:
    """Compute historical portfolio value, returns, benchmark comparison, and drawdown."""
    qty_map = holdings_df.groupby("ticker")["cantidad"].sum()
    common_tickers = [t for t in qty_map.index if t in prices.columns]
    aligned_prices = prices[common_tickers].dropna(how="any")

    portfolio_value = aligned_prices.mul(qty_map[common_tickers], axis=1).sum(axis=1)
    portfolio_returns = portfolio_value.pct_change().dropna()

    bench_aligned = benchmark.reindex(portfolio_value.index).ffill().bfill()
    bench_returns = bench_aligned.pct_change().dropna()

    common_idx = portfolio_returns.index.intersection(bench_returns.index)
    portfolio_returns = portfolio_returns.loc[common_idx]
    bench_returns = bench_returns.loc[common_idx]

    portfolio_norm = (portfolio_value / portfolio_value.iloc[0]) * 100.0
    bench_norm = (bench_aligned / bench_aligned.iloc[0]) * 100.0

    running_max = portfolio_value.cummax()
    drawdown = (portfolio_value / running_max - 1.0) * 100.0

    asset_returns = aligned_prices.pct_change().dropna()
    corr_matrix = asset_returns.corr()

    return {
        "portfolio_value": portfolio_value,
        "portfolio_returns": portfolio_returns,
        "bench_returns": bench_returns,
        "portfolio_norm": portfolio_norm,
        "bench_norm": bench_norm,
        "drawdown": drawdown,
        "asset_returns": asset_returns,
        "corr_matrix": corr_matrix,
    }


def compute_metrics(
    holdings_df: pd.DataFrame,
    series_bundle: Dict[str, pd.Series | pd.DataFrame],
    risk_free_rate: float = 0.0425,
) -> PortfolioMetrics:
    """Compute institutional portfolio metrics."""
    port_val: pd.Series = series_bundle["portfolio_value"]  # type: ignore[assignment]
    port_ret: pd.Series = series_bundle["portfolio_returns"]  # type: ignore[assignment]
    bench_ret: pd.Series = series_bundle["bench_returns"]  # type: ignore[assignment]
    drawdown: pd.Series = series_bundle["drawdown"]  # type: ignore[assignment]
    corr_matrix: pd.DataFrame = series_bundle["corr_matrix"]  # type: ignore[assignment]

    total_invested = float(holdings_df["valor_invertido"].sum())
    current_value = float(holdings_df["valor_actual"].sum())
    total_pnl = current_value - total_invested
    total_pnl_pct = (total_pnl / total_invested * 100.0) if total_invested > 0 else 0.0

    period_return = float((port_val.iloc[-1] / port_val.iloc[0]) - 1.0)
    n_days = max(len(port_ret), 1)
    years = n_days / TRADING_DAYS
    cagr = float((1.0 + period_return) ** (1.0 / years) - 1.0) if (1.0 + period_return) > 0 and years > 0 else 0.0

    ann_vol = float(port_ret.std(ddof=1) * np.sqrt(TRADING_DAYS)) if len(port_ret) > 1 else 0.0
    sharpe = (cagr - risk_free_rate) / ann_vol if ann_vol > 1e-9 else 0.0

    downside = port_ret[port_ret < 0]
    downside_vol = float(downside.std(ddof=1) * np.sqrt(TRADING_DAYS)) if len(downside) > 1 else 0.0
    sortino = (cagr - risk_free_rate) / downside_vol if downside_vol > 1e-9 else 0.0

    max_dd = float(drawdown.min())
    max_dd_date = str(drawdown.idxmin().date()) if not drawdown.empty else "-"

    bench_period_ret = float((1.0 + bench_ret).prod() - 1.0)
    bench_cagr = (
        float((1.0 + bench_period_ret) ** (1.0 / years) - 1.0)
        if (1.0 + bench_period_ret) > 0 and years > 0
        else 0.0
    )

    if len(port_ret) > 2 and bench_ret.var(ddof=1) > 1e-12:
        cov = float(np.cov(port_ret, bench_ret)[0, 1])
        beta = cov / float(bench_ret.var(ddof=1))
    else:
        beta = 1.0

    alpha = cagr - (risk_free_rate + beta * (bench_cagr - risk_free_rate))
    var_95 = float(np.percentile(port_ret, 5) * 100.0) if len(port_ret) > 5 else 0.0

    if corr_matrix.shape[0] > 1:
        upper = corr_matrix.values[np.triu_indices_from(corr_matrix.values, k=1)]
        avg_corr = float(np.nanmean(upper))
    else:
        avg_corr = 1.0

    top_row = holdings_df.iloc[0]
    cat_weights = holdings_df.groupby("categoria")["peso_pct"].sum().sort_values(ascending=False)
    top_cat = str(cat_weights.index[0]) if not cat_weights.empty else "Sin categoría"
    top_cat_w = float(cat_weights.iloc[0]) if not cat_weights.empty else 0.0

    return PortfolioMetrics(
        total_invested=total_invested,
        current_value=current_value,
        total_pnl=total_pnl,
        total_pnl_pct=total_pnl_pct,
        period_return_pct=period_return * 100.0,
        cagr_pct=cagr * 100.0,
        volatility_pct=ann_vol * 100.0,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        max_drawdown_pct=max_dd,
        max_drawdown_date=max_dd_date,
        beta=beta,
        alpha_pct=alpha * 100.0,
        var_95_daily_pct=var_95,
        avg_correlation=avg_corr,
        benchmark_return_pct=bench_period_ret * 100.0,
        top_holding_ticker=str(top_row["ticker"]),
        top_holding_weight_pct=float(top_row["peso_pct"]),
        top_category=top_cat,
        top_category_weight_pct=top_cat_w,
    )


def compute_asset_risk_return(
    holdings_df: pd.DataFrame,
    asset_returns: pd.DataFrame,
    risk_free_rate: float = 0.0425,
) -> pd.DataFrame:
    """Per-asset annualized return, volatility, and Sharpe ratio."""
    rows = []
    for _, row in holdings_df.iterrows():
        t = row["ticker"]
        if t not in asset_returns.columns:
            continue
        r = asset_returns[t].dropna()
        if len(r) < 5:
            continue
        ann_ret = float((1.0 + r.mean()) ** TRADING_DAYS - 1.0)
        ann_vol = float(r.std(ddof=1) * np.sqrt(TRADING_DAYS))
        sharpe = (ann_ret - risk_free_rate) / ann_vol if ann_vol > 1e-9 else 0.0
        rows.append(
            {
                "ticker": t,
                "nombre": row["nombre"],
                "categoria": row["categoria"],
                "peso_pct": float(row["peso_pct"]),
                "retorno_anual_pct": ann_ret * 100.0,
                "volatilidad_anual_pct": ann_vol * 100.0,
                "sharpe": sharpe,
            }
        )
    return pd.DataFrame(rows)


def run_monte_carlo(
    current_value: float,
    port_returns: pd.Series,
    days: int = 252,
    n_sims: int = 600,
    seed: int = 42,
) -> Dict[str, object]:
    """Simulate future portfolio trajectories using geometric Brownian motion."""
    rng = np.random.default_rng(seed)
    mu = float(port_returns.mean())
    sigma = float(port_returns.std(ddof=1))

    drift = mu - 0.5 * sigma**2
    shocks = rng.normal(drift, sigma, size=(days, n_sims))
    growth = np.exp(np.cumsum(shocks, axis=0))
    paths = np.vstack([np.full((1, n_sims), current_value), current_value * growth])

    final_vals = paths[-1, :]
    p10 = np.percentile(paths, 10, axis=1)
    p50 = np.percentile(paths, 50, axis=1)
    p90 = np.percentile(paths, 90, axis=1)

    prob_gain = float(np.mean(final_vals > current_value) * 100.0)
    return {
        "days": np.arange(days + 1),
        "p10": p10,
        "p50": p50,
        "p90": p90,
        "sample_paths": paths[:, :30],
        "final_p10": float(p10[-1]),
        "final_p50": float(p50[-1]),
        "final_p90": float(p90[-1]),
        "prob_gain": prob_gain,
    }


def generate_rule_diagnostics(metrics: PortfolioMetrics, n_assets: int) -> List[DiagnosticItem]:
    """Deterministic institutional-style portfolio health diagnostics."""
    items: List[DiagnosticItem] = []

    # 1. Single-asset concentration
    if metrics.top_holding_weight_pct >= 35.0:
        items.append(
            DiagnosticItem(
                level="error",
                title=f"Alta concentración en un solo activo ({metrics.top_holding_ticker}: {metrics.top_holding_weight_pct:.1f}%)",
                detail="Más del 35% de tu capital depende de una sola empresa/activo, lo que expone la cartera a riesgo idiosincrático elevado.",
                recommendation="Considera rebalancear gradualmente hacia un límite máximo del 20%–25% por posición individual.",
            )
        )
    elif metrics.top_holding_weight_pct >= 25.0:
        items.append(
            DiagnosticItem(
                level="warning",
                title=f"Concentración moderada en {metrics.top_holding_ticker} ({metrics.top_holding_weight_pct:.1f}%)",
                detail="Tu posición principal supera el 25% de la cartera.",
                recommendation="Monitorea resultados trimestrales y evalúa tomar ganancias parciales si supera el 30%.",
            )
        )
    else:
        items.append(
            DiagnosticItem(
                level="success",
                title=f"Buena distribución por activo (máximo {metrics.top_holding_ticker}: {metrics.top_holding_weight_pct:.1f}%)",
                detail="Ningún activo individual domina en exceso tu patrimonio.",
                recommendation="Mantén reglas claras de rebalanceo semestral o anual.",
            )
        )

    # 2. Sector concentration
    if metrics.top_category_weight_pct >= 50.0:
        items.append(
            DiagnosticItem(
                level="warning",
                title=f"Sesgo sectorial fuerte en {metrics.top_category} ({metrics.top_category_weight_pct:.1f}%)",
                detail="La mitad o más de la cartera pertenece a una misma categoría o sector.",
                recommendation="Incorpora activos descorrelacionados (consumo defensivo, salud, ETFs amplios o renta fija/oro) para amortiguar ciclos.",
            )
        )

    # 3. Correlation / Diversification
    if n_assets < 4:
        items.append(
            DiagnosticItem(
                level="warning",
                title=f"Cartera con pocos activos ({n_assets})",
                detail="Con menos de 4 posiciones es difícil reducir el riesgo específico sin usar ETFs amplios.",
                recommendation="Evalúa sumar al menos un ETF diversificado (ej. SPY) o 2–3 sectores complementarios.",
            )
        )
    elif metrics.avg_correlation >= 0.65:
        items.append(
            DiagnosticItem(
                level="warning",
                title=f"Correlación promedio alta ({metrics.avg_correlation:.2f})",
                detail="Tus activos tienden a moverse en la misma dirección, reduciendo el beneficio real de la diversificación en caídas.",
                recommendation="Busca activos con correlación menor a 0.40 respecto al núcleo actual (ej. GLD, consumo defensivo o bonos).",
            )
        )
    else:
        items.append(
            DiagnosticItem(
                level="success",
                title=f"Diversificación saludable (correlación media {metrics.avg_correlation:.2f})",
                detail="Los activos muestran comportamientos complementarios que ayudan a suavizar la volatilidad.",
                recommendation="Revisa la matriz de correlación al agregar nuevas posiciones.",
            )
        )

    # 4. Risk-adjusted return (Sharpe)
    if metrics.sharpe_ratio >= 1.2:
        items.append(
            DiagnosticItem(
                level="success",
                title=f"Excelente eficiencia riesgo-retorno (Sharpe: {metrics.sharpe_ratio:.2f})",
                detail="La cartera compensa muy bien la volatilidad asumida frente a una tasa libre de riesgo.",
                recommendation="Documenta tu estrategia actual para mantener disciplina en mercados laterales.",
            )
        )
    elif metrics.sharpe_ratio >= 0.5:
        items.append(
            DiagnosticItem(
                level="info",
                title=f"Eficiencia riesgo-retorno aceptable (Sharpe: {metrics.sharpe_ratio:.2f})",
                detail="El rendimiento ajustado por riesgo es positivo, aunque existe margen para optimizar pesos.",
                recommendation="Revisa en el gráfico Riesgo vs. Retorno qué activos aportan volatilidad sin retorno proporcional.",
            )
        )
    else:
        items.append(
            DiagnosticItem(
                level="error",
                title=f"Baja eficiencia riesgo-retorno (Sharpe: {metrics.sharpe_ratio:.2f})",
                detail="La volatilidad asumida no está siendo compensada adecuadamente en el período analizado.",
                recommendation="Evalúa rotar posiciones de alta volatilidad y bajo rendimiento hacia activos de mayor calidad o índices.",
            )
        )

    # 5. Beta & Drawdown
    if metrics.beta >= 1.35 or metrics.max_drawdown_pct <= -25.0:
        items.append(
            DiagnosticItem(
                level="warning",
                title=f"Perfil agresivo (Beta {metrics.beta:.2f} · Max Drawdown {metrics.max_drawdown_pct:.1f}%)",
                detail="Tu cartera amplifica los movimientos del mercado y puede sufrir caídas profundas en correcciones.",
                recommendation="Asegúrate de que tu horizonte sea de largo plazo (3+ años) o incorpora un colchón defensivo.",
            )
        )

    return items


@dataclass
class RealReturnAnalysis:
    nominal_ars_return_pct: float
    usd_return_pct: float
    ccl_variation_pct: float
    ipc_accumulated_pct: float
    real_return_vs_ipc_pct: float
    wallet_nominal_ars_pct: float
    wallet_real_vs_ipc_pct: float
    wallet_usd_return_pct: float
    series_df: pd.DataFrame


def compute_real_vs_nominal(
    portfolio_value_usd: pd.Series,
    ccl_history: pd.Series,
    ipc_monthly_pct: pd.Series,
    wallet_tna_pct: float = 32.0,
) -> RealReturnAnalysis:
    """Compare nominal ARS return vs INDEC inflation (IPC), CCL, USD return, and an ARS wallet."""
    idx = portfolio_value_usd.index.sort_values()
    start_dt, end_dt = idx[0], idx[-1]

    # Align daily CCL to portfolio trading days
    full_days = pd.date_range(start=min(start_dt, ccl_history.index.min()), end=end_dt, freq="D")
    ccl_daily = ccl_history.reindex(full_days).ffill().bfill().reindex(idx).ffill().bfill()

    # Build cumulative IPC index (monthly prints -> daily geometric interpolation)
    ipc_sorted = ipc_monthly_pct.sort_index()
    ipc_cum = (1.0 + ipc_sorted / 100.0).cumprod()

    # Project latest monthly inflation rate gently forward if portfolio end_dt > last INDEC print
    last_ipc_date = ipc_cum.index[-1]
    if end_dt > last_ipc_date:
        recent_rate = float(ipc_sorted.tail(3).mean()) / 100.0
        extra_months = pd.date_range(start=last_ipc_date + pd.offsets.MonthEnd(1), end=end_dt + pd.offsets.MonthEnd(1), freq="ME")
        cur_val = float(ipc_cum.iloc[-1])
        ext = {}
        for m in extra_months:
            cur_val *= 1.0 + recent_rate
            ext[m] = cur_val
        if ext:
            ipc_cum = pd.concat([ipc_cum, pd.Series(ext)])

    ipc_daily_full = ipc_cum.reindex(ipc_cum.index.union(full_days)).sort_index()
    # Log-linear interpolation for smooth compounding between monthly INDEC prints
    ipc_daily_full = np.exp(np.log(ipc_daily_full).interpolate(method="time")).ffill().bfill()
    ipc_aligned = ipc_daily_full.reindex(idx).ffill().bfill()

    # Base 100 series
    port_usd_norm = (portfolio_value_usd / portfolio_value_usd.iloc[0]) * 100.0
    ccl_norm = (ccl_daily / ccl_daily.iloc[0]) * 100.0
    ipc_norm = (ipc_aligned / ipc_aligned.iloc[0]) * 100.0

    port_ars_value = portfolio_value_usd * ccl_daily
    port_ars_norm = (port_ars_value / port_ars_value.iloc[0]) * 100.0

    # Real purchasing power of portfolio (deflated by INDEC IPC)
    port_real_norm = (port_ars_norm / ipc_norm) * 100.0

    # Simulated ARS money market / wallet (daily compounding from TNA)
    elapsed_days = (idx - idx[0]).days.astype(float)
    daily_rate = (wallet_tna_pct / 100.0) / 365.0
    wallet_ars_norm = pd.Series(100.0 * ((1.0 + daily_rate) ** elapsed_days), index=idx)
    wallet_real_norm = (wallet_ars_norm / ipc_norm) * 100.0
    wallet_usd_norm = (wallet_ars_norm / ccl_norm) * 100.0

    series_df = pd.DataFrame(
        {
            "Cartera ARS (Nominal)": port_ars_norm,
            "Inflación (IPC INDEC)": ipc_norm,
            "Dólar CCL": ccl_norm,
            "Cartera REAL (vs IPC)": port_real_norm,
            "Cartera en USD": port_usd_norm,
            "Billetera ARS (Nominal)": wallet_ars_norm,
            "Billetera REAL (vs IPC)": wallet_real_norm,
        },
        index=idx,
    )

    return RealReturnAnalysis(
        nominal_ars_return_pct=float(port_ars_norm.iloc[-1] - 100.0),
        usd_return_pct=float(port_usd_norm.iloc[-1] - 100.0),
        ccl_variation_pct=float(ccl_norm.iloc[-1] - 100.0),
        ipc_accumulated_pct=float(ipc_norm.iloc[-1] - 100.0),
        real_return_vs_ipc_pct=float(port_real_norm.iloc[-1] - 100.0),
        wallet_nominal_ars_pct=float(wallet_ars_norm.iloc[-1] - 100.0),
        wallet_real_vs_ipc_pct=float(wallet_real_norm.iloc[-1] - 100.0),
        wallet_usd_return_pct=float(wallet_usd_norm.iloc[-1] - 100.0),
        series_df=series_df,
    )
