"""Educational quantitative strategy backtester with realistic broker fees."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd


TRADING_DAYS = 252


@dataclass
class BacktestResult:
    strategy_name: str
    ticker: str
    total_return_pct: float
    buy_hold_return_pct: float
    sharpe_ratio: float
    buy_hold_sharpe: float
    max_drawdown_pct: float
    buy_hold_max_drawdown_pct: float
    n_trades: int
    win_rate_pct: float
    total_fee_drag_pct: float
    current_state: str  # "COMPRADO (En posición)" or "LIQUIDEZ (Fuera de mercado)"
    df: pd.DataFrame
    trades_df: pd.DataFrame


def compute_rsi(prices: pd.Series, window: int = 14) -> pd.Series:
    """Compute Wilder-style RSI."""
    delta = prices.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def _calc_sharpe(daily_ret: pd.Series) -> float:
    if len(daily_ret) < 5 or daily_ret.std(ddof=1) < 1e-12:
        return 0.0
    return float((daily_ret.mean() / daily_ret.std(ddof=1)) * np.sqrt(TRADING_DAYS))


def _calc_max_dd(equity: pd.Series) -> float:
    dd = (equity / equity.cummax() - 1.0) * 100.0
    return float(dd.min()) if not dd.empty else 0.0


def run_backtest(
    prices: pd.Series,
    ticker: str,
    strategy: str,
    params: Dict[str, float],
    fee_pct_per_side: float = 0.60,
) -> BacktestResult:
    """Run a long-only backtest with next-day execution (no look-ahead bias) and broker fees."""
    df = pd.DataFrame({"price": prices.dropna().astype(float)})
    df["ret"] = df["price"].pct_change().fillna(0.0)

    if strategy == "Cruce de Medias Móviles (SMA)":
        fast = int(params.get("fast", 20))
        slow = int(params.get("slow", 50))
        df["sma_fast"] = df["price"].rolling(fast).mean()
        df["sma_slow"] = df["price"].rolling(slow).mean()
        raw_signal = (df["sma_fast"] > df["sma_slow"]).astype(int)
        raw_signal = raw_signal.where(df["sma_slow"].notna(), 0)

    elif strategy == "RSI (Reversión a la Media)":
        rsi_win = int(params.get("rsi_window", 14))
        oversold = float(params.get("oversold", 30.0))
        overbought = float(params.get("overbought", 70.0))
        df["rsi"] = compute_rsi(df["price"], window=rsi_win)
        sig = np.zeros(len(df), dtype=int)
        in_pos = 0
        for i in range(len(df)):
            val = df["rsi"].iloc[i]
            if in_pos == 0 and val < oversold:
                in_pos = 1
            elif in_pos == 1 and val > overbought:
                in_pos = 0
            sig[i] = in_pos
        raw_signal = pd.Series(sig, index=df.index)

    else:  # "Tendencia (SMA) + Filtro RSI"
        slow = int(params.get("slow", 50))
        rsi_win = int(params.get("rsi_window", 14))
        rsi_cap = float(params.get("overbought", 75.0))
        df["sma_slow"] = df["price"].rolling(slow).mean()
        df["rsi"] = compute_rsi(df["price"], window=rsi_win)
        sig = np.zeros(len(df), dtype=int)
        in_pos = 0
        for i in range(len(df)):
            sma_v = df["sma_slow"].iloc[i]
            p_v = df["price"].iloc[i]
            r_v = df["rsi"].iloc[i]
            if pd.isna(sma_v):
                sig[i] = 0
                continue
            if in_pos == 0 and p_v > sma_v and r_v < rsi_cap:
                in_pos = 1
            elif in_pos == 1 and (p_v < sma_v or r_v > 85.0):
                in_pos = 0
            sig[i] = in_pos
        raw_signal = pd.Series(sig, index=df.index)

    # Shift signal by 1 day to avoid look-ahead bias (signal at close -> execute next bar)
    df["position"] = raw_signal.shift(1).fillna(0).astype(int)
    df["trade_action"] = df["position"].diff().fillna(0).astype(int)

    fee_rate = fee_pct_per_side / 100.0
    df["gross_ret"] = df["position"] * df["ret"]
    df["fee_cost"] = df["trade_action"].abs() * fee_rate
    df["net_ret"] = df["gross_ret"] - df["fee_cost"]

    df["equity_strategy"] = 100.0 * (1.0 + df["net_ret"]).cumprod()
    df["equity_gross"] = 100.0 * (1.0 + df["gross_ret"]).cumprod()
    df["equity_bh"] = 100.0 * (1.0 + df["ret"]).cumprod()

    # Extract trade log
    trades: List[Dict[str, object]] = []
    entry_date = None
    entry_price = 0.0
    for dt, row in df.iterrows():
        act = int(row["trade_action"])
        if act == 1:
            entry_date = dt
            entry_price = float(row["price"])
        elif act == -1 and entry_date is not None:
            exit_price = float(row["price"])
            gross_t = (exit_price / entry_price - 1.0) * 100.0
            net_t = gross_t - 2.0 * fee_pct_per_side
            trades.append(
                {
                    "Entrada": str(entry_date.date()),
                    "Precio Entrada": entry_price,
                    "Salida": str(dt.date()),
                    "Precio Salida": exit_price,
                    "Retorno Neto (%)": net_t,
                    "Estado": "Cerrada",
                }
            )
            entry_date = None

    if entry_date is not None:
        last_price = float(df["price"].iloc[-1])
        gross_t = (last_price / entry_price - 1.0) * 100.0
        net_t = gross_t - fee_pct_per_side
        trades.append(
            {
                "Entrada": str(entry_date.date()),
                "Precio Entrada": entry_price,
                "Salida": "Abierta",
                "Precio Salida": last_price,
                "Retorno Neto (%)": net_t,
                "Estado": "Abierta",
            }
        )

    trades_df = pd.DataFrame(trades)
    n_trades = len(trades_df)
    if n_trades > 0:
        win_rate = float((trades_df["Retorno Neto (%)"] > 0).mean() * 100.0)
    else:
        win_rate = 0.0

    total_ret = float(df["equity_strategy"].iloc[-1] - 100.0)
    gross_total_ret = float(df["equity_gross"].iloc[-1] - 100.0)
    bh_ret = float(df["equity_bh"].iloc[-1] - 100.0)
    fee_drag = max(gross_total_ret - total_ret, 0.0)

    current_pos = int(raw_signal.iloc[-1])
    current_state = "COMPRADO (En posición)" if current_pos == 1 else "LIQUIDEZ (Fuera de mercado)"

    return BacktestResult(
        strategy_name=strategy,
        ticker=ticker,
        total_return_pct=total_ret,
        buy_hold_return_pct=bh_ret,
        sharpe_ratio=_calc_sharpe(df["net_ret"]),
        buy_hold_sharpe=_calc_sharpe(df["ret"]),
        max_drawdown_pct=_calc_max_dd(df["equity_strategy"]),
        buy_hold_max_drawdown_pct=_calc_max_dd(df["equity_bh"]),
        n_trades=n_trades,
        win_rate_pct=win_rate,
        total_fee_drag_pct=fee_drag,
        current_state=current_state,
        df=df,
        trades_df=trades_df,
    )
