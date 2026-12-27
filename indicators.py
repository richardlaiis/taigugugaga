"""Pure vectorized pandas/numpy technical indicators (strictly causal, zero look-ahead)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute technical indicators using only data up to day T (strictly causal).

    Expects columns: ['trade_date', 'open', 'high', 'low', 'close', 'volume'].
    Optional columns: ['dividends', 'foreign_net', 'trust_net', 'dealer_net', 'inst_total_net',
                       'pe_ratio', 'pb_ratio', 'dividend_yield'].
    Returns a new DataFrame with indicator columns appended.
    """
    out = df.copy()
    if out.empty:
        return out

    if "trade_date" in out.columns:
        out = out.sort_values("trade_date").reset_index(drop=True)

    close = pd.to_numeric(out["close"], errors="coerce").astype(float)
    high = pd.to_numeric(out["high"], errors="coerce").astype(float)
    low = pd.to_numeric(out["low"], errors="coerce").astype(float)
    volume = pd.to_numeric(out["volume"], errors="coerce").astype(float)

    # Moving averages
    for window in (5, 10, 20, 60, 120, 240):
        out[f"ma{window}"] = close.rolling(window=window, min_periods=window).mean()

    # MA Bias (%)
    for window in (60, 120, 240):
        ma = out[f"ma{window}"]
        out[f"bias_{window}"] = np.where(ma > 0, ((close - ma) / ma) * 100.0, np.nan)

    # Exponential Moving Averages & MACD (12, 26, 9)
    out["ema12"] = close.ewm(span=12, adjust=False).mean()
    out["ema26"] = close.ewm(span=26, adjust=False).mean()
    out["macd"] = out["ema12"] - out["ema26"]
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    # RSI(14) using Wilder smoothing (causal EWM)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    rs = np.where(avg_loss > 0, avg_gain / avg_loss, np.where(avg_gain > 0, np.inf, 1.0))
    out["rsi14"] = np.where(np.isinf(rs), 100.0, 100.0 - (100.0 / (1.0 + rs)))
    out.loc[avg_gain.isna() | avg_loss.isna(), "rsi14"] = np.nan

    # Taiwan standard KD(9, 3, 3): RSV -> K = 2/3 prev K + 1/3 RSV, D = 2/3 prev D + 1/3 K
    low9 = low.rolling(window=9, min_periods=9).min()
    high9 = high.rolling(window=9, min_periods=9).max()
    denom = high9 - low9
    rsv = np.where(denom > 0, ((close - low9) / denom) * 100.0, 50.0)
    rsv_series = pd.Series(rsv, index=out.index)
    rsv_series[low9.isna() | high9.isna()] = np.nan

    k_vals = np.full(len(out), np.nan, dtype=float)
    d_vals = np.full(len(out), np.nan, dtype=float)
    prev_k = 50.0
    prev_d = 50.0
    for idx, val in enumerate(rsv_series.to_numpy()):
        if np.isnan(val):
            continue
        prev_k = (2.0 / 3.0) * prev_k + (1.0 / 3.0) * val
        prev_d = (2.0 / 3.0) * prev_d + (1.0 / 3.0) * prev_k
        k_vals[idx] = prev_k
        d_vals[idx] = prev_d
    out["k9"] = k_vals
    out["d9"] = d_vals

    # ATR(14)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr14"] = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()

    # Bollinger Bands (20, 2)
    std20 = close.rolling(window=20, min_periods=20).std(ddof=0)
    out["bb_mid"] = out["ma20"]
    out["bb_upper"] = out["ma20"] + 2.0 * std20
    out["bb_lower"] = out["ma20"] - 2.0 * std20

    # Volume averages & ratio (shares)
    out["vol_ma20"] = volume.rolling(window=20, min_periods=20).mean()
    out["vol_ratio"] = np.where(out["vol_ma20"] > 0, volume / out["vol_ma20"], np.nan)

    # Daily return (%)
    out["daily_return_pct"] = close.pct_change() * 100.0

    # Causal rolling 12-month (252 trading days) TTM dividend yield from historical dividends
    if "dividends" in out.columns:
        div = pd.to_numeric(out["dividends"], errors="coerce").fillna(0.0)
        ttm_div = div.rolling(window=252, min_periods=1).sum()
        out["ttm_dividends"] = ttm_div
        out["ttm_dividend_yield"] = np.where(close > 0, (ttm_div / close) * 100.0, np.nan)
    else:
        out["ttm_dividends"] = 0.0
        out["ttm_dividend_yield"] = np.nan

    # Causal consecutive institutional buying streaks (if columns exist)
    for col, streak_col in (
        ("foreign_net", "foreign_buy_streak"),
        ("trust_net", "trust_buy_streak"),
        ("inst_total_net", "inst_buy_streak"),
    ):
        if col in out.columns:
            vals = pd.to_numeric(out[col], errors="coerce").to_numpy()
            streaks = np.zeros(len(out), dtype=int)
            cur = 0
            for idx, v in enumerate(vals):
                if not np.isnan(v) and v > 0:
                    cur += 1
                else:
                    cur = 0
                streaks[idx] = cur
            out[streak_col] = streaks
        else:
            out[streak_col] = 0

    return out
