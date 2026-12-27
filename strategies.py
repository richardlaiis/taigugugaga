"""Isolated Dual-Strategy Signal & Screening Engine for Taiwan Stocks.

Mode A (`short_term`): 1-5 trading days momentum & institutional chips.
Mode B (`long_term`): Mid/long-term dividend & value accumulation zones.
Never blend both strategies into a single score.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from indicators import compute_indicators

DEFAULT_MIN_VOLUME_SHARES = 500_000  # 500 張
DEFAULT_MIN_PRICE = 10.0


@dataclass
class DiagnosisResult:
    strategy_mode: Literal["short_term", "long_term"]
    strategy_label: str
    signal_label: str
    signal_level: Literal["bullish", "neutral", "bearish"]
    score: float
    reasons: list[str]
    key_metrics: dict[str, Any]
    risk_reminder: str


def apply_safety_filters(
    df: pd.DataFrame,
    min_volume_shares: int = DEFAULT_MIN_VOLUME_SHARES,
    min_price: float = DEFAULT_MIN_PRICE,
    security_filter: Literal["all", "stock", "etf"] = "all",
) -> pd.DataFrame:
    """Apply Taiwan market safety filters (liquidity >= 500 lots, price >= 10 TWD)."""
    if df.empty:
        return df.copy()
    out = df.copy()
    vol = pd.to_numeric(out["volume"], errors="coerce").fillna(0)
    close = pd.to_numeric(out["close"], errors="coerce").fillna(0)
    mask = (vol >= min_volume_shares) & (close >= min_price)
    if security_filter != "all" and "security_type" in out.columns:
        mask &= out["security_type"] == security_filter
    return out.loc[mask].copy()


def _fmt_lots(shares: Any) -> str:
    if shares is None or pd.isna(shares):
        return "N/A"
    return f"{int(round(float(shares) / 1000.0)):,} 張"


# =============================================================================
# Full-Market Snapshot Screeners (Stage 1)
# =============================================================================


def screen_short_term(
    snapshot_df: pd.DataFrame,
    top_n: int = 20,
    min_volume_shares: int = DEFAULT_MIN_VOLUME_SHARES,
    min_price: float = DEFAULT_MIN_PRICE,
    security_filter: Literal["all", "stock", "etf"] = "all",
) -> pd.DataFrame:
    """Screen full-market snapshot for Mode A (Short-Term Momentum) Top N."""
    filtered = apply_safety_filters(
        snapshot_df,
        min_volume_shares=min_volume_shares,
        min_price=min_price,
        security_filter=security_filter,
    )
    if filtered.empty:
        return filtered

    records: list[dict[str, Any]] = []
    for row in filtered.to_dict(orient="records"):
        close = float(row["close"])
        open_p = float(row["open"]) if pd.notna(row.get("open")) else close
        high = float(row["high"]) if pd.notna(row.get("high")) else close
        low = float(row["low"]) if pd.notna(row.get("low")) else close
        change_pct = float(row["change_pct"]) if pd.notna(row.get("change_pct")) else 0.0
        vol = int(row["volume"]) if pd.notna(row.get("volume")) else 0
        f_net = float(row["foreign_net"]) if pd.notna(row.get("foreign_net")) else np.nan
        t_net = float(row["trust_net"]) if pd.notna(row.get("trust_net")) else np.nan
        inst_net = float(row["inst_total_net"]) if pd.notna(row.get("inst_total_net")) else np.nan

        # Avoid already-locked limit-up stocks that cannot be filled cleanly
        if high == open_p and change_pct >= 9.5:
            continue

        score = 0.0
        reasons: list[str] = []

        # 1. Price momentum (max 35)
        if 1.5 <= change_pct <= 7.5:
            score += 25.0
            reasons.append(f"價量強勢上漲 +{change_pct:.2f}%")
        elif 0.3 <= change_pct < 1.5:
            score += 14.0
            reasons.append(f"溫和走強 +{change_pct:.2f}%")
        elif 7.5 < change_pct < 9.5:
            score += 18.0
            reasons.append(f"大漲逼近漲停 +{change_pct:.2f}%（留意追高風險）")
        elif change_pct < 0:
            score -= 10.0

        day_range = high - low
        close_pos = (close - low) / day_range if day_range > 0 else 0.5
        if close > open_p and close_pos >= 0.75:
            score += 10.0
            reasons.append("收盤站上當日高檔區（實體紅K）")
        elif close > open_p:
            score += 5.0

        # 2. Liquidity / Volume activity (max 20)
        lots = vol / 1000.0
        if lots >= 10_000:
            score += 20.0
            reasons.append(f"成交量充沛 {int(lots):,} 張")
        elif lots >= 3_000:
            score += 14.0
            reasons.append(f"量能活絡 {int(lots):,} 張")
        elif lots >= 1_000:
            score += 8.0

        # 3. Institutional chips (max 45)
        has_inst = not (np.isnan(f_net) and np.isnan(t_net) and np.isnan(inst_net))
        if has_inst:
            if not np.isnan(t_net) and t_net > 0:
                t_pts = 20.0 if t_net >= 500_000 else 13.0
                score += t_pts
                reasons.append(f"投信買超 {_fmt_lots(t_net)}")
            if not np.isnan(f_net) and f_net > 0:
                f_pts = 15.0 if f_net >= 1_000_000 else 9.0
                score += f_pts
                reasons.append(f"外資買超 {_fmt_lots(f_net)}")
            if not np.isnan(inst_net) and inst_net > 0:
                score += 10.0
            elif not np.isnan(inst_net) and inst_net < 0:
                score -= 10.0
        else:
            # Re-scale price/volume score if institutional snapshot not yet published
            score = min(100.0, score * (100.0 / 55.0))
            reasons.append("盤後法人資料尚未公布（純價量初篩）")

        score = float(np.clip(score, 0.0, 100.0))
        if not reasons:
            reasons.append("符合流動性與股價門檻")

        signal_label = "短線偏多" if score >= 65 else ("動能觀察" if score >= 45 else "動能偏弱")
        row_out = dict(row)
        row_out["score"] = round(score, 1)
        row_out["signal_label"] = signal_label
        row_out["reasons"] = "、".join(reasons[:4])
        records.append(row_out)

    if not records:
        return pd.DataFrame(columns=list(snapshot_df.columns) + ["score", "signal_label", "reasons"])

    res = pd.DataFrame(records)
    res = res.sort_values(["score", "inst_total_net", "volume"], ascending=[False, False, False], na_position="last")
    return res.head(top_n).reset_index(drop=True)


def screen_long_term(
    snapshot_df: pd.DataFrame,
    top_n: int = 20,
    min_volume_shares: int = DEFAULT_MIN_VOLUME_SHARES,
    min_price: float = DEFAULT_MIN_PRICE,
    security_filter: Literal["all", "stock", "etf"] = "all",
    revenue_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Screen full-market snapshot for Mode B (Mid/Long-Term Dividend & Value) Top N.

    Uses today's snapshot valuation & latest monthly revenue ONLY for today's screener
    (never backfilled into historical backtests).
    """
    filtered = apply_safety_filters(
        snapshot_df,
        min_volume_shares=min_volume_shares,
        min_price=min_price,
        security_filter=security_filter,
    )
    if filtered.empty:
        return filtered

    rev_lookup: dict[str, dict[str, Any]] = {}
    if revenue_df is not None and not revenue_df.empty and "stock_id" in revenue_df.columns:
        for r in revenue_df.to_dict(orient="records"):
            rev_lookup[str(r["stock_id"]).strip()] = r

    records: list[dict[str, Any]] = []
    for row in filtered.to_dict(orient="records"):
        sec_type = str(row.get("security_type", "stock"))
        sid = str(row.get("stock_id", "")).strip()
        div_yield = float(row["dividend_yield"]) if pd.notna(row.get("dividend_yield")) else np.nan
        pe = float(row["pe_ratio"]) if pd.notna(row.get("pe_ratio")) else np.nan
        pb = float(row["pb_ratio"]) if pd.notna(row.get("pb_ratio")) else np.nan
        change_pct = float(row["change_pct"]) if pd.notna(row.get("change_pct")) else 0.0
        vol = int(row["volume"]) if pd.notna(row.get("volume")) else 0

        rev_info = rev_lookup.get(sid)
        rev_yoy = float(rev_info["yoy_pct"]) if (rev_info and pd.notna(rev_info.get("yoy_pct"))) else np.nan

        # Skip common stocks with no valuation data at all
        if sec_type == "stock" and np.isnan(div_yield) and np.isnan(pe):
            continue

        score = 0.0
        reasons: list[str] = []

        # 1. Dividend Yield (max 45)
        if not np.isnan(div_yield):
            if div_yield >= 6.0:
                score += 45.0
                reasons.append(f"高殖利率 {div_yield:.2f}%")
            elif div_yield >= 5.0:
                score += 36.0
                reasons.append(f"優質殖利率 {div_yield:.2f}%")
            elif div_yield >= 4.0:
                score += 25.0
                reasons.append(f"穩健殖利率 {div_yield:.2f}%")
            elif div_yield >= 3.0:
                score += 12.0
                reasons.append(f"殖利率 {div_yield:.2f}%")
        elif sec_type == "etf":
            # ETFs often lack TWSE BWIBBU rows; give neutral base so liquid ETFs can be diagnosed
            score += 28.0
            reasons.append("ETF（點擊查看 12 個月配息殖利率）")

        # 2. P/E Valuation (max 25)
        if not np.isnan(pe):
            if 0 < pe <= 12.0:
                score += 25.0
                reasons.append(f"低本益比 {pe:.1f} 倍")
            elif 12.0 < pe <= 16.0:
                score += 18.0
                reasons.append(f"合理本益比 {pe:.1f} 倍")
            elif 16.0 < pe <= 22.0:
                score += 10.0
            elif pe > 35.0:
                score -= 10.0
                reasons.append(f"本益比偏高 ({pe:.1f} 倍)")
        elif sec_type == "etf":
            score += 12.0

        # 3. P/B Valuation (max 15)
        if not np.isnan(pb):
            if 0 < pb <= 1.2:
                score += 15.0
                reasons.append(f"低股價淨值比 P/B {pb:.2f}")
            elif 1.2 < pb <= 1.8:
                score += 10.0
                reasons.append(f"合理 P/B {pb:.2f}")
            elif pb > 3.5:
                score -= 5.0
        elif sec_type == "etf":
            score += 8.0

        # 4. Stability, Liquidity & Monthly Revenue YoY (max 15 + revenue adjustment)
        if -3.0 <= change_pct <= 2.0:
            score += 10.0
            if change_pct < -0.5:
                reasons.append(f"溫和拉回 {change_pct:.2f}% 適合觀察")
        elif change_pct > 5.0:
            score -= 8.0
            reasons.append("單日大漲，留意追高")

        if vol >= 2_000_000:
            score += 5.0

        if sec_type == "stock" and not np.isnan(rev_yoy):
            if rev_yoy >= 15.0:
                score += 6.0
                reasons.append(f"最新月營收 YoY +{rev_yoy:.1f}%")
            elif rev_yoy <= -20.0:
                score -= 15.0
                reasons.append(f"月營收驟減 {rev_yoy:.1f}%")

        score = float(np.clip(score, 0.0, 100.0))
        if not reasons:
            reasons.append("符合基本流動性門檻")

        signal_label = "存股首選" if score >= 70 else ("價值觀察" if score >= 50 else "暫不建議")
        row_out = dict(row)
        row_out["rev_yoy_pct"] = round(rev_yoy, 2) if not np.isnan(rev_yoy) else np.nan
        row_out["score"] = round(score, 1)
        row_out["signal_label"] = signal_label
        row_out["reasons"] = "、".join(reasons[:4])
        records.append(row_out)

    if not records:
        return pd.DataFrame(columns=list(snapshot_df.columns) + ["rev_yoy_pct", "score", "signal_label", "reasons"])

    res = pd.DataFrame(records)
    res = res.sort_values(["score", "dividend_yield", "volume"], ascending=[False, False, False], na_position="last")
    return res.head(top_n).reset_index(drop=True)


# =============================================================================
# Historical Signal Generators (Strictly Causal, Zero Look-Ahead)
# =============================================================================


def generate_short_term_signals(
    df: pd.DataFrame,
    entry_score_threshold: float = 65.0,
    min_volume_shares: int = DEFAULT_MIN_VOLUME_SHARES,
    min_price: float = DEFAULT_MIN_PRICE,
) -> pd.DataFrame:
    """Generate strictly causal Mode A (`short_term`) daily score & signal (-1, 0, 1).

    Only uses columns up to day T. Safe for backtesting with zero look-ahead bias.
    """
    out = compute_indicators(df)
    if out.empty:
        out["strategy_score"] = pd.Series(dtype=float)
        out["signal"] = pd.Series(dtype=int)
        return out

    close = out["close"].astype(float)
    open_p = out["open"].astype(float)
    prev_close = close.shift(1)
    ma5 = out["ma5"]
    ma10 = out["ma10"]
    ma20 = out["ma20"]
    vol_ma20 = out["vol_ma20"]
    vol_ratio = out["vol_ratio"]
    k9 = out["k9"]
    d9 = out["d9"]
    rsi14 = out["rsi14"]
    macd_hist = out["macd_hist"]

    has_inst_series = (
        out["inst_total_net"].notna()
        if "inst_total_net" in out.columns
        else pd.Series(False, index=out.index)
    )
    f_streak = out["foreign_buy_streak"] if "foreign_buy_streak" in out.columns else pd.Series(0, index=out.index)
    t_streak = out["trust_buy_streak"] if "trust_buy_streak" in out.columns else pd.Series(0, index=out.index)
    inst_net = (
        pd.to_numeric(out["inst_total_net"], errors="coerce")
        if "inst_total_net" in out.columns
        else pd.Series(np.nan, index=out.index)
    )

    # Price-volume & indicator core score (max 75)
    core_score = pd.Series(0.0, index=out.index)

    # Short MA alignment (max 25)
    core_score += np.where((close > ma5) & (ma5 > ma10), 15.0, np.where(close > ma5, 8.0, 0.0))
    core_score += np.where(close > ma20, 10.0, 0.0)

    # Volume-price breakout (max 25)
    price_up = (close > prev_close) & (close >= open_p)
    core_score += np.where(price_up & (vol_ratio >= 1.5), 25.0, np.where(price_up & (vol_ratio >= 1.1), 15.0, np.where(close > prev_close, 6.0, 0.0)))

    # KD & RSI momentum (max 25)
    core_score += np.where((k9 > d9) & (k9 >= 25) & (k9 <= 82), 13.0, 0.0)
    core_score += np.where((rsi14 >= 50) & (rsi14 <= 75), 8.0, 0.0)
    core_score += np.where(macd_hist > 0, 4.0, 0.0)

    # Institutional chips bonus (max 25 when available)
    inst_score = pd.Series(0.0, index=out.index)
    inst_score += np.where(t_streak >= 2, 12.0, np.where(t_streak >= 1, 6.0, 0.0))
    inst_score += np.where(f_streak >= 2, 8.0, np.where(f_streak >= 1, 4.0, 0.0))
    inst_score += np.where(inst_net > 0, 5.0, np.where(inst_net < 0, -8.0, 0.0))

    # If day T has institutional data -> core(75) + inst(25); else scale core(75) -> 100
    total_score = np.where(
        has_inst_series,
        core_score + inst_score,
        core_score * (100.0 / 75.0),
    )
    total_score = np.clip(total_score, 0.0, 100.0)
    out["strategy_score"] = np.round(total_score, 1)

    # Safety filter on day T (20-day avg volume >= 500k shares, close >= 10)
    safety_ok = (vol_ma20 >= min_volume_shares) & (close >= min_price) & ma20.notna() & k9.notna()

    # Signals
    buy_cond = safety_ok & (out["strategy_score"] >= entry_score_threshold) & (close > ma5)
    # Exit when breaking below MA10 or breaking MA5 with KD death cross
    sell_cond = (
        ma10.notna()
        & (
            (close < ma10)
            | ((close < ma5) & (k9 < d9))
        )
    )

    out["signal"] = 0
    out.loc[sell_cond, "signal"] = -1
    out.loc[buy_cond, "signal"] = 1
    return out


def generate_long_term_signals(
    df: pd.DataFrame,
    min_volume_shares: int = DEFAULT_MIN_VOLUME_SHARES,
    min_price: float = DEFAULT_MIN_PRICE,
) -> pd.DataFrame:
    """Generate strictly causal Mode B (`long_term`) daily score & zone signals (-1, 0, 1).

    CRITICAL ANTI-LOOK-AHEAD:
    - NEVER accepts or backfills today's `market_daily_snapshot` valuation!
    - Uses ONLY historical columns already present on day T (`pe_ratio`, `dividend_yield`)
      or causal rolling 252-day TTM dividend yield (`ttm_dividend_yield`) + 60/120-day MA bias.
    """
    out = compute_indicators(df)
    if out.empty:
        out["strategy_score"] = pd.Series(dtype=float)
        out["zone"] = pd.Series(dtype=str)
        out["signal"] = pd.Series(dtype=int)
        return out

    close = out["close"].astype(float)
    ma60 = out["ma60"]
    ma120 = out["ma120"]
    bias_60 = out["bias_60"]
    bias_120 = out["bias_120"]
    rsi14 = out["rsi14"]
    vol_ma20 = out["vol_ma20"]

    # Historical causal dividend yield: prefer historical FinMind dividend_yield on day T if available,
    # otherwise fall back strictly to causal rolling 252-day TTM dividend yield.
    hist_yield = (
        pd.to_numeric(out["dividend_yield"], errors="coerce")
        if "dividend_yield" in out.columns
        else pd.Series(np.nan, index=out.index)
    )
    ttm_yield = pd.to_numeric(out["ttm_dividend_yield"], errors="coerce")
    causal_yield = hist_yield.combine_first(ttm_yield)
    out["causal_dividend_yield"] = causal_yield

    # Historical causal P/E percentile (expanding window up to day T, min 60 observations)
    hist_pe = (
        pd.to_numeric(out["pe_ratio"], errors="coerce")
        if "pe_ratio" in out.columns
        else pd.Series(np.nan, index=out.index)
    )
    pe_pct = pd.Series(np.nan, index=out.index)
    valid_pe = hist_pe.where(hist_pe > 0)
    pe_vals = valid_pe.to_numpy()
    past_vals: list[float] = []
    pct_arr = np.full(len(out), np.nan, dtype=float)
    for idx, v in enumerate(pe_vals):
        if not np.isnan(v):
            past_vals.append(float(v))
            if len(past_vals) >= 60:
                arr = np.asarray(past_vals)
                pct_arr[idx] = float(np.mean(arr <= v) * 100.0)
    pe_pct[:] = pct_arr
    out["pe_percentile"] = pe_pct

    # Score (0-100): Pullback / Bias (max 50) + Causal Yield (max 30) + Historical P/E (max 20)
    score = pd.Series(0.0, index=out.index)

    # 1. 60/120 MA Bias pullback score (max 50)
    score += np.where(
        bias_60 <= -5.0,
        35.0,
        np.where(bias_60 <= -2.0, 26.0, np.where(bias_60 <= 3.0, 14.0, np.where(bias_60 >= 12.0, -15.0, 4.0))),
    )
    score += np.where(
        bias_120 <= -2.0,
        15.0,
        np.where(bias_120 <= 3.0, 8.0, np.where(bias_120 >= 20.0, -10.0, 0.0)),
    )

    # 2. Causal Dividend Yield (max 30)
    score += np.where(
        causal_yield >= 5.5,
        30.0,
        np.where(
            causal_yield >= 4.0,
            24.0,
            np.where(causal_yield >= 2.5, 16.0, np.where(causal_yield > 0, 8.0, 12.0)),
        ),
    )

    # 3. Historical P/E percentile or neutral default (max 20)
    has_pe = valid_pe.notna()
    score += np.where(
        pe_pct.notna(),
        np.where(pe_pct <= 35.0, 20.0, np.where(pe_pct <= 60.0, 12.0, np.where(pe_pct >= 85.0, -5.0, 5.0))),
        np.where(
            has_pe,
            np.where(valid_pe <= 15.0, 18.0, np.where(valid_pe <= 22.0, 10.0, 2.0)),
            10.0,  # neutral for ETFs or stocks without FinMind PER
        ),
    )

    out["strategy_score"] = np.round(np.clip(score, 0.0, 100.0), 1)

    safety_ok = (vol_ma20 >= min_volume_shares) & (close >= min_price) & ma60.notna()

    # Zones:
    # Overheated: bias_60 >= +12% OR bias_120 >= +20% (with RSI >= 70 confirmation)
    overheated = ma60.notna() & (
        (bias_60 >= 12.0)
        | (ma120.notna() & (bias_120 >= 20.0))
        | ((bias_60 >= 9.0) & (rsi14 >= 75.0))
    )
    # Accumulation / Pullback zone: bias_60 <= -2.5% OR close <= ma120 (when not overheated)
    accumulate = safety_ok & (~overheated) & (
        (bias_60 <= -2.5)
        | (ma120.notna() & (close <= ma120 * 1.005))
    ) & (out["strategy_score"] >= 58.0)

    zone = np.where(overheated, "過熱警戒區", np.where(accumulate, "分批加碼區", "合理持有區"))
    out["zone"] = zone
    out["signal"] = 0
    out.loc[accumulate, "signal"] = 1
    out.loc[overheated, "signal"] = -1
    return out


# =============================================================================
# Explainable Today Diagnosis Cards (UI)
# =============================================================================


def diagnose_short_term(
    df_with_signals: pd.DataFrame,
    snapshot_row: dict[str, Any] | None = None,
) -> DiagnosisResult:
    """Produce explainable Mode A diagnosis card from latest history + today's snapshot."""
    if df_with_signals.empty:
        return DiagnosisResult(
            strategy_mode="short_term",
            strategy_label="短線／隔日沖動能",
            signal_label="資料不足",
            signal_level="neutral",
            score=0.0,
            reasons=["尚無足夠歷史日 K 資料可供診斷"],
            key_metrics={},
            risk_reminder="請先抓取個股近 3 年歷史資料後再行評估。",
        )

    last = df_with_signals.iloc[-1]
    close = float(last["close"])
    ma5 = float(last["ma5"]) if pd.notna(last.get("ma5")) else np.nan
    ma10 = float(last["ma10"]) if pd.notna(last.get("ma10")) else np.nan
    ma20 = float(last["ma20"]) if pd.notna(last.get("ma20")) else np.nan
    vol_ma20 = float(last["vol_ma20"]) if pd.notna(last.get("vol_ma20")) else 0.0
    vol_ratio = float(last["vol_ratio"]) if pd.notna(last.get("vol_ratio")) else np.nan
    k9 = float(last["k9"]) if pd.notna(last.get("k9")) else np.nan
    d9 = float(last["d9"]) if pd.notna(last.get("d9")) else np.nan
    rsi14 = float(last["rsi14"]) if pd.notna(last.get("rsi14")) else np.nan
    score = float(last.get("strategy_score", 0.0))
    sig = int(last.get("signal", 0))

    reasons: list[str] = []
    if vol_ma20 < DEFAULT_MIN_VOLUME_SHARES:
        reasons.append(f"流動性提醒：20 日均量僅 {int(vol_ma20 / 1000):,} 張（低於 500 張安全門檻，零股滑價風險偏高）")
    if close < DEFAULT_MIN_PRICE:
        reasons.append(f"價格提醒：股價 {close:.2f} 元低於 10 元安全下限")

    if not np.isnan(ma5) and not np.isnan(ma10):
        if close > ma5 > ma10:
            reasons.append(f"站上 5 日線 ({ma5:.2f}) 且短均線多頭排列 (MA5 > MA10)")
        elif close > ma5:
            reasons.append(f"收盤站上 5 日線 ({ma5:.2f})")
        else:
            reasons.append(f"收盤跌破 5 日線 ({ma5:.2f})，短線動能轉弱")

    if not np.isnan(ma20):
        reasons.append(f"股價位於 20 日月線 ({ma20:.2f}) {'上方' if close >= ma20 else '下方'}")

    if not np.isnan(vol_ratio):
        if vol_ratio >= 1.5:
            reasons.append(f"成交量放大至 20 日均量的 {vol_ratio:.2f} 倍（量價突破）")
        elif vol_ratio < 0.7:
            reasons.append(f"成交量萎縮（量比 {vol_ratio:.2f} 倍）")

    if not np.isnan(k9) and not np.isnan(d9):
        kd_state = "黃金交叉／偏多" if k9 > d9 else "死亡交叉／偏弱"
        reasons.append(f"KD 指標 K={k9:.1f} / D={d9:.1f}（{kd_state}）")
    if not np.isnan(rsi14):
        reasons.append(f"RSI(14) = {rsi14:.1f}")

    # Institutional chips from history streak or today's snapshot
    t_streak = int(last.get("trust_buy_streak", 0) or 0)
    f_streak = int(last.get("foreign_buy_streak", 0) or 0)
    if t_streak >= 2:
        reasons.append(f"投信連續買超 {t_streak} 個交易日")
    if f_streak >= 2:
        reasons.append(f"外資連續買超 {f_streak} 個交易日")
    if snapshot_row:
        if pd.notna(snapshot_row.get("trust_net")) and float(snapshot_row["trust_net"]) != 0:
            t_net = float(snapshot_row["trust_net"])
            reasons.append(f"最新快照投信{'買超' if t_net > 0 else '賣超'} {_fmt_lots(abs(t_net))}")
        if pd.notna(snapshot_row.get("foreign_net")) and float(snapshot_row["foreign_net"]) != 0:
            f_net = float(snapshot_row["foreign_net"])
            reasons.append(f"最新快照外資{'買超' if f_net > 0 else '賣超'} {_fmt_lots(abs(f_net))}")

    if sig == 1:
        signal_label = "偏多買進（T+1 開盤觀察）"
        level: Literal["bullish", "neutral", "bearish"] = "bullish"
    elif sig == -1:
        signal_label = "轉弱減碼／停損警戒"
        level = "bearish"
    else:
        signal_label = "中性觀望"
        level = "neutral"

    return DiagnosisResult(
        strategy_mode="short_term",
        strategy_label="短線／隔日沖動能",
        signal_label=signal_label,
        signal_level=level,
        score=round(score, 1),
        reasons=reasons,
        key_metrics={
            "最新收盤": f"{close:.2f}",
            "MA5 / MA20": f"{ma5:.2f} / {ma20:.2f}" if not (np.isnan(ma5) or np.isnan(ma20)) else "N/A",
            "量比 (vs 20日)": f"{vol_ratio:.2f}x" if not np.isnan(vol_ratio) else "N/A",
            "20日均量": _fmt_lots(vol_ma20),
            "KD (9)": f"{k9:.1f} / {d9:.1f}" if not (np.isnan(k9) or np.isnan(d9)) else "N/A",
            "RSI (14)": f"{rsi14:.1f}" if not np.isnan(rsi14) else "N/A",
        },
        risk_reminder="短線部位建議嚴控單筆上限 20%（4 萬元），嚴守 -5% 移動停損與 1–5 日出場紀律，並留意隔日開盤跳空與零股滑價風險。",
    )


def evaluate_monthly_revenue(
    rev_df: pd.DataFrame | None,
    security_type: str = "stock",
    consecutive_neg_months: int = 3,
    single_month_drop_pct: float = -20.0,
) -> dict[str, Any]:
    """Evaluate monthly revenue YoY health & deterioration alerts for Mode B (`long_term`).

    ETFs are automatically skipped (`applicable=False`).
    """
    if security_type == "etf":
        return {
            "applicable": False,
            "alert": False,
            "severity": "none",
            "penalty": 0.0,
            "bonus": 0.0,
            "latest_ym": None,
            "latest_yoy": None,
            "latest_mom": None,
            "latest_cum_yoy": None,
            "neg_yoy_streak": 0,
            "pos_yoy_streak": 0,
            "summary": "ETF 無月營收數據（自動略過月營收檢核）",
        }

    if rev_df is None or rev_df.empty or "yoy_pct" not in rev_df.columns:
        return {
            "applicable": True,
            "alert": False,
            "severity": "none",
            "penalty": 0.0,
            "bonus": 0.0,
            "latest_ym": None,
            "latest_yoy": None,
            "latest_mom": None,
            "latest_cum_yoy": None,
            "neg_yoy_streak": 0,
            "pos_yoy_streak": 0,
            "summary": "尚無歷史月營收資料",
        }

    ordered = rev_df.sort_values("year_month").reset_index(drop=True)
    yoy_series = pd.to_numeric(ordered["yoy_pct"], errors="coerce")
    valid = ordered[yoy_series.notna()].copy()
    if valid.empty:
        return {
            "applicable": True,
            "alert": False,
            "severity": "none",
            "penalty": 0.0,
            "bonus": 0.0,
            "latest_ym": str(ordered["year_month"].iloc[-1]),
            "latest_yoy": None,
            "latest_mom": None,
            "latest_cum_yoy": None,
            "neg_yoy_streak": 0,
            "pos_yoy_streak": 0,
            "summary": "月營收尚缺完整年增率資料",
        }

    last = valid.iloc[-1]
    latest_ym = str(last["year_month"])
    latest_yoy = float(last["yoy_pct"])
    latest_mom = float(last["mom_pct"]) if pd.notna(last.get("mom_pct")) else None
    latest_cum_yoy = float(last["cum_yoy_pct"]) if pd.notna(last.get("cum_yoy_pct")) else None

    yoy_vals = pd.to_numeric(valid["yoy_pct"], errors="coerce").to_numpy()
    neg_streak = 0
    for v in reversed(yoy_vals):
        if v < 0:
            neg_streak += 1
        else:
            break

    pos_streak = 0
    for v in reversed(yoy_vals):
        if v > 0:
            pos_streak += 1
        else:
            break

    consec_trigger = neg_streak >= consecutive_neg_months
    steep_trigger = latest_yoy <= single_month_drop_pct

    if consec_trigger or steep_trigger:
        parts = []
        if consec_trigger:
            parts.append(f"連續 {neg_streak} 個月 YoY 負成長")
        if steep_trigger:
            parts.append(f"最新 {latest_ym} 單月 YoY 驟降 {latest_yoy:+.1f}%（低於 {single_month_drop_pct:.0f}% 警戒線）")
        else:
            parts.append(f"最新 {latest_ym} YoY 為 {latest_yoy:+.1f}%")
        severity = "high" if (steep_trigger or (consec_trigger and latest_yoy <= -10.0)) else "medium"
        penalty = 20.0 if severity == "high" else 14.0
        return {
            "applicable": True,
            "alert": True,
            "severity": severity,
            "penalty": penalty,
            "bonus": 0.0,
            "latest_ym": latest_ym,
            "latest_yoy": round(latest_yoy, 2),
            "latest_mom": round(latest_mom, 2) if latest_mom is not None else None,
            "latest_cum_yoy": round(latest_cum_yoy, 2) if latest_cum_yoy is not None else None,
            "neg_yoy_streak": neg_streak,
            "pos_yoy_streak": pos_streak,
            "summary": "；".join(parts),
        }

    bonus = 0.0
    if latest_yoy >= 15.0 or (pos_streak >= 3 and latest_yoy >= 5.0):
        bonus = 6.0
        summary = f"最新 {latest_ym} 月營收 YoY {latest_yoy:+.1f}%（連續 {pos_streak} 個月正成長，基本面穩健）"
    elif latest_yoy >= 0:
        bonus = 2.0
        summary = f"最新 {latest_ym} 月營收 YoY {latest_yoy:+.1f}%（維持正成長）"
    else:
        summary = f"最新 {latest_ym} 月營收 YoY {latest_yoy:+.1f}%（已連減 {neg_streak} 個月，未達惡化警示門檻）"

    return {
        "applicable": True,
        "alert": False,
        "severity": "none",
        "penalty": 0.0,
        "bonus": bonus,
        "latest_ym": latest_ym,
        "latest_yoy": round(latest_yoy, 2),
        "latest_mom": round(latest_mom, 2) if latest_mom is not None else None,
        "latest_cum_yoy": round(latest_cum_yoy, 2) if latest_cum_yoy is not None else None,
        "neg_yoy_streak": neg_streak,
        "pos_yoy_streak": pos_streak,
        "summary": summary,
    }


def diagnose_long_term(
    df_with_signals: pd.DataFrame,
    snapshot_row: dict[str, Any] | None = None,
    revenue_df: pd.DataFrame | None = None,
    security_type: str = "stock",
    rev_consecutive_neg_months: int = 3,
    rev_single_drop_pct: float = -20.0,
) -> DiagnosisResult:
    """Produce explainable Mode B diagnosis card (uses today's snapshot valuation & revenue ONLY for today's card)."""
    if df_with_signals.empty:
        return DiagnosisResult(
            strategy_mode="long_term",
            strategy_label="中長線存股／價值配置",
            signal_label="資料不足",
            signal_level="neutral",
            score=0.0,
            reasons=["尚無足夠歷史日 K 資料可供診斷"],
            key_metrics={},
            risk_reminder="請先抓取個股近 3 年歷史資料後再行評估。",
        )

    last = df_with_signals.iloc[-1]
    close = float(last["close"])
    ma60 = float(last["ma60"]) if pd.notna(last.get("ma60")) else np.nan
    ma120 = float(last["ma120"]) if pd.notna(last.get("ma120")) else np.nan
    ma240 = float(last["ma240"]) if pd.notna(last.get("ma240")) else np.nan
    bias_60 = float(last["bias_60"]) if pd.notna(last.get("bias_60")) else np.nan
    bias_120 = float(last["bias_120"]) if pd.notna(last.get("bias_120")) else np.nan
    ttm_yield = float(last["ttm_dividend_yield"]) if pd.notna(last.get("ttm_dividend_yield")) else np.nan
    pe_pct = float(last["pe_percentile"]) if pd.notna(last.get("pe_percentile")) else np.nan

    # Today's snapshot valuation allowed ONLY in today's diagnosis card
    snap_yield = (
        float(snapshot_row["dividend_yield"])
        if snapshot_row and pd.notna(snapshot_row.get("dividend_yield"))
        else np.nan
    )
    snap_pe = (
        float(snapshot_row["pe_ratio"])
        if snapshot_row and pd.notna(snapshot_row.get("pe_ratio"))
        else np.nan
    )
    snap_pb = (
        float(snapshot_row["pb_ratio"])
        if snapshot_row and pd.notna(snapshot_row.get("pb_ratio"))
        else np.nan
    )

    display_yield = snap_yield if not np.isnan(snap_yield) else ttm_yield
    yield_source = "官方快照" if not np.isnan(snap_yield) else "近 12 個月配息估算"

    zone = str(last.get("zone", "合理持有區"))
    score = float(last.get("strategy_score", 50.0))

    # Enhance today's card score lightly with today's official snapshot valuation if available
    if not np.isnan(snap_yield) and snap_yield >= 5.0:
        score = min(100.0, score + 5.0)
    if not np.isnan(snap_pe) and 0 < snap_pe <= 15.0:
        score = min(100.0, score + 4.0)

    # Evaluate monthly revenue YoY health (non-ETF)
    rev_eval = evaluate_monthly_revenue(
        revenue_df,
        security_type=security_type,
        consecutive_neg_months=rev_consecutive_neg_months,
        single_month_drop_pct=rev_single_drop_pct,
    )
    if rev_eval["alert"]:
        score = max(0.0, score - float(rev_eval["penalty"]))
    elif rev_eval["bonus"] > 0:
        score = min(100.0, score + float(rev_eval["bonus"]))

    reasons: list[str] = []
    if rev_eval["alert"]:
        reasons.append(f"基本面惡化警示：{rev_eval['summary']}（已扣減長線評分 -{rev_eval['penalty']:.0f} 分，建議先查明營收衰退原因再決定是否加碼）")
    elif rev_eval["applicable"] and rev_eval["latest_yoy"] is not None:
        reasons.append(f"月營收動能：{rev_eval['summary']}")

    if not np.isnan(bias_60):
        if bias_60 <= -2.5:
            reasons.append(f"季線 (60日) 乖離 {bias_60:.2f}%，落於回檔分批加碼區")
        elif bias_60 >= 12.0:
            reasons.append(f"季線 (60日) 正乖離達 +{bias_60:.2f}%，進入過熱警戒區")
        else:
            reasons.append(f"季線 (60日) 乖離 {bias_60:+.2f}%，處於合理持有區間")

    if not np.isnan(bias_120):
        reasons.append(f"半年線 (120日) 乖離 {bias_120:+.2f}%（MA120 = {ma120:.2f}）")

    if not np.isnan(display_yield) and display_yield > 0:
        reasons.append(f"殖利率約 {display_yield:.2f}%（{yield_source}）")
    if not np.isnan(snap_pe):
        pct_txt = f"（近 3 年百分位約 {pe_pct:.0f}%）" if not np.isnan(pe_pct) else ""
        reasons.append(f"最新本益比 {snap_pe:.2f} 倍{pct_txt}")
    if not np.isnan(snap_pb):
        reasons.append(f"股價淨值比 P/B = {snap_pb:.2f}")

    signal_label = zone
    if rev_eval["alert"]:
        signal_label = f"{zone}｜基本面惡化警示"
        level: Literal["bullish", "neutral", "bearish"] = "bearish"
    elif zone == "分批加碼區":
        level = "bullish"
    elif zone == "過熱警戒區":
        level = "bearish"
    else:
        level = "neutral"

    key_metrics: dict[str, Any] = {
        "最新收盤": f"{close:.2f}",
        "殖利率": f"{display_yield:.2f}%" if not np.isnan(display_yield) and display_yield > 0 else "N/A",
        "本益比 P/E": f"{snap_pe:.2f}" if not np.isnan(snap_pe) else "N/A（ETF）",
        "60日線乖離": f"{bias_60:+.2f}%" if not np.isnan(bias_60) else "N/A",
        "120日線乖離": f"{bias_120:+.2f}%" if not np.isnan(bias_120) else "N/A",
    }
    if rev_eval["applicable"] and rev_eval["latest_yoy"] is not None:
        key_metrics[f"月營收YoY ({rev_eval['latest_ym']})"] = f"{rev_eval['latest_yoy']:+.1f}%"
    else:
        key_metrics["年線 MA240"] = f"{ma240:.2f}" if not np.isnan(ma240) else "N/A"

    return DiagnosisResult(
        strategy_mode="long_term",
        strategy_label="中長線存股／價值配置",
        signal_label=signal_label,
        signal_level=level,
        score=round(score, 1),
        reasons=reasons,
        key_metrics=key_metrics,
        risk_reminder="中長線存股不套用短線緊密停損，建議以 25% 本金分批逢低布局並至少間隔 5 個交易日；若觸發月營收連續衰退或配息政策惡化警示，請優先檢視基本面再決定續抱或調整。",
    )
