"""Taiwan Odd-Lot Portfolio Ledger, Alert Engine, and Tomorrow Order Calculator.

Pure Python module decoupled from Streamlit UI.
Tracks positions separately by `(stock_id, strategy_mode)` so short_term and long_term
holdings never mix. Uses Taiwan standard moving average cost and exact 2.8折 odd-lot fees.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from backtest import calc_commission, calc_tax
from db import DEFAULT_DB_PATH, load_monthly_revenue, load_stock_history
from strategies import (
    evaluate_monthly_revenue,
    generate_long_term_signals,
)

DEFAULT_INITIAL_CAPITAL = 200_000.0


@dataclass
class PortfolioSummary:
    initial_capital: float
    net_contributed_capital: float
    total_deposits: float
    total_withdrawals: float
    cash_balance: float
    total_market_value: float
    total_equity: float
    capital_utilization_pct: float
    total_cost_basis: float
    total_unrealized_pnl: float
    total_realized_pnl: float
    total_dividends: float
    total_fees: int
    total_taxes: int
    total_net_return_twd: float
    total_net_return_pct: float
    positions: pd.DataFrame


@dataclass
class PortfolioAlert:
    severity: Literal["high", "medium", "opportunity"]
    stock_id: str
    stock_name: str
    strategy_mode: Literal["short_term", "long_term"]
    title: str
    detail: str
    action_hint: str


@dataclass
class OrderEstimate:
    stock_id: str
    strategy_mode: Literal["short_term", "long_term"]
    security_type: Literal["stock", "etf"]
    odd_lot: bool
    ref_price: float
    exec_price_with_slippage: float
    shares: int
    trade_value: float
    buy_fee: int
    est_slippage_cost: float
    total_cash_needed: float
    breakeven_sell_price: float
    stop_loss_price: float | None
    exceeds_short_term_limit: bool
    position_pct_of_equity: float


def compute_breakeven_sell_price(
    cost_basis: float,
    shares: int,
    security_type: str = "stock",
    odd_lot: bool = True,
    commission_rate: float = 0.001425,
    commission_discount: float = 0.28,
) -> float:
    """Compute exact sell price per share required to break even after sell fee + tax."""
    if shares <= 0 or cost_basis <= 0:
        return 0.0
    tax_rate = 0.001 if security_type == "etf" else 0.003
    fee_rate = commission_rate * commission_discount
    # Approximate sell price where P*shares - fee(P*shares) - tax(P*shares) >= cost_basis
    est = cost_basis / (shares * (1.0 - fee_rate - tax_rate))
    # Refine for minimum fee floor (1 TWD odd-lot / 20 TWD whole-lot)
    min_fee = 1 if odd_lot else 20
    if est * shares * fee_rate < min_fee:
        est = (cost_basis + min_fee) / (shares * (1.0 - tax_rate))
    return round(est, 2)


def compute_portfolio_state(
    tx_df: pd.DataFrame,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    latest_prices: dict[str, float] | None = None,
    peak_closes: dict[tuple[str, str], float] | None = None,
    trailing_stop_pct: float = 0.05,
) -> PortfolioSummary:
    """Replay transactions chronologically to compute cash, positions, PnL, and trailing stops."""
    latest_prices = latest_prices or {}
    peak_closes = peak_closes or {}

    cash = float(initial_capital)
    total_deposits = 0.0
    total_withdrawals = 0.0
    total_dividends = 0.0
    total_fees = 0
    total_taxes = 0
    total_realized_pnl = 0.0

    # Keyed by (stock_id, strategy_mode)
    holdings: dict[tuple[str, str], dict[str, Any]] = {}

    if not tx_df.empty:
        ordered = tx_df.sort_values(["tx_date", "id"]).reset_index(drop=True)
        for row in ordered.to_dict(orient="records"):
            tx_type = str(row["tx_type"])
            tx_date = str(row["tx_date"])
            sid = str(row.get("stock_id") or "").strip()
            sname = str(row.get("stock_name") or "").strip()
            mkt = str(row.get("market") or "").strip()
            sec_type = str(row.get("security_type") or "stock").strip()
            mode = str(row.get("strategy_mode") or "short_term").strip()
            shares = int(row.get("shares") or 0)
            price = float(row.get("price") or 0.0)
            fee = int(row.get("fee") or 0)
            tax = int(row.get("tax") or 0)
            amount = float(row.get("amount") or 0.0)
            odd_lot = bool(row.get("odd_lot", 1))

            if tx_type == "DEPOSIT":
                val = amount if amount > 0 else 0.0
                cash += val
                total_deposits += val
                continue

            if tx_type == "WITHDRAW":
                val = amount if amount > 0 else 0.0
                cash -= val
                total_withdrawals += val
                continue

            if tx_type == "DIVIDEND":
                val = amount if amount > 0 else 0.0
                cash += val
                total_dividends += val
                key = (sid, mode)
                if sid and key in holdings:
                    holdings[key]["dividends_received"] += val
                continue

            if tx_type == "BUY" and sid and shares > 0 and price > 0:
                trade_val = shares * price
                cash -= trade_val + fee
                total_fees += fee
                key = (sid, mode)
                if key not in holdings:
                    holdings[key] = {
                        "stock_id": sid,
                        "stock_name": sname,
                        "market": mkt,
                        "security_type": sec_type,
                        "strategy_mode": mode,
                        "shares": 0,
                        "raw_cost_total": 0.0,
                        "cost_basis": 0.0,
                        "dividends_received": 0.0,
                        "first_buy_date": tx_date,
                        "last_buy_date": tx_date,
                        "odd_lot": odd_lot,
                    }
                pos = holdings[key]
                if sname:
                    pos["stock_name"] = sname
                if mkt:
                    pos["market"] = mkt
                if pos["shares"] == 0:
                    pos["first_buy_date"] = tx_date
                pos["shares"] += shares
                pos["raw_cost_total"] += trade_val
                pos["cost_basis"] += trade_val + fee
                pos["last_buy_date"] = tx_date
                continue

            if tx_type == "SELL" and sid and shares > 0 and price > 0:
                trade_val = shares * price
                net_proceeds = trade_val - fee - tax
                cash += net_proceeds
                total_fees += fee
                total_taxes += tax
                key = (sid, mode)
                if key in holdings and holdings[key]["shares"] > 0:
                    pos = holdings[key]
                    sell_qty = min(shares, pos["shares"])
                    ratio = sell_qty / pos["shares"]
                    cost_removed = pos["cost_basis"] * ratio
                    raw_removed = pos["raw_cost_total"] * ratio
                    total_realized_pnl += net_proceeds - cost_removed
                    pos["shares"] -= sell_qty
                    pos["cost_basis"] -= cost_removed
                    pos["raw_cost_total"] -= raw_removed
                    if pos["shares"] <= 0:
                        pos["shares"] = 0
                        pos["cost_basis"] = 0.0
                        pos["raw_cost_total"] = 0.0

    pos_rows: list[dict[str, Any]] = []
    total_mv = 0.0
    total_cost_basis = 0.0
    total_unrealized_pnl = 0.0

    for key, pos in holdings.items():
        shares = int(pos["shares"])
        if shares <= 0:
            continue
        sid, mode = key
        avg_buy_price = pos["raw_cost_total"] / shares
        cost_basis = pos["cost_basis"]
        cur_price = float(latest_prices.get(sid) or avg_buy_price)
        mv = shares * cur_price
        sec_type = pos["security_type"]
        est_sell_fee = calc_commission(mv, odd_lot=pos["odd_lot"])
        est_sell_tax = calc_tax(mv, security_type=sec_type)
        unrealized_pnl = (mv - est_sell_fee - est_sell_tax) - cost_basis
        unrealized_pct = (unrealized_pnl / cost_basis * 100.0) if cost_basis > 0 else 0.0
        div_recv = float(pos["dividends_received"])
        total_pnl_incl_div = unrealized_pnl + div_recv
        total_pnl_incl_div_pct = (total_pnl_incl_div / cost_basis * 100.0) if cost_basis > 0 else 0.0
        div_adj_cost = max(0.0, (cost_basis - div_recv) / shares)
        breakeven = compute_breakeven_sell_price(cost_basis, shares, security_type=sec_type, odd_lot=pos["odd_lot"])

        peak_c = float(peak_closes.get(key) or max(avg_buy_price, cur_price))
        stop_price = round(peak_c * (1.0 - trailing_stop_pct), 2) if mode == "short_term" else np.nan
        dist_stop_pct = (
            round(((cur_price - stop_price) / cur_price) * 100.0, 2)
            if (mode == "short_term" and cur_price > 0 and not np.isnan(stop_price))
            else np.nan
        )

        total_mv += mv
        total_cost_basis += cost_basis
        total_unrealized_pnl += unrealized_pnl

        pos_rows.append(
            {
                "stock_id": sid,
                "stock_name": pos["stock_name"],
                "market": pos["market"],
                "security_type": sec_type,
                "strategy_mode": mode,
                "shares": shares,
                "avg_buy_price": round(avg_buy_price, 2),
                "cost_basis": round(cost_basis, 2),
                "breakeven_price": breakeven,
                "current_price": round(cur_price, 2),
                "market_value": round(mv, 2),
                "unrealized_pnl": round(unrealized_pnl, 2),
                "unrealized_pnl_pct": round(unrealized_pct, 2),
                "dividends_received": round(div_recv, 2),
                "div_adj_cost": round(div_adj_cost, 2),
                "total_pnl_incl_div": round(total_pnl_incl_div, 2),
                "total_pnl_incl_div_pct": round(total_pnl_incl_div_pct, 2),
                "peak_close": round(peak_c, 2),
                "trailing_stop_price": stop_price,
                "distance_to_stop_pct": dist_stop_pct,
                "first_buy_date": pos["first_buy_date"],
                "last_buy_date": pos["last_buy_date"],
            }
        )

    positions_df = pd.DataFrame(pos_rows)
    if not positions_df.empty:
        positions_df = positions_df.sort_values(["strategy_mode", "market_value"], ascending=[True, False]).reset_index(drop=True)

    net_contributed = float(initial_capital) + total_deposits - total_withdrawals
    total_equity = cash + total_mv
    utilization_pct = (total_mv / total_equity * 100.0) if total_equity > 0 else 0.0
    total_net_return_twd = total_equity - net_contributed
    total_net_return_pct = (total_net_return_twd / net_contributed * 100.0) if net_contributed > 0 else 0.0

    return PortfolioSummary(
        initial_capital=round(float(initial_capital), 2),
        net_contributed_capital=round(net_contributed, 2),
        total_deposits=round(total_deposits, 2),
        total_withdrawals=round(total_withdrawals, 2),
        cash_balance=round(cash, 2),
        total_market_value=round(total_mv, 2),
        total_equity=round(total_equity, 2),
        capital_utilization_pct=round(utilization_pct, 2),
        total_cost_basis=round(total_cost_basis, 2),
        total_unrealized_pnl=round(total_unrealized_pnl, 2),
        total_realized_pnl=round(total_realized_pnl, 2),
        total_dividends=round(total_dividends, 2),
        total_fees=int(total_fees),
        total_taxes=int(total_taxes),
        total_net_return_twd=round(total_net_return_twd, 2),
        total_net_return_pct=round(total_net_return_pct, 2),
        positions=positions_df,
    )


def compute_peak_closes_from_db(
    tx_df: pd.DataFrame,
    latest_prices: dict[str, float] | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[tuple[str, str], float]:
    """Compute post-entry peak close from local SQLite stock_history for short-term trailing stop."""
    latest_prices = latest_prices or {}
    if tx_df.empty:
        return {}
    # Find earliest active buy date per (stock_id, strategy_mode)
    summary = compute_portfolio_state(tx_df, latest_prices=latest_prices)
    peaks: dict[tuple[str, str], float] = {}
    if summary.positions.empty:
        return peaks

    for row in summary.positions.to_dict(orient="records"):
        sid = row["stock_id"]
        mode = row["strategy_mode"]
        start_d = row["first_buy_date"]
        fallback = max(float(row["avg_buy_price"]), float(latest_prices.get(sid) or 0.0))
        hist = load_stock_history(sid, start_date=start_d, db_path=db_path)
        if not hist.empty and hist["close"].notna().any():
            peaks[(sid, mode)] = max(float(hist["close"].max()), fallback)
        else:
            peaks[(sid, mode)] = fallback
    return peaks


def generate_portfolio_alerts(
    positions_df: pd.DataFrame,
    db_path: str | Path = DEFAULT_DB_PATH,
    trailing_stop_pct: float = 0.05,
    max_short_hold_days: int = 5,
    rev_consecutive_neg_months: int = 3,
    rev_single_drop_pct: float = -20.0,
) -> list[PortfolioAlert]:
    """Generate actionable after-market alerts for every open holding."""
    alerts: list[PortfolioAlert] = []
    if positions_df.empty:
        return alerts

    today = date.today()
    for row in positions_df.to_dict(orient="records"):
        sid = str(row["stock_id"])
        sname = str(row.get("stock_name") or "")
        mode: Literal["short_term", "long_term"] = row["strategy_mode"]
        sec_type = str(row.get("security_type") or "stock")
        cur_price = float(row["current_price"])

        if mode == "short_term":
            stop_price = row.get("trailing_stop_price")
            dist_pct = row.get("distance_to_stop_pct")
            if pd.notna(stop_price) and cur_price <= float(stop_price):
                alerts.append(
                    PortfolioAlert(
                        severity="high",
                        stock_id=sid,
                        stock_name=sname,
                        strategy_mode="short_term",
                        title=f"{sid} {sname} 已觸及 -{trailing_stop_pct * 100:.0f}% 移動停損",
                        detail=f"現價 {cur_price:.2f} ≤ 移動停損價 {float(stop_price):.2f}（進場後高點 {float(row['peak_close']):.2f}）",
                        action_hint="建議明日開盤執行紀律停損出場",
                    )
                )
            elif pd.notna(dist_pct) and float(dist_pct) <= 2.0:
                alerts.append(
                    PortfolioAlert(
                        severity="medium",
                        stock_id=sid,
                        stock_name=sname,
                        strategy_mode="short_term",
                        title=f"{sid} {sname} 逼近移動停損線",
                        detail=f"現價 {cur_price:.2f} 距離停損價 {float(stop_price):.2f} 僅剩 {float(dist_pct):.2f}%",
                        action_hint="明日開盤密切留意，若跌破即出場",
                    )
                )

            # Check holding duration (approximate trading days via business days or history rows)
            try:
                first_dt = datetime.strptime(str(row["first_buy_date"]), "%Y-%m-%d").date()
                biz_days = int(np.busday_count(first_dt.isoformat(), today.isoformat()))
                if biz_days >= max_short_hold_days:
                    alerts.append(
                        PortfolioAlert(
                            severity="medium",
                            stock_id=sid,
                            stock_name=sname,
                            strategy_mode="short_term",
                            title=f"{sid} {sname} 短線持有已達 {biz_days} 個工作天",
                            detail=f"首次進場日 {row['first_buy_date']}，已達短線策略預設 {max_short_hold_days} 日檢視週期",
                            action_hint="檢視量價動能是否延續，避免短單拖成長單",
                        )
                    )
            except ValueError:
                pass

        else:  # long_term
            # 1. Monthly revenue YoY deterioration check (non-ETF)
            if sec_type != "etf":
                rev_df = load_monthly_revenue(sid, limit_months=24, db_path=db_path)
                rev_eval = evaluate_monthly_revenue(
                    rev_df,
                    security_type=sec_type,
                    consecutive_neg_months=rev_consecutive_neg_months,
                    single_month_drop_pct=rev_single_drop_pct,
                )
                if rev_eval["alert"]:
                    alerts.append(
                        PortfolioAlert(
                            severity="high" if rev_eval["severity"] == "high" else "medium",
                            stock_id=sid,
                            stock_name=sname,
                            strategy_mode="long_term",
                            title=f"{sid} {sname} 基本面惡化警示（月營收衰退）",
                            detail=rev_eval["summary"],
                            action_hint="暫停加碼並檢視基本面／產業趨勢（不套用短線停損）",
                        )
                    )

            # 2. Long-term MA bias zone alert (if local 3y history exists)
            hist = load_stock_history(sid, db_path=db_path)
            if len(hist) >= 65:
                lt_sig = generate_long_term_signals(hist)
                last = lt_sig.iloc[-1]
                zone = str(last.get("zone", "合理持有區"))
                b60 = float(last["bias_60"]) if pd.notna(last.get("bias_60")) else np.nan
                if zone == "分批加碼區":
                    alerts.append(
                        PortfolioAlert(
                            severity="opportunity",
                            stock_id=sid,
                            stock_name=sname,
                            strategy_mode="long_term",
                            title=f"{sid} {sname} 落入長線分批加碼區",
                            detail=f"季線乖離 {b60:+.2f}%（現價 {cur_price:.2f}），可考慮分批零股加碼",
                            action_hint="檢視現金水位與 5 日冷卻間隔後，使用零股試算掛單",
                        )
                    )
                elif zone == "過熱警戒區":
                    alerts.append(
                        PortfolioAlert(
                            severity="medium",
                            stock_id=sid,
                            stock_name=sname,
                            strategy_mode="long_term",
                            title=f"{sid} {sname} 進入過熱警戒區",
                            detail=f"季線正乖離達 {b60:+.2f}%（現價 {cur_price:.2f}），短期偏貴",
                            action_hint="暫停追高加碼，核心部位續抱或視比例小幅調節",
                        )
                    )

    severity_order = {"high": 0, "medium": 1, "opportunity": 2}
    alerts.sort(key=lambda a: (severity_order.get(a.severity, 9), a.stock_id))
    return alerts


def calculate_odd_lot_order(
    stock_id: str,
    ref_price: float,
    budget: float,
    security_type: Literal["stock", "etf"] = "stock",
    odd_lot: bool = True,
    slippage: float = 0.0015,
    strategy_mode: Literal["short_term", "long_term"] = "short_term",
    total_equity: float = DEFAULT_INITIAL_CAPITAL,
    max_short_term_pct: float = 0.20,
    trailing_stop_pct: float = 0.05,
) -> OrderEstimate:
    """Calculate realistic tomorrow odd-lot order size, fees, breakeven price, and risk limits."""
    exec_price = ref_price * (1.0 + slippage) if ref_price > 0 else 0.0
    step = 1 if odd_lot else 1000
    shares = int(budget // exec_price) if exec_price > 0 and budget > 0 else 0
    if not odd_lot:
        shares = (shares // 1000) * 1000

    while shares > 0:
        tv = shares * exec_price
        fee = calc_commission(tv, odd_lot=odd_lot)
        if tv + fee <= budget + 1e-9:
            break
        shares -= step

    trade_val = shares * exec_price
    buy_fee = calc_commission(trade_val, odd_lot=odd_lot) if shares > 0 else 0
    slip_cost = shares * ref_price * slippage if shares > 0 else 0.0
    total_cash = trade_val + buy_fee
    breakeven = compute_breakeven_sell_price(total_cash, shares, security_type=security_type, odd_lot=odd_lot)
    stop_price = round(ref_price * (1.0 - trailing_stop_pct), 2) if (strategy_mode == "short_term" and ref_price > 0) else None
    pos_pct = (total_cash / total_equity * 100.0) if total_equity > 0 else 0.0
    exceeds = strategy_mode == "short_term" and total_equity > 0 and (total_cash > total_equity * max_short_term_pct + 1e-6)

    return OrderEstimate(
        stock_id=stock_id.strip(),
        strategy_mode=strategy_mode,
        security_type=security_type,
        odd_lot=odd_lot,
        ref_price=round(ref_price, 2),
        exec_price_with_slippage=round(exec_price, 2),
        shares=int(shares),
        trade_value=round(trade_val, 2),
        buy_fee=int(buy_fee),
        est_slippage_cost=round(slip_cost, 2),
        total_cash_needed=round(total_cash, 2),
        breakeven_sell_price=breakeven,
        stop_loss_price=stop_price,
        exceeds_short_term_limit=exceeds,
        position_pct_of_equity=round(pos_pct, 2),
    )
