"""Taiwan odd-lot realistic backtest engine (strict T+1 open execution, zero look-ahead).

Note: Input OHLCV MUST be dividend/split-adjusted (`auto_adjust=True`).
Dividends are NEVER double-counted into cash.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BacktestConfig:
    initial_capital: float = 200_000.0
    strategy_mode: Literal["short_term", "long_term"] = "short_term"
    max_position_pct: float = 0.20
    tranche_pct: float = 0.20
    allow_pyramiding: bool = False
    min_buy_interval_days: int = 0
    odd_lot: bool = True
    commission_rate: float = 0.001425
    commission_discount: float = 0.28
    min_commission_odd_lot: int = 1
    min_commission_whole_lot: int = 20
    security_type: Literal["stock", "etf"] = "stock"
    slippage: float = 0.0015
    trailing_stop_pct: float | None = 0.05
    max_hold_days: int | None = 5
    extend_winner_hold: bool = True
    overheated_sell_fraction: float = 0.0
    limit_move_threshold: float = 0.095


def default_short_term_config(
    security_type: Literal["stock", "etf"] = "stock",
    **overrides: Any,
) -> BacktestConfig:
    params: dict[str, Any] = dict(
        initial_capital=200_000.0,
        strategy_mode="short_term",
        max_position_pct=0.20,
        tranche_pct=0.20,
        allow_pyramiding=False,
        min_buy_interval_days=0,
        odd_lot=True,
        security_type=security_type,
        slippage=0.0015,
        trailing_stop_pct=0.05,
        max_hold_days=5,
        extend_winner_hold=True,
        overheated_sell_fraction=1.0,
    )
    params.update(overrides)
    return BacktestConfig(**params)


def default_long_term_config(
    security_type: Literal["stock", "etf"] = "stock",
    **overrides: Any,
) -> BacktestConfig:
    params: dict[str, Any] = dict(
        initial_capital=200_000.0,
        strategy_mode="long_term",
        max_position_pct=1.00,
        tranche_pct=0.25,
        allow_pyramiding=True,
        min_buy_interval_days=5,
        odd_lot=True,
        security_type=security_type,
        slippage=0.0015,
        trailing_stop_pct=None,
        max_hold_days=None,
        extend_winner_hold=True,
        overheated_sell_fraction=0.0,  # Default: pause buying in overheated zone, hold core shares
    )
    params.update(overrides)
    return BacktestConfig(**params)


@dataclass
class BacktestResult:
    config: BacktestConfig
    metrics: dict[str, Any]
    equity_curve: pd.DataFrame
    trades: pd.DataFrame
    executions: pd.DataFrame
    skipped_limit_up: int = 0
    skipped_limit_down: int = 0
    notes: list[str] = field(default_factory=list)


def calc_commission(
    trade_value: float,
    odd_lot: bool = True,
    rate: float = 0.001425,
    discount: float = 0.28,
    min_odd: int = 1,
    min_whole: int = 20,
) -> int:
    """Calculate Taiwan brokerage commission: max(min_fee, floor(value * 0.001425 * 0.28))."""
    if trade_value <= 0:
        return 0
    raw = math.floor(trade_value * rate * discount)
    minimum = min_odd if odd_lot else min_whole
    return int(max(minimum, raw))


def calc_tax(trade_value: float, security_type: str = "stock") -> int:
    """Calculate Taiwan securities transaction tax (sell side only): 0.3% stock / 0.1% ETF."""
    if trade_value <= 0:
        return 0
    tax_rate = 0.001 if security_type == "etf" else 0.003
    return int(math.floor(trade_value * tax_rate))


def is_limit_up_locked(
    open_price: float,
    high_price: float,
    prev_close: float | None,
    threshold: float = 0.095,
) -> bool:
    """Return True if bar opens locked at limit-up (open == high and change >= +9.5%)."""
    if prev_close is None or np.isnan(prev_close) or prev_close <= 0:
        return False
    if np.isnan(open_price) or np.isnan(high_price) or open_price <= 0:
        return False
    return math.isclose(open_price, high_price, rel_tol=1e-9, abs_tol=1e-6) and (
        (open_price - prev_close) / prev_close >= threshold
    )


def is_limit_down_locked(
    open_price: float,
    low_price: float,
    prev_close: float | None,
    threshold: float = 0.095,
) -> bool:
    """Return True if bar opens locked at limit-down (open == low and change <= -9.5%)."""
    if prev_close is None or np.isnan(prev_close) or prev_close <= 0:
        return False
    if np.isnan(open_price) or np.isnan(low_price) or open_price <= 0:
        return False
    return math.isclose(open_price, low_price, rel_tol=1e-9, abs_tol=1e-6) and (
        (open_price - prev_close) / prev_close <= -threshold
    )


def _calc_affordable_shares(
    budget: float,
    cash: float,
    exec_price: float,
    config: BacktestConfig,
) -> int:
    if budget <= 0 or cash <= 0 or exec_price <= 0:
        return 0
    effective_budget = min(budget, cash)
    step = 1 if config.odd_lot else 1000
    shares = int(effective_budget // exec_price)
    if not config.odd_lot:
        shares = (shares // 1000) * 1000
    while shares > 0:
        trade_val = shares * exec_price
        fee = calc_commission(
            trade_val,
            odd_lot=config.odd_lot,
            rate=config.commission_rate,
            discount=config.commission_discount,
            min_odd=config.min_commission_odd_lot,
            min_whole=config.min_commission_whole_lot,
        )
        if trade_val + fee <= cash + 1e-9:
            return shares
        shares -= step
    return 0


def _compute_max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    running_max = equity.cummax()
    dd = np.where(running_max > 0, (equity - running_max) / running_max, 0.0)
    return float(np.min(dd) * 100.0)


def _compute_buy_and_hold(df: pd.DataFrame, config: BacktestConfig) -> pd.Series:
    """Compute apples-to-apples Buy & Hold equity curve with identical odd-lot costs."""
    if df.empty:
        return pd.Series(dtype=float)

    opens = pd.to_numeric(df["open"], errors="coerce").to_numpy(dtype=float)
    closes = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=float)
    bh_cash = float(config.initial_capital)
    bh_shares = 0
    bought = False
    curve = np.full(len(df), bh_cash, dtype=float)

    for i in range(len(df)):
        if not bought and not np.isnan(opens[i]) and opens[i] > 0:
            exec_price = opens[i] * (1.0 + config.slippage)
            shares = _calc_affordable_shares(bh_cash, bh_cash, exec_price, config)
            if shares > 0:
                trade_val = shares * exec_price
                fee = calc_commission(
                    trade_val,
                    odd_lot=config.odd_lot,
                    rate=config.commission_rate,
                    discount=config.commission_discount,
                    min_odd=config.min_commission_odd_lot,
                    min_whole=config.min_commission_whole_lot,
                )
                bh_cash -= trade_val + fee
                bh_shares = shares
                bought = True
        mark_price = closes[i] if not np.isnan(closes[i]) and closes[i] > 0 else opens[i]
        curve[i] = bh_cash + bh_shares * (mark_price if not np.isnan(mark_price) else 0.0)

    return pd.Series(curve, index=df.index)


def run_backtest(
    df: pd.DataFrame,
    config: BacktestConfig | None = None,
    signal_col: str = "signal",
) -> BacktestResult:
    """Run strictly causal T->T+1 open backtest on dividend-adjusted OHLCV + signal DataFrame."""
    cfg = config or default_short_term_config()

    if df.empty or signal_col not in df.columns:
        empty_eq = pd.DataFrame(columns=["trade_date", "equity", "buy_hold_equity", "cash", "position_value"])
        empty_tr = pd.DataFrame(
            columns=[
                "entry_date",
                "exit_date",
                "shares",
                "avg_entry_price",
                "exit_price",
                "buy_fee",
                "sell_fee",
                "tax",
                "net_pnl",
                "net_pnl_pct",
                "hold_days",
                "exit_reason",
            ]
        )
        empty_ex = pd.DataFrame(columns=["trade_date", "action", "price", "shares", "fee", "tax", "reason"])
        return BacktestResult(
            config=cfg,
            metrics={
                "initial_capital": cfg.initial_capital,
                "final_equity": cfg.initial_capital,
                "net_return_pct": 0.0,
                "allocated_return_pct": 0.0,
                "avg_exposure_pct": 0.0,
                "buy_hold_return_pct": 0.0,
                "excess_return_pct": 0.0,
                "win_rate_pct": 0.0,
                "trade_count": 0,
                "buy_execution_count": 0,
                "max_drawdown_pct": 0.0,
                "buy_hold_mdd_pct": 0.0,
                "total_commission": 0,
                "total_tax": 0,
                "total_slippage_est": 0.0,
                "open_shares": 0,
                "unrealized_pnl": 0.0,
            },
            equity_curve=empty_eq,
            trades=empty_tr,
            executions=empty_ex,
        )

    data = df.sort_values("trade_date").reset_index(drop=True)
    dates = data["trade_date"].astype(str).to_numpy()
    opens = pd.to_numeric(data["open"], errors="coerce").to_numpy(dtype=float)
    highs = pd.to_numeric(data["high"], errors="coerce").to_numpy(dtype=float)
    lows = pd.to_numeric(data["low"], errors="coerce").to_numpy(dtype=float)
    closes = pd.to_numeric(data["close"], errors="coerce").to_numpy(dtype=float)
    signals = pd.to_numeric(data[signal_col], errors="coerce").fillna(0).to_numpy(dtype=int)

    cash = float(cfg.initial_capital)
    shares_held = 0
    position_cost_basis = 0.0  # sum of (exec_price * shares + buy_fee) for currently open shares
    position_buy_fees = 0
    position_raw_entry_value = 0.0
    entry_date: str | None = None
    last_buy_idx: int | None = None
    hold_days = 0
    highest_close = 0.0

    pending_action: Literal["BUY", "SELL"] | None = None
    pending_reason: str = ""
    pending_sell_fraction: float = 1.0

    skipped_limit_up = 0
    skipped_limit_down = 0
    total_commission = 0
    total_tax = 0
    total_slippage_est = 0.0

    equity_rows: list[dict[str, Any]] = []
    closed_trades: list[dict[str, Any]] = []
    executions: list[dict[str, Any]] = []

    for i in range(len(data)):
        td = dates[i]
        o = opens[i]
        h = highs[i]
        l = lows[i]
        c = closes[i]
        prev_c = closes[i - 1] if i > 0 else None

        # Step 1: Execute order scheduled at previous day's close (T -> T+1 open)
        if pending_action == "BUY" and not np.isnan(o) and o > 0:
            if is_limit_up_locked(o, h, prev_c, cfg.limit_move_threshold):
                skipped_limit_up += 1
                pending_action = None
                pending_reason = ""
            else:
                exec_price = o * (1.0 + cfg.slippage)
                current_equity_open = cash + shares_held * o
                max_pos_val = cfg.initial_capital * cfg.max_position_pct if cfg.allow_pyramiding else current_equity_open * cfg.max_position_pct
                current_pos_val = shares_held * o
                room = max(0.0, max_pos_val - current_pos_val)
                tranche_budget = (
                    cfg.initial_capital * cfg.tranche_pct
                    if cfg.allow_pyramiding
                    else current_equity_open * cfg.tranche_pct
                )
                budget = min(tranche_budget, room, cash)
                buy_shares = _calc_affordable_shares(budget, cash, exec_price, cfg)
                if buy_shares > 0:
                    trade_val = buy_shares * exec_price
                    fee = calc_commission(
                        trade_val,
                        odd_lot=cfg.odd_lot,
                        rate=cfg.commission_rate,
                        discount=cfg.commission_discount,
                        min_odd=cfg.min_commission_odd_lot,
                        min_whole=cfg.min_commission_whole_lot,
                    )
                    cash -= trade_val + fee
                    if shares_held == 0:
                        entry_date = td
                        hold_days = 0
                        highest_close = c if not np.isnan(c) else o
                    shares_held += buy_shares
                    position_cost_basis += trade_val + fee
                    position_raw_entry_value += trade_val
                    position_buy_fees += fee
                    last_buy_idx = i
                    total_commission += fee
                    total_slippage_est += buy_shares * o * cfg.slippage
                    executions.append(
                        {
                            "trade_date": td,
                            "action": "BUY",
                            "price": round(exec_price, 4),
                            "shares": int(buy_shares),
                            "fee": int(fee),
                            "tax": 0,
                            "reason": pending_reason,
                        }
                    )
                pending_action = None
                pending_reason = ""

        elif pending_action == "SELL" and shares_held > 0 and not np.isnan(o) and o > 0:
            if is_limit_down_locked(o, l, prev_c, cfg.limit_move_threshold):
                # Locked limit-down: cannot sell today, keep SELL order queued for next open
                skipped_limit_down += 1
            else:
                exec_price = o * (1.0 - cfg.slippage)
                frac = float(np.clip(pending_sell_fraction, 0.0, 1.0))
                if frac >= 0.999:
                    sell_shares = shares_held
                else:
                    sell_shares = max(1, int(math.floor(shares_held * frac)))
                    if not cfg.odd_lot:
                        sell_shares = (sell_shares // 1000) * 1000
                    sell_shares = min(shares_held, sell_shares)

                if sell_shares > 0:
                    ratio = sell_shares / shares_held
                    trade_val = sell_shares * exec_price
                    sell_fee = calc_commission(
                        trade_val,
                        odd_lot=cfg.odd_lot,
                        rate=cfg.commission_rate,
                        discount=cfg.commission_discount,
                        min_odd=cfg.min_commission_odd_lot,
                        min_whole=cfg.min_commission_whole_lot,
                    )
                    tax = calc_tax(trade_val, security_type=cfg.security_type)
                    net_proceeds = trade_val - sell_fee - tax
                    cash += net_proceeds

                    cost_removed = position_cost_basis * ratio
                    raw_removed = position_raw_entry_value * ratio
                    buy_fee_removed = int(round(position_buy_fees * ratio))

                    net_pnl = net_proceeds - cost_removed
                    net_pnl_pct = (net_pnl / cost_removed * 100.0) if cost_removed > 0 else 0.0
                    avg_entry_price = raw_removed / sell_shares if sell_shares > 0 else 0.0

                    total_commission += sell_fee
                    total_tax += tax
                    total_slippage_est += sell_shares * o * cfg.slippage

                    closed_trades.append(
                        {
                            "entry_date": entry_date,
                            "exit_date": td,
                            "shares": int(sell_shares),
                            "avg_entry_price": round(avg_entry_price, 4),
                            "exit_price": round(exec_price, 4),
                            "buy_fee": int(buy_fee_removed),
                            "sell_fee": int(sell_fee),
                            "tax": int(tax),
                            "net_pnl": round(net_pnl, 2),
                            "net_pnl_pct": round(net_pnl_pct, 2),
                            "hold_days": int(max(1, hold_days)),
                            "exit_reason": pending_reason,
                        }
                    )
                    executions.append(
                        {
                            "trade_date": td,
                            "action": "SELL",
                            "price": round(exec_price, 4),
                            "shares": int(sell_shares),
                            "fee": int(sell_fee),
                            "tax": int(tax),
                            "reason": pending_reason,
                        }
                    )

                    shares_held -= sell_shares
                    position_cost_basis = max(0.0, position_cost_basis - cost_removed)
                    position_raw_entry_value = max(0.0, position_raw_entry_value - raw_removed)
                    position_buy_fees = max(0, position_buy_fees - buy_fee_removed)
                    if shares_held <= 0:
                        shares_held = 0
                        position_cost_basis = 0.0
                        position_buy_fees = 0
                        position_raw_entry_value = 0.0
                        entry_date = None
                        hold_days = 0
                        highest_close = 0.0

                pending_action = None
                pending_reason = ""
                pending_sell_fraction = 1.0

        # Step 2: Mark to market at day i close (dividends NOT added to cash; prices are adjusted)
        mark_price = c if not np.isnan(c) and c > 0 else (o if not np.isnan(o) else 0.0)
        pos_val = shares_held * mark_price
        equity = cash + pos_val
        equity_rows.append(
            {
                "trade_date": td,
                "equity": equity,
                "cash": cash,
                "position_value": pos_val,
                "shares_held": shares_held,
            }
        )

        # Step 3: End-of-day decision using ONLY data up to day i (executes at i+1 open)
        if i == len(data) - 1:
            break

        sig = int(signals[i])

        if shares_held > 0:
            hold_days += 1
            if not np.isnan(c) and c > highest_close:
                highest_close = c
            avg_cost_now = position_cost_basis / shares_held if shares_held > 0 else 0.0

            # If a SELL is already queued due to limit-down lock, keep it queued
            if pending_action != "SELL":
                if (
                    cfg.trailing_stop_pct is not None
                    and not np.isnan(c)
                    and highest_close > 0
                    and c <= highest_close * (1.0 - cfg.trailing_stop_pct)
                ):
                    pending_action = "SELL"
                    pending_sell_fraction = 1.0
                    pending_reason = f"移動停損 (-{cfg.trailing_stop_pct * 100:.0f}%)"
                elif (
                    cfg.max_hold_days is not None
                    and hold_days >= cfg.max_hold_days
                    and (not cfg.extend_winner_hold or np.isnan(c) or c <= avg_cost_now)
                ):
                    pending_action = "SELL"
                    pending_sell_fraction = 1.0
                    pending_reason = f"持有滿 {cfg.max_hold_days} 日未獲利出場"
                elif sig == -1:
                    if cfg.strategy_mode == "long_term":
                        if cfg.overheated_sell_fraction > 0:
                            pending_action = "SELL"
                            pending_sell_fraction = cfg.overheated_sell_fraction
                            pending_reason = (
                                "過熱警戒清倉"
                                if cfg.overheated_sell_fraction >= 0.999
                                else f"過熱警戒調節 ({int(round(cfg.overheated_sell_fraction * 100))}%)"
                            )
                        # If overheated_sell_fraction == 0: pause buying, keep holding core shares
                    else:
                        pending_action = "SELL"
                        pending_sell_fraction = 1.0
                        pending_reason = "短線動能轉弱出場"
                elif cfg.allow_pyramiding and sig == 1:
                    cooldown_ok = (
                        last_buy_idx is None
                        or ((i + 1) - last_buy_idx) >= cfg.min_buy_interval_days
                    )
                    max_pos_val = cfg.initial_capital * cfg.max_position_pct
                    if cooldown_ok and pos_val < max_pos_val * 0.99 and cash > 0:
                        pending_action = "BUY"
                        pending_reason = "分批加碼訊號"
        else:
            if sig == 1:
                cooldown_ok = (
                    not cfg.allow_pyramiding
                    or last_buy_idx is None
                    or ((i + 1) - last_buy_idx) >= cfg.min_buy_interval_days
                )
                if cooldown_ok and cash > 0:
                    pending_action = "BUY"
                    pending_reason = (
                        "分批加碼訊號" if cfg.strategy_mode == "long_term" else "短線動能買進"
                    )

    equity_df = pd.DataFrame(equity_rows)
    bh_series = _compute_buy_and_hold(data, cfg)
    equity_df["buy_hold_equity"] = bh_series.to_numpy()

    trades_df = pd.DataFrame(
        closed_trades,
        columns=[
            "entry_date",
            "exit_date",
            "shares",
            "avg_entry_price",
            "exit_price",
            "buy_fee",
            "sell_fee",
            "tax",
            "net_pnl",
            "net_pnl_pct",
            "hold_days",
            "exit_reason",
        ],
    )
    exec_df = pd.DataFrame(
        executions,
        columns=["trade_date", "action", "price", "shares", "fee", "tax", "reason"],
    )

    final_equity = float(equity_df["equity"].iloc[-1]) if not equity_df.empty else cfg.initial_capital
    bh_final = float(equity_df["buy_hold_equity"].iloc[-1]) if not equity_df.empty else cfg.initial_capital
    net_profit = final_equity - cfg.initial_capital
    net_return_pct = (net_profit / cfg.initial_capital) * 100.0
    allocated_cap = max(1.0, cfg.initial_capital * cfg.max_position_pct)
    allocated_return_pct = (net_profit / allocated_cap) * 100.0
    avg_exposure_pct = (
        float((equity_df["position_value"] / equity_df["equity"].replace(0, np.nan)).fillna(0.0).mean() * 100.0)
        if not equity_df.empty
        else 0.0
    )
    bh_return_pct = (bh_final - cfg.initial_capital) / cfg.initial_capital * 100.0

    trade_count = len(trades_df)
    win_count = int((trades_df["net_pnl"] > 0).sum()) if trade_count > 0 else 0
    win_rate_pct = (win_count / trade_count * 100.0) if trade_count > 0 else 0.0

    unrealized_pnl = (
        (equity_df["position_value"].iloc[-1] - position_cost_basis)
        if shares_held > 0 and not equity_df.empty
        else 0.0
    )

    metrics = {
        "initial_capital": round(cfg.initial_capital, 2),
        "final_equity": round(final_equity, 2),
        "net_return_pct": round(net_return_pct, 2),
        "allocated_return_pct": round(allocated_return_pct, 2),
        "avg_exposure_pct": round(avg_exposure_pct, 1),
        "buy_hold_return_pct": round(bh_return_pct, 2),
        "excess_return_pct": round(net_return_pct - bh_return_pct, 2),
        "win_rate_pct": round(win_rate_pct, 2),
        "trade_count": trade_count,
        "buy_execution_count": int((exec_df["action"] == "BUY").sum()) if not exec_df.empty else 0,
        "max_drawdown_pct": round(_compute_max_drawdown(equity_df["equity"]), 2),
        "buy_hold_mdd_pct": round(_compute_max_drawdown(equity_df["buy_hold_equity"]), 2),
        "total_commission": int(total_commission),
        "total_tax": int(total_tax),
        "total_slippage_est": round(total_slippage_est, 2),
        "open_shares": int(shares_held),
        "unrealized_pnl": round(float(unrealized_pnl), 2),
    }

    return BacktestResult(
        config=cfg,
        metrics=metrics,
        equity_curve=equity_df,
        trades=trades_df,
        executions=exec_df,
        skipped_limit_up=skipped_limit_up,
        skipped_limit_down=skipped_limit_down,
    )
