"""Unit tests for odd-lot cost accuracy, zero look-ahead bias, limit guards, and dual strategies."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from backtest import (
    calc_commission,
    calc_tax,
    default_long_term_config,
    default_short_term_config,
    is_limit_down_locked,
    is_limit_up_locked,
    run_backtest,
)
from strategies import generate_long_term_signals, generate_short_term_signals


def _make_synthetic_ohlcv(n: int = 160, start_price: float = 100.0, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n).strftime("%Y-%m-%d")
    returns = rng.normal(0.001, 0.015, size=n)
    closes = start_price * np.cumprod(1.0 + returns)
    opens = np.concatenate([[start_price], closes[:-1] * (1.0 + rng.normal(0.0, 0.003, size=n - 1))])
    highs = np.maximum(opens, closes) * (1.0 + rng.uniform(0.002, 0.015, size=n))
    lows = np.minimum(opens, closes) * (1.0 - rng.uniform(0.002, 0.015, size=n))
    volumes = rng.integers(1_000_000, 5_000_000, size=n)
    dividends = np.zeros(n)
    dividends[40] = 2.0
    dividends[100] = 2.5
    return pd.DataFrame(
        {
            "trade_date": dates,
            "open": np.round(opens, 2),
            "high": np.round(highs, 2),
            "low": np.round(lows, 2),
            "close": np.round(closes, 2),
            "volume": volumes,
            "dividends": dividends,
        }
    )


# ---------------------------------------------------------------------------
# (a) Odd-lot 2.8折 commission, stock/ETF tax, and 0.15% slippage accuracy
# ---------------------------------------------------------------------------


def test_odd_lot_commission_and_min_fee():
    # Small trade -> min fee 1 TWD (odd-lot) vs 20 TWD (whole-lot)
    assert calc_commission(1_000.0, odd_lot=True) == 1
    assert calc_commission(1_000.0, odd_lot=False) == 20

    # 40,000 TWD trade -> floor(40000 * 0.001425 * 0.28) = floor(15.96) = 15 TWD
    assert calc_commission(40_000.0, odd_lot=True) == 15
    assert calc_commission(40_000.0, odd_lot=False) == 20  # min 20 for whole lot

    # 100,000 TWD trade -> floor(100000 * 0.001425 * 0.28) = floor(39.9) = 39 TWD
    assert calc_commission(100_000.0, odd_lot=True) == 39
    assert calc_commission(100_000.0, odd_lot=False) == 39


def test_securities_transaction_tax_stock_vs_etf():
    assert calc_tax(40_000.0, security_type="stock") == 120  # 0.3%
    assert calc_tax(40_000.0, security_type="etf") == 40  # 0.1%
    assert calc_tax(33_333.0, security_type="stock") == math.floor(33_333.0 * 0.003)
    assert calc_tax(33_333.0, security_type="etf") == math.floor(33_333.0 * 0.001)


def test_exact_round_trip_cost_and_slippage_in_backtest():
    """Verify exact buy/sell fill prices (0.15% slippage), 2.8折 odd-lot fee, and tax."""
    df = pd.DataFrame(
        {
            "trade_date": ["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07"],
            "open": [100.0, 100.0, 110.0, 110.0],
            "high": [102.0, 105.0, 112.0, 112.0],
            "low": [99.0, 99.0, 108.0, 108.0],
            "close": [100.0, 104.0, 109.0, 111.0],
            "volume": [1_000_000] * 4,
            "dividends": [0.0, 5.0, 0.0, 0.0],  # Must NOT be double-counted into cash
            "signal": [1, 0, -1, 0],  # Buy at day 1 open (100), sell at day 3 open (110)
        }
    )

    for sec_type, expected_tax_rate in (("stock", 0.003), ("etf", 0.001)):
        cfg = default_short_term_config(
            security_type=sec_type,
            initial_capital=200_000.0,
            max_position_pct=0.20,
            tranche_pct=0.20,
            slippage=0.0015,
            trailing_stop_pct=None,
            max_hold_days=10,
        )
        res = run_backtest(df, config=cfg)
        assert len(res.trades) == 1
        t = res.trades.iloc[0]

        buy_exec_price = 100.0 * 1.0015
        sell_exec_price = 110.0 * (1.0 - 0.0015)
        expected_shares = int(40_000.0 // buy_exec_price)  # 399 shares
        buy_val = expected_shares * buy_exec_price
        sell_val = expected_shares * sell_exec_price
        expected_buy_fee = max(1, math.floor(buy_val * 0.001425 * 0.28))
        expected_sell_fee = max(1, math.floor(sell_val * 0.001425 * 0.28))
        expected_tax = math.floor(sell_val * expected_tax_rate)
        expected_net_pnl = (sell_val - expected_sell_fee - expected_tax) - (buy_val + expected_buy_fee)

        assert t["entry_date"] == "2025-01-03"
        assert t["exit_date"] == "2025-01-07"
        assert t["shares"] == expected_shares
        assert t["avg_entry_price"] == pytest.approx(buy_exec_price, abs=1e-4)
        assert t["exit_price"] == pytest.approx(sell_exec_price, abs=1e-4)
        assert t["buy_fee"] == expected_buy_fee
        assert t["sell_fee"] == expected_sell_fee
        assert t["tax"] == expected_tax
        assert t["net_pnl"] == pytest.approx(expected_net_pnl, abs=0.05)
        # Verify dividend=5.0 on day 1 was NOT double-counted into final equity
        assert res.metrics["final_equity"] == pytest.approx(200_000.0 + expected_net_pnl, abs=0.05)


# ---------------------------------------------------------------------------
# (b) Zero look-ahead bias (mutating T+1..end cannot alter signals/indicators <= T)
# ---------------------------------------------------------------------------


def test_zero_lookahead_bias_short_and_long_term():
    df_a = _make_synthetic_ohlcv(n=180, seed=7)
    cutoff = 135  # Day T index

    df_b = df_a.copy()
    # Wildly mutate all prices/volumes/dividends AFTER day T (from T+1 onward)
    df_b.loc[cutoff + 1 :, ["open", "high", "low", "close"]] *= 5.0
    df_b.loc[cutoff + 1 :, "volume"] *= 20
    df_b.loc[cutoff + 1 :, "dividends"] = 50.0

    # 1. Short-term strategy signals & indicators up to day T must be bit-for-bit identical
    st_a = generate_short_term_signals(df_a)
    st_b = generate_short_term_signals(df_b)
    check_cols = ["ma5", "ma10", "ma20", "rsi14", "k9", "d9", "vol_ma20", "strategy_score", "signal"]
    pd.testing.assert_frame_equal(
        st_a.loc[:cutoff, check_cols],
        st_b.loc[:cutoff, check_cols],
        check_exact=False,
        atol=1e-12,
    )

    # 2. Long-term strategy signals & causal TTM yield up to day T must be identical
    lt_a = generate_long_term_signals(df_a)
    lt_b = generate_long_term_signals(df_b)
    lt_cols = ["ma60", "ma120", "bias_60", "bias_120", "ttm_dividend_yield", "strategy_score", "zone", "signal"]
    pd.testing.assert_frame_equal(
        lt_a.loc[:cutoff, lt_cols],
        lt_b.loc[:cutoff, lt_cols],
        check_exact=False,
        atol=1e-12,
    )


def test_signal_on_day_t_executes_at_day_t_plus_1_open_only():
    df = pd.DataFrame(
        {
            "trade_date": ["2025-02-03", "2025-02-04", "2025-02-05"],
            "open": [100.0, 105.0, 108.0],
            "high": [101.0, 107.0, 110.0],
            "low": [99.0, 104.0, 107.0],
            "close": [100.0, 106.0, 109.0],
            "volume": [2_000_000] * 3,
            "signal": [1, 0, 0],
        }
    )
    cfg = default_short_term_config(slippage=0.0, trailing_stop_pct=None, max_hold_days=None)
    res = run_backtest(df, config=cfg)
    assert len(res.executions) == 1
    assert res.executions.iloc[0]["trade_date"] == "2025-02-04"
    assert res.executions.iloc[0]["price"] == pytest.approx(105.0)


# ---------------------------------------------------------------------------
# (c) Limit-up / Limit-down lock execution guards & trailing stop & pyramiding
# ---------------------------------------------------------------------------


def test_limit_up_locked_day_skips_buy_execution():
    # Day 0 signals BUY, Day 1 opens locked at +10% limit-up (open == high == 110.0 vs prev_close 100.0)
    assert is_limit_up_locked(110.0, 110.0, 100.0) is True
    assert is_limit_up_locked(110.0, 110.5, 100.0) is False  # opened below high -> not locked

    df = pd.DataFrame(
        {
            "trade_date": ["2025-03-03", "2025-03-04", "2025-03-05"],
            "open": [100.0, 110.0, 112.0],
            "high": [101.0, 110.0, 115.0],  # Day 1 locked limit-up!
            "low": [99.0, 110.0, 111.0],
            "close": [100.0, 110.0, 113.0],
            "volume": [1_000_000] * 3,
            "signal": [1, 0, 0],
        }
    )
    res = run_backtest(df, config=default_short_term_config())
    assert res.skipped_limit_up == 1
    assert res.executions.empty
    assert res.metrics["open_shares"] == 0


def test_limit_down_locked_day_defers_sell_to_next_open():
    assert is_limit_down_locked(90.0, 90.0, 100.0) is True
    assert is_limit_down_locked(90.0, 89.5, 100.0) is False

    df = pd.DataFrame(
        {
            "trade_date": ["2025-03-03", "2025-03-04", "2025-03-05", "2025-03-06"],
            "open": [100.0, 100.0, 90.0, 88.0],
            "high": [101.0, 101.0, 90.0, 91.0],
            "low": [99.0, 99.0, 90.0, 87.0],  # Day 2 locked limit-down (open==low==90 vs prev 100)
            "close": [100.0, 100.0, 90.0, 89.0],
            "volume": [1_000_000] * 4,
            "signal": [1, -1, 0, 0],  # Buy day 1 open, sell triggered day 1 close -> blocked day 2 -> fills day 3 open!
        }
    )
    res = run_backtest(df, config=default_short_term_config(slippage=0.0, trailing_stop_pct=None, max_hold_days=10))
    assert res.skipped_limit_down == 1
    assert len(res.trades) == 1
    assert res.trades.iloc[0]["exit_date"] == "2025-03-06"
    assert res.trades.iloc[0]["exit_price"] == pytest.approx(88.0)


def test_short_term_trailing_stop_5pct():
    df = pd.DataFrame(
        {
            "trade_date": ["2025-04-01", "2025-04-02", "2025-04-03", "2025-04-04", "2025-04-07"],
            "open": [100.0, 100.0, 110.0, 105.0, 102.0],
            "high": [101.0, 111.0, 112.0, 106.0, 103.0],
            "low": [99.0, 100.0, 109.0, 103.0, 101.0],
            "close": [100.0, 110.0, 110.0, 104.0, 102.0],  # Day 3 close 104 <= 110 * 0.95 (104.5) -> sell day 4 open!
            "volume": [2_000_000] * 5,
            "signal": [1, 0, 0, 0, 0],
        }
    )
    cfg = default_short_term_config(slippage=0.0, trailing_stop_pct=0.05, max_hold_days=10)
    res = run_backtest(df, config=cfg)
    assert len(res.trades) == 1
    assert res.trades.iloc[0]["exit_date"] == "2025-04-07"
    assert "移動停損" in res.trades.iloc[0]["exit_reason"]


def test_long_term_staged_pyramiding_with_5day_cooldown():
    # Continuous buy signals every day: should invest 25% tranches spaced >= 5 trading days apart up to 100%
    n = 25
    dates = pd.bdate_range("2025-05-01", periods=n).strftime("%Y-%m-%d")
    df = pd.DataFrame(
        {
            "trade_date": dates,
            "open": [100.0] * n,
            "high": [101.0] * n,
            "low": [99.0] * n,
            "close": [100.0] * n,
            "volume": [2_000_000] * n,
            "signal": [1] * n,
        }
    )
    cfg = default_long_term_config(initial_capital=200_000.0, slippage=0.0)
    res = run_backtest(df, config=cfg)
    buys = res.executions[res.executions["action"] == "BUY"]
    # 4 tranches of 25% = 100% capital deployed
    assert len(buys) == 4
    # Verify spacing >= 5 trading days between consecutive buys
    date_to_idx = {d: i for i, d in enumerate(dates)}
    buy_indices = [date_to_idx[d] for d in buys["trade_date"]]
    for prev_i, cur_i in zip(buy_indices, buy_indices[1:]):
        assert cur_i - prev_i >= 5


def test_long_term_overheated_hold_core_vs_partial_trim():
    # Buy on day 0 -> day 1 open, then overheated signal (-1) on day 2
    df = pd.DataFrame(
        {
            "trade_date": ["2025-06-02", "2025-06-03", "2025-06-04", "2025-06-05"],
            "open": [100.0, 100.0, 120.0, 125.0],
            "high": [101.0, 110.0, 122.0, 126.0],
            "low": [99.0, 99.0, 118.0, 124.0],
            "close": [100.0, 108.0, 120.0, 125.0],
            "volume": [2_000_000] * 4,
            "signal": [1, 0, -1, 0],
        }
    )
    # Default overheated_sell_fraction=0.0 -> holds core shares without selling
    res_hold = run_backtest(df, config=default_long_term_config(slippage=0.0))
    assert res_hold.trades.empty
    assert res_hold.metrics["open_shares"] == 500  # 25% of 200k @ 100

    # Partial trim 25% -> sells 125 shares, keeps 375 core shares
    res_trim = run_backtest(df, config=default_long_term_config(slippage=0.0, overheated_sell_fraction=0.25))
    assert len(res_trim.trades) == 1
    assert res_trim.trades.iloc[0]["shares"] == 125
    assert res_trim.metrics["open_shares"] == 375


def test_short_term_extends_winning_trade_past_max_hold_days():
    # Winning trade rising steadily past day 5 -> should NOT be kicked out at day 5 when extend_winner_hold=True
    n = 10
    dates = pd.bdate_range("2025-07-01", periods=n).strftime("%Y-%m-%d")
    prices = [100.0 + i * 2.0 for i in range(n)]
    df = pd.DataFrame(
        {
            "trade_date": dates,
            "open": prices,
            "high": [p + 1.0 for p in prices],
            "low": [p - 1.0 for p in prices],
            "close": prices,
            "volume": [2_000_000] * n,
            "signal": [1] + [0] * (n - 1),
        }
    )
    res_extend = run_backtest(
        df,
        config=default_short_term_config(slippage=0.0, max_hold_days=5, extend_winner_hold=True, trailing_stop_pct=0.05),
    )
    assert res_extend.trades.empty  # Still riding the winning trend!
    assert res_extend.metrics["open_shares"] > 0
    assert res_extend.metrics["avg_exposure_pct"] > 0

    res_strict = run_backtest(
        df,
        config=default_short_term_config(slippage=0.0, max_hold_days=5, extend_winner_hold=False, trailing_stop_pct=0.05),
    )
    assert len(res_strict.trades) == 1

