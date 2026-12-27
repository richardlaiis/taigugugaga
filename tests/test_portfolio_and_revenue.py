"""Unit tests for Phase 2.5: Monthly revenue YoY alerts & 200k odd-lot portfolio ledger."""

from __future__ import annotations

import pandas as pd
import pytest

from backtest import calc_commission, calc_tax
from data_fetcher import (
    parse_finmind_monthly_revenue,
    parse_official_monthly_revenue,
    parse_roc_year_month,
)
from db import (
    add_portfolio_transaction,
    delete_portfolio_transaction,
    get_app_setting,
    init_db,
    list_portfolio_transactions,
    load_monthly_revenue,
    set_app_setting,
    upsert_monthly_revenue,
)
from portfolio import (
    calculate_odd_lot_order,
    compute_breakeven_sell_price,
    compute_portfolio_state,
    generate_portfolio_alerts,
)
from strategies import diagnose_long_term, evaluate_monthly_revenue, generate_long_term_signals


# ---------------------------------------------------------------------------
# Monthly Revenue Parsing, Unit Normalization & Deterioration Alerts
# ---------------------------------------------------------------------------


def test_monthly_revenue_parsers_unify_twd_units():
    assert parse_roc_year_month("11511") == "2026-11"
    assert parse_roc_year_month("115/06") == "2026-06"

    # Official TWSE/TPEx is in 千元 -> must multiply by 1000 to TWD 元
    official_payload = [
        {
            "資料年月": "11511",
            "公司代號": "1101",
            "營業收入-當月營收": "13955298",
            "營業收入-上月比較增減(%)": "-14.68",
            "營業收入-去年同月增減(%)": "6.35",
            "累計營業收入-前期比較增減(%)": "5.07",
        }
    ]
    df_off = parse_official_monthly_revenue(official_payload, source="twse_openapi")
    assert len(df_off) == 1
    assert df_off.iloc[0]["year_month"] == "2026-11"
    assert df_off.iloc[0]["revenue"] == pytest.approx(13_955_298_000.0)
    assert df_off.iloc[0]["yoy_pct"] == pytest.approx(6.35)

    # FinMind is already in TWD 元 -> compute exact YoY & MoM
    fm_rows = [
        {"revenue_year": 2025, "revenue_month": 1, "revenue": 100_000_000},
        {"revenue_year": 2025, "revenue_month": 2, "revenue": 100_000_000},
        {"revenue_year": 2026, "revenue_month": 1, "revenue": 120_000_000},
        {"revenue_year": 2026, "revenue_month": 2, "revenue": 90_000_000},
    ]
    df_fm = parse_finmind_monthly_revenue("2330", fm_rows)
    row_2602 = df_fm[df_fm["year_month"] == "2026-02"].iloc[0]
    assert row_2602["revenue"] == pytest.approx(90_000_000.0)
    assert row_2602["yoy_pct"] == pytest.approx(-10.0)  # (90 - 100) / 100
    assert row_2602["mom_pct"] == pytest.approx(-25.0)  # (90 - 120) / 120
    assert row_2602["cum_yoy_pct"] == pytest.approx(5.0)  # (210 - 200) / 200


def test_monthly_revenue_deterioration_rules_and_etf_skip():
    # ETF must be automatically skipped
    etf_eval = evaluate_monthly_revenue(pd.DataFrame(), security_type="etf")
    assert etf_eval["applicable"] is False
    assert etf_eval["alert"] is False

    # 3 consecutive negative YoY months triggers deterioration alert
    rev_3neg = pd.DataFrame(
        {
            "year_month": ["2026-08", "2026-09", "2026-10", "2026-11"],
            "revenue": [1e9, 0.95e9, 0.92e9, 0.90e9],
            "yoy_pct": [5.0, -3.2, -6.5, -8.1],
            "mom_pct": [1.0, -2.0, -3.0, -2.0],
            "cum_yoy_pct": [2.0, 0.5, -1.0, -2.0],
        }
    )
    res_3neg = evaluate_monthly_revenue(rev_3neg, security_type="stock")
    assert res_3neg["alert"] is True
    assert res_3neg["neg_yoy_streak"] == 3
    assert res_3neg["penalty"] > 0

    # Single month steep drop <= -20% triggers high severity alert immediately
    rev_steep = pd.DataFrame(
        {
            "year_month": ["2026-10", "2026-11"],
            "revenue": [1e9, 0.75e9],
            "yoy_pct": [12.0, -24.5],
        }
    )
    res_steep = evaluate_monthly_revenue(rev_steep, security_type="stock")
    assert res_steep["alert"] is True
    assert res_steep["severity"] == "high"
    assert res_steep["penalty"] >= 20.0

    # Confirm diagnose_long_term penalizes score & surfaces warning when revenue deteriorates
    dates = pd.bdate_range("2025-01-02", periods=140).strftime("%Y-%m-%d")
    prices = [100.0] * 110 + [94.0] * 30  # pullback into accumulation zone
    hist = pd.DataFrame(
        {
            "trade_date": dates,
            "open": prices,
            "high": [p + 1 for p in prices],
            "low": [p - 1 for p in prices],
            "close": prices,
            "volume": [2_000_000] * 140,
            "dividends": [0.0] * 139 + [5.0],
        }
    )
    lt_sig = generate_long_term_signals(hist)
    diag_clean = diagnose_long_term(lt_sig, security_type="stock")
    diag_bad = diagnose_long_term(lt_sig, revenue_df=rev_3neg, security_type="stock")
    assert diag_bad.score < diag_clean.score
    assert "基本面惡化警示" in diag_bad.signal_label
    assert diag_bad.signal_level == "bearish"


# ---------------------------------------------------------------------------
# Portfolio Ledger, Breakeven, Alerts & Odd-Lot Order Calculator
# ---------------------------------------------------------------------------


def test_portfolio_ledger_separation_dividends_and_capital_flows(tmp_path):
    db_file = tmp_path / "pf.db"
    init_db(db_file)
    set_app_setting("initial_capital", "200000", db_path=db_file)
    assert get_app_setting("initial_capital", db_path=db_file) == "200000"

    # Buy 2330 in short_term AND separately in long_term — must stay isolated!
    buy1_fee = calc_commission(100 * 1000.0, odd_lot=True)
    add_portfolio_transaction(
        "2026-12-01", "BUY", "2330", "台積電", "TWSE", "stock", "short_term",
        shares=30, price=1000.0, fee=calc_commission(30_000.0, True), amount=30_000.0, db_path=db_file,
    )
    add_portfolio_transaction(
        "2026-12-02", "BUY", "2330", "台積電", "TWSE", "stock", "long_term",
        shares=40, price=1000.0, fee=calc_commission(40_000.0, True), amount=40_000.0, db_path=db_file,
    )
    # Deposit extra 50,000 TWD & receive 1,200 TWD dividend for long_term 2330
    add_portfolio_transaction("2026-12-05", "DEPOSIT", strategy_mode="cash", amount=50_000.0, db_path=db_file)
    add_portfolio_transaction(
        "2026-12-10", "DIVIDEND", "2330", "台積電", "TWSE", "stock", "long_term",
        amount=1_200.0, db_path=db_file,
    )

    tx_df = list_portfolio_transactions(db_path=db_file)
    assert len(tx_df) == 4
    summary = compute_portfolio_state(
        tx_df,
        initial_capital=200_000.0,
        latest_prices={"2330": 1050.0},
        peak_closes={("2330", "short_term"): 1120.0},  # 1120 * 0.95 = 1064 > current 1050 -> stop triggered!
    )

    assert summary.net_contributed_capital == pytest.approx(250_000.0)
    assert summary.total_dividends == pytest.approx(1_200.0)
    assert len(summary.positions) == 2

    st_row = summary.positions[summary.positions["strategy_mode"] == "short_term"].iloc[0]
    lt_row = summary.positions[summary.positions["strategy_mode"] == "long_term"].iloc[0]
    assert st_row["shares"] == 30
    assert lt_row["shares"] == 40
    assert lt_row["dividends_received"] == pytest.approx(1_200.0)
    assert lt_row["div_adj_cost"] < lt_row["avg_buy_price"]
    assert st_row["trailing_stop_price"] == pytest.approx(1120.0 * 0.95)

    # Alerts should detect short_term trailing stop breach (1050 <= 1064)
    # AND long_term monthly revenue deterioration if we insert bad revenue
    bad_rev = pd.DataFrame(
        {
            "stock_id": ["2330"] * 3,
            "year_month": ["2026-09", "2026-10", "2026-11"],
            "revenue": [1e9, 0.9e9, 0.8e9],
            "yoy_pct": [-5.0, -8.0, -12.0],
        }
    )
    upsert_monthly_revenue(bad_rev, db_path=db_file)
    assert len(load_monthly_revenue("2330", db_path=db_file)) == 3

    alerts = generate_portfolio_alerts(summary.positions, db_path=db_file)
    titles = [a.title for a in alerts]
    assert any("移動停損" in t for t in titles)
    assert any("基本面惡化警示" in t for t in titles)

    # Test delete transaction
    first_id = int(tx_df.iloc[0]["id"])
    assert delete_portfolio_transaction(first_id, db_path=db_file) == 1


def test_tomorrow_odd_lot_order_calculator_and_breakeven():
    est_st = calculate_odd_lot_order(
        stock_id="2330",
        ref_price=1000.0,
        budget=40_000.0,
        security_type="stock",
        odd_lot=True,
        slippage=0.0015,
        strategy_mode="short_term",
        total_equity=200_000.0,
    )
    assert est_st.shares == 39  # 39 * 1001.5 = 39058.5 + 15 fee <= 40000
    assert est_st.total_cash_needed <= 40_000.0
    assert est_st.exceeds_short_term_limit is False
    assert est_st.stop_loss_price == pytest.approx(950.0)
    # Breakeven price must exceed exec price to cover sell fee + 0.3% stock tax
    assert est_st.breakeven_sell_price > est_st.exec_price_with_slippage

    # Exceeding 20% limit in short_term triggers warning flag
    est_over = calculate_odd_lot_order(
        stock_id="2330",
        ref_price=100.0,
        budget=60_000.0,
        security_type="stock",
        strategy_mode="short_term",
        total_equity=200_000.0,
    )
    assert est_over.exceeds_short_term_limit is True

    # ETF breakeven should be lower than stock breakeven for identical cost due to 0.1% vs 0.3% tax
    be_stock = compute_breakeven_sell_price(40_000.0, 400, security_type="stock", odd_lot=True)
    be_etf = compute_breakeven_sell_price(40_000.0, 400, security_type="etf", odd_lot=True)
    assert be_etf < be_stock
