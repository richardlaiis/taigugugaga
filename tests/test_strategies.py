"""Unit tests for dual strategy screeners, safety filters, and explainable diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from strategies import (
    apply_safety_filters,
    diagnose_long_term,
    diagnose_short_term,
    generate_long_term_signals,
    generate_short_term_signals,
    screen_long_term,
    screen_short_term,
)


def test_safety_filters_block_illiquid_and_penny_stocks():
    snap = pd.DataFrame(
        [
            {"stock_id": "2330", "stock_name": "台積電", "market": "TWSE", "security_type": "stock", "close": 1000.0, "volume": 20_000_000},
            {"stock_id": "9991", "stock_name": "低量股", "market": "TWSE", "security_type": "stock", "close": 50.0, "volume": 100_000},
            {"stock_id": "9992", "stock_name": "雞蛋水餃股", "market": "TPEx", "security_type": "stock", "close": 8.5, "volume": 2_000_000},
            {"stock_id": "00878", "stock_name": "國泰永續高股息", "market": "TWSE", "security_type": "etf", "close": 22.5, "volume": 50_000_000},
        ]
    )
    res = apply_safety_filters(snap)
    assert list(res["stock_id"]) == ["2330", "00878"]

    etf_only = apply_safety_filters(snap, security_filter="etf")
    assert list(etf_only["stock_id"]) == ["00878"]


def test_screeners_stay_isolated_and_explainable():
    snap = pd.DataFrame(
        [
            {
                "trade_date": "2026-12-24",
                "stock_id": "2330",
                "stock_name": "台積電",
                "market": "TWSE",
                "security_type": "stock",
                "open": 1050.0,
                "high": 1085.0,
                "low": 1045.0,
                "close": 1080.0,
                "change": 35.0,
                "change_pct": 3.35,
                "volume": 25_000_000,
                "pe_ratio": 22.0,
                "dividend_yield": 1.6,
                "pb_ratio": 6.5,
                "foreign_net": 3_000_000,
                "trust_net": 800_000,
                "dealer_net": 200_000,
                "inst_total_net": 4_000_000,
            },
            {
                "trade_date": "2026-12-24",
                "stock_id": "2412",
                "stock_name": "中華電",
                "market": "TWSE",
                "security_type": "stock",
                "open": 124.0,
                "high": 124.5,
                "low": 123.0,
                "close": 123.5,
                "change": -0.5,
                "change_pct": -0.40,
                "volume": 8_000_000,
                "pe_ratio": 14.0,
                "dividend_yield": 6.1,
                "pb_ratio": 1.15,
                "foreign_net": -100_000,
                "trust_net": 0,
                "dealer_net": 0,
                "inst_total_net": -100_000,
            },
        ]
    )
    st_top = screen_short_term(snap, top_n=20)
    lt_top = screen_long_term(snap, top_n=20)

    assert st_top.iloc[0]["stock_id"] == "2330"
    assert lt_top.iloc[0]["stock_id"] == "2412"
    assert len(st_top.iloc[0]["reasons"]) > 0
    assert len(lt_top.iloc[0]["reasons"]) > 0


def test_diagnosis_cards_include_reasons_and_mode():
    n = 150
    dates = pd.bdate_range("2025-01-02", periods=n).strftime("%Y-%m-%d")
    prices = np.linspace(100.0, 125.0, n)
    df = pd.DataFrame(
        {
            "trade_date": dates,
            "open": prices - 0.5,
            "high": prices + 1.0,
            "low": prices - 1.0,
            "close": prices,
            "volume": [3_000_000] * n,
            "dividends": [0.0] * (n - 1) + [4.0],
        }
    )

    st_sig = generate_short_term_signals(df)
    st_diag = diagnose_short_term(st_sig)
    assert st_diag.strategy_mode == "short_term"
    assert len(st_diag.reasons) >= 2
    assert "停損" in st_diag.risk_reminder

    lt_sig = generate_long_term_signals(df)
    lt_diag = diagnose_long_term(lt_sig, snapshot_row={"dividend_yield": 5.2, "pe_ratio": 13.5, "pb_ratio": 1.4})
    assert lt_diag.strategy_mode == "long_term"
    assert len(lt_diag.reasons) >= 2
    assert "不套用短線緊密停損" in lt_diag.risk_reminder
