"""Unit tests for SQLite WAL database, parsers, security filters, and institutional lag cache logic."""

from __future__ import annotations

import pandas as pd

from data_fetcher import (
    _should_use_snapshot_cache,
    classify_security,
    parse_float,
    parse_roc_date,
    parse_tpex_3insti,
    parse_twse_t86,
)
from db import (
    add_to_watchlist,
    get_connection,
    get_latest_snapshot_info,
    init_db,
    list_watchlist,
    load_market_snapshot,
    load_stock_history,
    remove_from_watchlist,
    upsert_market_snapshot,
    upsert_stock_enrichment,
    upsert_stock_ohlcv,
)


def test_sqlite_wal_mode_and_watchlist(tmp_path):
    db_file = tmp_path / "test.db"
    init_db(db_file)

    with get_connection(db_file) as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    assert str(mode).lower() == "wal"

    add_to_watchlist("2330", "short_term", "台積電", "TWSE", db_path=db_file)
    add_to_watchlist("2330", "long_term", "台積電", "TWSE", db_path=db_file)
    add_to_watchlist("00878", "long_term", "國泰永續高股息", "TWSE", db_path=db_file)

    assert len(list_watchlist("short_term", db_path=db_file)) == 1
    assert len(list_watchlist("long_term", db_path=db_file)) == 2

    remove_from_watchlist("2330", "short_term", db_path=db_file)
    assert len(list_watchlist("short_term", db_path=db_file)) == 0
    assert len(list_watchlist("long_term", db_path=db_file)) == 2


def test_ohlcv_full_overwrite_preserves_finmind_enrichment(tmp_path):
    db_file = tmp_path / "hist.db"
    init_db(db_file)

    ohlcv_old = pd.DataFrame(
        {
            "trade_date": ["2023-01-03", "2024-01-03", "2024-01-04"],
            "open": [100.0, 110.0, 112.0],
            "high": [101.0, 111.0, 113.0],
            "low": [99.0, 109.0, 111.0],
            "close": [100.0, 110.0, 112.0],
            "volume": [1_000_000] * 3,
            "dividends": [0.0, 0.0, 0.0],
        }
    )
    upsert_stock_ohlcv("2330", ohlcv_old, db_path=db_file)

    enrich = pd.DataFrame(
        {
            "trade_date": ["2024-01-03", "2024-01-04"],
            "foreign_net": [500_000, -200_000],
            "trust_net": [100_000, 50_000],
            "dealer_net": [10_000, -10_000],
            "inst_total_net": [610_000, -160_000],
            "pe_ratio": [18.5, 18.8],
            "pb_ratio": [4.2, 4.3],
            "dividend_yield": [2.1, 2.0],
        }
    )
    upsert_stock_enrichment("2330", enrich, db_path=db_file)

    # Full 3y overwrite with adjusted prices (starts at 2024-01-03, dropping old 2023-01-03 seam)
    ohlcv_new = pd.DataFrame(
        {
            "trade_date": ["2024-01-03", "2024-01-04", "2024-01-05"],
            "open": [105.0, 107.0, 109.0],
            "high": [106.0, 108.0, 110.0],
            "low": [104.0, 106.0, 108.0],
            "close": [105.0, 107.0, 109.0],
            "volume": [1_200_000] * 3,
            "dividends": [0.0, 0.0, 3.0],
        }
    )
    upsert_stock_ohlcv("2330", ohlcv_new, db_path=db_file, replace_older_than_window=True)

    loaded = load_stock_history("2330", db_path=db_file)
    assert list(loaded["trade_date"]) == ["2024-01-03", "2024-01-04", "2024-01-05"]
    # Prices overwritten cleanly
    assert loaded.loc[0, "close"] == 105.0
    # FinMind institutional & valuation enrichment preserved!
    assert loaded.loc[0, "foreign_net"] == 500_000
    assert loaded.loc[0, "pe_ratio"] == 18.5


def test_security_classification_and_parsers():
    assert classify_security("2330") == "stock"
    assert classify_security("6488") == "stock"
    assert classify_security("0050") == "etf"
    assert classify_security("00878") == "etf"
    assert classify_security("00679B") == "etf"
    assert classify_security("00400A") == "etf"
    # Exclude 6-digit warrants and preferred shares
    assert classify_security("030001") is None
    assert classify_security("701234") is None
    assert classify_security("08123P") is None
    assert classify_security("2881A") is None

    assert parse_roc_date("1151224") == "2026-12-24"
    assert parse_roc_date("115/12/24") == "2026-12-24"
    assert parse_float("1,234.56") == 1234.56
    assert parse_float("--") is None
    assert parse_float("X0.00") == 0.0


def test_t86_checks_stat_ok_and_tpex_handles_space_typo():
    # T86 with stat != OK must return empty DataFrame
    bad_t86 = {"stat": "很抱歉，沒有符合條件的資料!", "data": [["2330", "台積電"]]}
    assert parse_twse_t86(bad_t86).empty

    good_t86 = {
        "stat": "OK",
        "fields": [
            "證券代號",
            "證券名稱",
            "外陸資買賣超股數(不含外資自營商)",
            "外資自營商買賣超股數",
            "投信買賣超股數",
            "自營商買賣超股數",
            "三大法人買賣超股數",
        ],
        "data": [["2330", "台積電", "3,014,681", "0", "134,312", "652,926", "3,801,919"]],
    }
    parsed_t86 = parse_twse_t86(good_t86)
    assert len(parsed_t86) == 1
    assert parsed_t86.iloc[0]["foreign_net"] == 3_014_681
    assert parsed_t86.iloc[0]["inst_total_net"] == 3_801_919

    tpex_raw = [
        {
            "SecuritiesCompanyCode": "6488",
            "ForeignInvestorsInclude MainlandAreaInvestors-Difference": "120000",
            "SecuritiesInvestmentTrustCompanies-Difference": "50000",
            "Dealers-Difference": "-10000",
            "TotalDifference": "160000",
        }
    ]
    parsed_tpex = parse_tpex_3insti(tpex_raw)
    assert len(parsed_tpex) == 1
    assert parsed_tpex.iloc[0]["foreign_net"] == 120_000
    assert parsed_tpex.iloc[0]["inst_total_net"] == 160_000


def test_snapshot_cache_refetches_when_institutional_is_mostly_null(tmp_path):
    db_file = tmp_path / "snap.db"
    snap_no_inst = pd.DataFrame(
        [
            {
                "trade_date": "2026-12-27",
                "stock_id": "2330",
                "stock_name": "台積電",
                "market": "TWSE",
                "security_type": "stock",
                "close": 1000.0,
                "volume": 20_000_000,
                "inst_total_net": None,
                "updated_at": "2026-12-27T14:35:00",
            }
        ]
    )
    upsert_market_snapshot(snap_no_inst, db_path=db_file)
    info = get_latest_snapshot_info(db_file)
    use_cache, _ = _should_use_snapshot_cache(info, today_str="2026-12-27")
    assert use_cache is False  # Must allow re-fetch after 15:30!

    # Now update with institutional data
    snap_with_inst = snap_no_inst.copy()
    snap_with_inst["inst_total_net"] = 3_800_000
    upsert_market_snapshot(snap_with_inst, db_path=db_file)
    info2 = get_latest_snapshot_info(db_file)
    use_cache2, _ = _should_use_snapshot_cache(info2, today_str="2026-12-27")
    assert use_cache2 is True
    assert load_market_snapshot(db_path=db_file).iloc[0]["inst_total_net"] == 3_800_000
