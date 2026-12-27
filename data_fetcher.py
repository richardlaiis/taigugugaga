"""Two-stage rate-limit-safe free data pipeline for Taiwan stocks (TWSE / TPEx / yfinance / FinMind)."""

from __future__ import annotations

import logging
import os
import re
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from db import (
    DEFAULT_DB_PATH,
    get_latest_market_revenue_map,
    get_latest_snapshot_info,
    get_monthly_revenue_snapshot_info,
    get_stock_history_meta,
    get_stock_snapshot_row,
    load_market_snapshot,
    load_monthly_revenue,
    load_stock_history,
    sync_snapshot_to_history,
    upsert_market_snapshot,
    upsert_monthly_revenue,
    upsert_stock_enrichment,
    upsert_stock_ohlcv,
)

logger = logging.getLogger(__name__)

# Stage 1 official free bulk endpoints (< 10 HTTP requests total for entire market)
TWSE_STOCK_DAY_ALL_URL = "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL"
TWSE_BWIBBU_ALL_URL = "https://openapi.twse.com.tw/v1/exchangeReport/BWIBBU_ALL"
TWSE_T86_URL = "https://www.twse.com.tw/rwd/zh/fund/T86"

TPEX_DAILY_QUOTES_URL = "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes"
TPEX_PERATIO_URL = "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_peratio_analysis"
TPEX_3INSTI_URL = "https://www.tpex.org.tw/openapi/v1/tpex_3insti_daily_trading"

TWSE_MONTHLY_REV_URL = "https://openapi.twse.com.tw/v1/opendata/t187ap05_L"
TPEX_MONTHLY_REV_URL = "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap05_O"

FINMIND_API_URL = "https://api.finmindtrade.com/api/v4/data"

_COMMON_STOCK_RE = re.compile(r"^[1-9]\d{3}$")
_ETF_RE = re.compile(r"^00\d{2,4}[A-Z]?$")


def classify_security(stock_id: Any) -> str | None:
    """Keep 4-digit common stocks and Taiwan ETFs (0050, 00878, 00679B, etc.); exclude 6-digit warrants."""
    if stock_id is None:
        return None
    code = str(stock_id).strip()
    if _COMMON_STOCK_RE.fullmatch(code):
        return "stock"
    if _ETF_RE.fullmatch(code):
        return "etf"
    return None


def parse_roc_date(value: Any) -> str | None:
    """Convert ROC date strings ('1151224', '115/12/24') or ISO dates into 'YYYY-MM-DD'."""
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None

    # Already YYYY-MM-DD
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return s
    # YYYYMMDD
    if re.fullmatch(r"\d{8}", s):
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    # ROC with slashes/dashes e.g. 115/12/24
    m = re.fullmatch(r"(\d{2,3})[/-](\d{1,2})[/-](\d{1,2})", s)
    if m:
        year = int(m.group(1)) + 1911
        return f"{year:04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    # ROC compact 7 digits e.g. 1151224 (or 6 digits 991231)
    m = re.fullmatch(r"(\d{2,3})(\d{2})(\d{2})", s)
    if m:
        year = int(m.group(1)) + 1911
        return f"{year:04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    return None


def parse_float(value: Any) -> float | None:
    """Parse numeric strings containing commas, '+', '-', '--', 'X0.00', 'N/A', etc."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, (int, float, np.number)):
        return float(value)
    s = str(value).strip().replace(",", "").replace(" ", "")
    if not s or s in ("-", "--", "---", "N/A", "nan", "None", "除息", "除權", "除權息"):
        return None
    if s.startswith("X") or s.startswith("x"):
        # TWSE marks ex-dividend/split change with leading 'X' (e.g. 'X0.00')
        s = s[1:]
    try:
        return float(s)
    except ValueError:
        return None


def parse_int(value: Any) -> int | None:
    val = parse_float(value)
    if val is None:
        return None
    return int(round(val))


def _build_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            ),
            "Accept": "application/json, text/plain, */*",
        }
    )
    return session


def _get_json_with_retry(
    session: requests.Session,
    url: str,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 20.0,
    max_retries: int = 3,
    backoff_base: float = 0.8,
) -> Any:
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = session.get(url, params=params, headers=headers, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            last_err = exc
            if attempt < max_retries - 1:
                time.sleep(backoff_base * (2**attempt))
    raise RuntimeError(f"Failed to fetch {url}: {last_err}") from last_err


# =============================================================================
# Stage 1: TWSE & TPEx Official Bulk Daily Snapshot Parsers
# =============================================================================


def parse_twse_stock_day_all(payload: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for item in payload:
        code = str(item.get("Code", "")).strip()
        sec_type = classify_security(code)
        if not sec_type:
            continue
        td = parse_roc_date(item.get("Date"))
        close = parse_float(item.get("ClosingPrice"))
        if not td or close is None or close <= 0:
            continue
        change = parse_float(item.get("Change"))
        prev_close = (close - change) if change is not None else None
        change_pct = (
            round((change / prev_close) * 100.0, 2)
            if (change is not None and prev_close is not None and prev_close > 0)
            else None
        )
        rows.append(
            {
                "trade_date": td,
                "stock_id": code,
                "stock_name": str(item.get("Name", "")).strip(),
                "market": "TWSE",
                "security_type": sec_type,
                "open": parse_float(item.get("OpeningPrice")),
                "high": parse_float(item.get("HighestPrice")),
                "low": parse_float(item.get("LowestPrice")),
                "close": close,
                "change": change,
                "change_pct": change_pct,
                "volume": parse_int(item.get("TradeVolume")),  # already in shares (股數)
                "trade_value": parse_float(item.get("TradeValue")),
            }
        )
    return pd.DataFrame(rows)


def parse_twse_bwibbu_all(payload: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for item in payload:
        code = str(item.get("Code", "")).strip()
        if not classify_security(code):
            continue
        rows.append(
            {
                "stock_id": code,
                "pe_ratio": parse_float(item.get("PEratio")),
                "dividend_yield": parse_float(item.get("DividendYield")),
                "pb_ratio": parse_float(item.get("PBratio")),
            }
        )
    return pd.DataFrame(rows)


def parse_twse_t86(payload: dict[str, Any]) -> pd.DataFrame:
    """Parse TWSE RWD T86 JSON. Explicitly checks stat == 'OK'."""
    if not isinstance(payload, dict) or payload.get("stat") != "OK":
        return pd.DataFrame(
            columns=["stock_id", "foreign_net", "trust_net", "dealer_net", "inst_total_net"]
        )

    fields = [str(f).strip() for f in payload.get("fields", [])]
    data_rows = payload.get("data", [])
    if not fields or not data_rows:
        return pd.DataFrame(
            columns=["stock_id", "foreign_net", "trust_net", "dealer_net", "inst_total_net"]
        )

    idx_code = 0
    idx_f_main = next((i for i, f in enumerate(fields) if "外陸資買賣超股數" in f), None)
    idx_f_dealer = next((i for i, f in enumerate(fields) if "外資自營商買賣超股數" in f), None)
    idx_trust = next((i for i, f in enumerate(fields) if "投信買賣超股數" in f), None)
    idx_dealer = next((i for i, f in enumerate(fields) if f == "自營商買賣超股數"), None)
    idx_total = next((i for i, f in enumerate(fields) if "三大法人買賣超股數" in f), None)

    rows: list[dict[str, Any]] = []
    for r in data_rows:
        if len(r) <= idx_code:
            continue
        code = str(r[idx_code]).strip()
        if not classify_security(code):
            continue

        f_main = parse_int(r[idx_f_main]) if idx_f_main is not None and idx_f_main < len(r) else None
        f_dlr = parse_int(r[idx_f_dealer]) if idx_f_dealer is not None and idx_f_dealer < len(r) else 0
        foreign_net = (f_main + (f_dlr or 0)) if f_main is not None else None

        trust_net = parse_int(r[idx_trust]) if idx_trust is not None and idx_trust < len(r) else None
        dealer_net = parse_int(r[idx_dealer]) if idx_dealer is not None and idx_dealer < len(r) else None
        total_net = parse_int(r[idx_total]) if idx_total is not None and idx_total < len(r) else None

        rows.append(
            {
                "stock_id": code,
                "foreign_net": foreign_net,  # shares (股數)
                "trust_net": trust_net,  # shares (股數)
                "dealer_net": dealer_net,  # shares (股數)
                "inst_total_net": total_net,  # shares (股數)
            }
        )
    return pd.DataFrame(rows)


def parse_tpex_daily_quotes(payload: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for item in payload:
        code = str(item.get("SecuritiesCompanyCode", "")).strip()
        sec_type = classify_security(code)
        if not sec_type:
            continue
        td = parse_roc_date(item.get("Date"))
        close = parse_float(item.get("Close"))
        if not td or close is None or close <= 0:
            continue
        change = parse_float(item.get("Change"))
        prev_close = (close - change) if change is not None else None
        change_pct = (
            round((change / prev_close) * 100.0, 2)
            if (change is not None and prev_close is not None and prev_close > 0)
            else None
        )
        rows.append(
            {
                "trade_date": td,
                "stock_id": code,
                "stock_name": str(item.get("CompanyName", "")).strip(),
                "market": "TPEx",
                "security_type": sec_type,
                "open": parse_float(item.get("Open")),
                "high": parse_float(item.get("High")),
                "low": parse_float(item.get("Low")),
                "close": close,
                "change": change,
                "change_pct": change_pct,
                "volume": parse_int(item.get("TradingShares")),  # already in shares (股數)
                "trade_value": parse_float(item.get("TransactionAmount")),
            }
        )
    return pd.DataFrame(rows)


def parse_tpex_peratio(payload: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for item in payload:
        code = str(item.get("SecuritiesCompanyCode", "")).strip()
        if not classify_security(code):
            continue
        rows.append(
            {
                "stock_id": code,
                "pe_ratio": parse_float(item.get("PriceEarningRatio")),
                "dividend_yield": parse_float(item.get("YieldRatio")),
                "pb_ratio": parse_float(item.get("PriceBookRatio")),
            }
        )
    return pd.DataFrame(rows)


def parse_tpex_3insti(payload: list[dict[str, Any]]) -> pd.DataFrame:
    """Parse TPEx 3insti JSON with normalized keys (handles TPEx space typos). All in shares."""
    rows: list[dict[str, Any]] = []
    for item in payload:
        code = str(item.get("SecuritiesCompanyCode", "")).strip()
        if not classify_security(code):
            continue
        norm = {re.sub(r"\s+", "", str(k)).lower(): v for k, v in item.items()}
        foreign_net = parse_int(
            norm.get("foreigninvestorsincludemainlandareainvestors-difference")
            or norm.get("foreigninvestorsincludemainlandareainvestors(foreigndealersexcluded)-difference")
        )
        trust_net = parse_int(norm.get("securitiesinvestmenttrustcompanies-difference"))
        dealer_net = parse_int(norm.get("dealers-difference"))
        total_net = parse_int(norm.get("totaldifference"))
        rows.append(
            {
                "stock_id": code,
                "foreign_net": foreign_net,  # shares (股數)
                "trust_net": trust_net,  # shares (股數)
                "dealer_net": dealer_net,  # shares (股數)
                "inst_total_net": total_net,  # shares (股數)
            }
        )
    return pd.DataFrame(rows)


def _should_use_snapshot_cache(info: dict[str, Any], today_str: str) -> tuple[bool, str]:
    """Return (use_cache, reason). Re-fetches if institutional coverage is near-empty."""
    if not info.get("trade_date") or info.get("row_count", 0) == 0:
        return False, "本機尚無快照資料"

    updated_date = str(info.get("updated_at") or "")[:10]
    inst_cov = float(info.get("inst_coverage_ratio", 0.0))

    # Post-market institutional lag guard: if institutional net is mostly NULL (<10%), allow refresh
    if inst_cov < 0.10:
        return False, "先前快照缺少盤後三大法人資料，自動重新補抓"

    if info["trade_date"] == today_str or updated_date == today_str:
        return True, f"命中本機 SQLite 快取（交易日 {info['trade_date']}，共 {info['row_count']} 檔）"

    return False, "本機快照日期已過期，更新最新全市場快照"


def fetch_market_daily_snapshot(
    db_path: str | Path = DEFAULT_DB_PATH,
    force_refresh: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Stage 1: Fetch full-market daily snapshot (TWSE + TPEx) in <= 6 HTTP requests, cache-first."""
    today_str = date.today().isoformat()
    cache_info = get_latest_snapshot_info(db_path)

    if not force_refresh:
        use_cache, reason = _should_use_snapshot_cache(cache_info, today_str)
        if use_cache:
            df = load_market_snapshot(trade_date=cache_info["trade_date"], db_path=db_path)
            return df, {
                "from_cache": True,
                "trade_date": cache_info["trade_date"],
                "row_count": len(df),
                "inst_coverage_ratio": cache_info["inst_coverage_ratio"],
                "message": reason,
                "warnings": [],
            }

    session = _build_session()
    warnings: list[str] = []
    frames: list[pd.DataFrame] = []

    # --- TWSE (3 requests) ---
    try:
        twse_day_raw = _get_json_with_retry(session, TWSE_STOCK_DAY_ALL_URL)
        twse_df = parse_twse_stock_day_all(twse_day_raw)
        time.sleep(0.35)

        if not twse_df.empty:
            twse_date = str(twse_df["trade_date"].mode().iloc[0])
            try:
                twse_val_raw = _get_json_with_retry(session, TWSE_BWIBBU_ALL_URL)
                twse_val_df = parse_twse_bwibbu_all(twse_val_raw)
                if not twse_val_df.empty:
                    twse_df = twse_df.merge(twse_val_df, on="stock_id", how="left")
            except Exception as exc:
                warnings.append(f"TWSE 估值端點抓取失敗：{exc}")
            time.sleep(0.35)

            try:
                t86_date = twse_date.replace("-", "")
                t86_raw = _get_json_with_retry(
                    session,
                    TWSE_T86_URL,
                    params={"response": "json", "date": t86_date, "selectType": "ALLBUT0999"},
                )
                if not isinstance(t86_raw, dict) or t86_raw.get("stat") != "OK":
                    warnings.append(
                        f"TWSE T86 ({t86_date}) 尚未公布或回傳 stat={t86_raw.get('stat') if isinstance(t86_raw, dict) else 'invalid'}"
                    )
                else:
                    t86_df = parse_twse_t86(t86_raw)
                    if not t86_df.empty:
                        twse_df = twse_df.merge(t86_df, on="stock_id", how="left")
            except Exception as exc:
                warnings.append(f"TWSE T86 三大法人端點抓取失敗：{exc}")

            frames.append(twse_df)
    except Exception as exc:
        warnings.append(f"TWSE 日收盤快照抓取失敗：{exc}")

    time.sleep(0.35)

    # --- TPEx (3 requests) ---
    try:
        tpex_day_raw = _get_json_with_retry(session, TPEX_DAILY_QUOTES_URL)
        tpex_df = parse_tpex_daily_quotes(tpex_day_raw)
        time.sleep(0.35)

        if not tpex_df.empty:
            try:
                tpex_val_raw = _get_json_with_retry(session, TPEX_PERATIO_URL)
                tpex_val_df = parse_tpex_peratio(tpex_val_raw)
                if not tpex_val_df.empty:
                    tpex_df = tpex_df.merge(tpex_val_df, on="stock_id", how="left")
            except Exception as exc:
                warnings.append(f"TPEx 估值端點抓取失敗：{exc}")
            time.sleep(0.35)

            try:
                tpex_inst_raw = _get_json_with_retry(session, TPEX_3INSTI_URL)
                tpex_inst_df = parse_tpex_3insti(tpex_inst_raw)
                if not tpex_inst_df.empty:
                    tpex_df = tpex_df.merge(tpex_inst_df, on="stock_id", how="left")
            except Exception as exc:
                warnings.append(f"TPEx 三大法人端點抓取失敗：{exc}")

            frames.append(tpex_df)
    except Exception as exc:
        warnings.append(f"TPEx 日收盤快照抓取失敗：{exc}")

    if not frames:
        # Fallback to existing cache if network completely failed
        if cache_info.get("trade_date"):
            df = load_market_snapshot(trade_date=cache_info["trade_date"], db_path=db_path)
            warnings.append("即時抓取失敗，已退回顯示本機既有快取。")
            return df, {
                "from_cache": True,
                "trade_date": cache_info["trade_date"],
                "row_count": len(df),
                "inst_coverage_ratio": cache_info["inst_coverage_ratio"],
                "message": "網路異常，退回既有快取",
                "warnings": warnings,
            }
        raise RuntimeError(f"全市場快照抓取失敗：{'; '.join(warnings)}")

    combined = pd.concat(frames, ignore_index=True)
    # Normalize trade_date if TWSE & TPEx match; keep each market's exact reported date
    upsert_market_snapshot(combined, db_path=db_path)

    latest_info = get_latest_snapshot_info(db_path)
    df = load_market_snapshot(trade_date=latest_info["trade_date"], db_path=db_path)
    return df, {
        "from_cache": False,
        "trade_date": latest_info["trade_date"],
        "row_count": len(df),
        "inst_coverage_ratio": latest_info["inst_coverage_ratio"],
        "message": f"已完成全市場快照更新（交易日 {latest_info['trade_date']}，共 {len(df)} 檔）",
        "warnings": warnings,
    }


# =============================================================================
# Stage 2: On-Demand Deep Stock History (yfinance 3y full overwrite + FinMind incremental)
# =============================================================================


def _fetch_yfinance_3y(stock_id: str, market: str | None = None, years: int = 3) -> tuple[pd.DataFrame, str]:
    """Fetch full 3y dividend-adjusted OHLCV & dividends via yf.Ticker().history() (no MultiIndex)."""
    sid = stock_id.strip()
    if market == "TWSE":
        candidates = [(f"{sid}.TW", "TWSE"), (f"{sid}.TWO", "TPEx")]
    elif market == "TPEx":
        candidates = [(f"{sid}.TWO", "TPEx"), (f"{sid}.TW", "TWSE")]
    else:
        candidates = [(f"{sid}.TW", "TWSE"), (f"{sid}.TWO", "TPEx")]

    period_str = f"{years}y"
    last_err: Exception | None = None
    for symbol, resolved_market in candidates:
        try:
            ticker = yf.Ticker(symbol)
            hist = ticker.history(period=period_str, auto_adjust=True, actions=True)
            if hist is None or hist.empty:
                continue
            hist = hist.reset_index()
            date_col = "Date" if "Date" in hist.columns else hist.columns[0]
            dates = pd.to_datetime(hist[date_col]).dt.strftime("%Y-%m-%d")
            out = pd.DataFrame(
                {
                    "trade_date": dates,
                    "open": pd.to_numeric(hist["Open"], errors="coerce"),
                    "high": pd.to_numeric(hist["High"], errors="coerce"),
                    "low": pd.to_numeric(hist["Low"], errors="coerce"),
                    "close": pd.to_numeric(hist["Close"], errors="coerce"),
                    "volume": pd.to_numeric(hist["Volume"], errors="coerce").fillna(0).astype("int64"),
                    "dividends": pd.to_numeric(
                        hist["Dividends"] if "Dividends" in hist.columns else 0.0,
                        errors="coerce",
                    ).fillna(0.0),
                }
            )
            out = out.dropna(subset=["open", "high", "low", "close"])
            out = out[out["close"] > 0].drop_duplicates(subset=["trade_date"]).sort_values("trade_date")
            if not out.empty:
                return out.reset_index(drop=True), resolved_market
        except Exception as exc:
            last_err = exc
            continue

    raise RuntimeError(f"無法從 yfinance 取得 {sid} 的歷史股價：{last_err}")


def _fetch_finmind_dataset(
    session: requests.Session,
    dataset: str,
    stock_id: str,
    start_date: str,
    end_date: str,
    token: str = "",
) -> list[dict[str, Any]]:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    params = {
        "dataset": dataset,
        "data_id": stock_id.strip(),
        "start_date": start_date,
        "end_date": end_date,
    }
    payload = _get_json_with_retry(session, FINMIND_API_URL, params=params, headers=headers, timeout=8.0, max_retries=1)
    if not isinstance(payload, dict) or payload.get("status") != 200:
        msg = payload.get("msg") if isinstance(payload, dict) else "invalid response"
        raise RuntimeError(f"FinMind {dataset} 回傳異常：{msg}")
    return payload.get("data", []) or []


def _parse_finmind_institutional(rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["trade_date", "foreign_net", "trust_net", "dealer_net", "inst_total_net"])
    df = pd.DataFrame(rows)
    if df.empty or "date" not in df.columns or "name" not in df.columns:
        return pd.DataFrame(columns=["trade_date", "foreign_net", "trust_net", "dealer_net", "inst_total_net"])

    df["net"] = pd.to_numeric(df["buy"], errors="coerce").fillna(0) - pd.to_numeric(df["sell"], errors="coerce").fillna(0)
    piv = df.pivot_table(index="date", columns="name", values="net", aggfunc="sum", fill_value=0.0)

    foreign = piv.get("Foreign_Investor", 0.0) + piv.get("Foreign_Dealer_Self", 0.0)
    trust = piv.get("Investment_Trust", 0.0)
    dealer = piv.get("Dealer_self", 0.0) + piv.get("Dealer_Hedging", 0.0)
    total = foreign + trust + dealer

    out = pd.DataFrame(
        {
            "trade_date": piv.index.astype(str),
            "foreign_net": np.round(foreign).astype("int64"),
            "trust_net": np.round(trust).astype("int64"),
            "dealer_net": np.round(dealer).astype("int64"),
            "inst_total_net": np.round(total).astype("int64"),
        }
    ).reset_index(drop=True)
    return out


def _parse_finmind_per(rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["trade_date", "pe_ratio", "pb_ratio", "dividend_yield"])
    df = pd.DataFrame(rows)
    if df.empty or "date" not in df.columns:
        return pd.DataFrame(columns=["trade_date", "pe_ratio", "pb_ratio", "dividend_yield"])
    out = pd.DataFrame(
        {
            "trade_date": df["date"].astype(str),
            "pe_ratio": pd.to_numeric(df.get("PER"), errors="coerce"),
            "pb_ratio": pd.to_numeric(df.get("PBR"), errors="coerce"),
            "dividend_yield": pd.to_numeric(df.get("dividend_yield"), errors="coerce"),
        }
    )
    return out.drop_duplicates(subset=["trade_date"]).reset_index(drop=True)


def _next_day_str(date_str: str) -> str:
    dt = datetime.strptime(date_str, "%Y-%m-%d").date() + timedelta(days=1)
    return dt.isoformat()


def fetch_stock_history(
    stock_id: str,
    db_path: str | Path = DEFAULT_DB_PATH,
    years: int = 3,
    market: str | None = None,
    force_refresh: bool = False,
    enable_finmind: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Stage 2: Fetch individual stock 3y dividend-adjusted history + incremental FinMind enrichment.

    - Whenever OHLCV is stale/missing, overwrites the full 3y OHLCV & dividends via
      `yf.Ticker(symbol).history(period='3y', auto_adjust=True, actions=True)` to prevent
      ex-dividend seam gaps.
    - FinMind institutional & historical valuation columns are updated incrementally only,
      preserving existing cached enrichment.
    """
    sid = stock_id.strip()
    snap_row = get_stock_snapshot_row(sid, db_path=db_path)
    resolved_market = market or (snap_row["market"] if snap_row else None)
    snap_info = get_latest_snapshot_info(db_path=db_path)
    target_latest_date = snap_info.get("trade_date")
    today_str = date.today().isoformat()

    meta = get_stock_history_meta(sid, db_path=db_path)
    warnings: list[str] = []

    is_fresh = False
    if not force_refresh and meta["row_count"] >= 120 and meta["max_date"]:
        updated_day = str(meta.get("updated_at") or "")[:10]
        if target_latest_date and meta["max_date"] >= target_latest_date:
            is_fresh = True
        elif updated_day == today_str:
            is_fresh = True

    from_cache = True
    if not is_fresh:
        from_cache = False
        ohlcv_df, resolved_market = _fetch_yfinance_3y(sid, market=resolved_market, years=years)
        upsert_stock_ohlcv(sid, ohlcv_df, db_path=db_path, replace_older_than_window=True)
        meta = get_stock_history_meta(sid, db_path=db_path)

    # Incremental FinMind enrichment (preserves existing cache)
    finmind_token = os.getenv("FINMIND_TOKEN", "").strip()
    if enable_finmind and meta["min_date"] and meta["max_date"]:
        session = _build_session()
        end_date = meta["max_date"]

        # 1. Incremental institutional chips
        inst_start = _next_day_str(meta["inst_max_date"]) if meta["inst_max_date"] else meta["min_date"]
        if inst_start <= end_date:
            try:
                inst_rows = _fetch_finmind_dataset(
                    session,
                    "TaiwanStockInstitutionalInvestorsBuySell",
                    sid,
                    start_date=inst_start,
                    end_date=end_date,
                    token=finmind_token,
                )
                inst_df = _parse_finmind_institutional(inst_rows)
                if not inst_df.empty:
                    upsert_stock_enrichment(sid, inst_df, db_path=db_path)
                time.sleep(0.25)
            except Exception as exc:
                warnings.append(f"FinMind 歷史籌碼補抓略過（已降級使用價量指標）：{exc}")

        # 2. Incremental historical PER/PBR/dividend_yield (skip for ETFs to save quota)
        if classify_security(sid) != "etf":
            val_start = _next_day_str(meta["val_max_date"]) if meta["val_max_date"] else meta["min_date"]
            if val_start <= end_date:
                try:
                    per_rows = _fetch_finmind_dataset(
                        session,
                        "TaiwanStockPER",
                        sid,
                        start_date=val_start,
                        end_date=end_date,
                        token=finmind_token,
                    )
                    per_df = _parse_finmind_per(per_rows)
                    if not per_df.empty:
                        upsert_stock_enrichment(sid, per_df, db_path=db_path)
                except Exception as exc:
                    warnings.append(f"FinMind 歷史估值補抓略過（將採因果 TTM 殖利率）：{exc}")

    # Always merge any cached snapshot institutional/valuation rows for matching trade dates
    sync_snapshot_to_history(sid, db_path=db_path)

    hist_df = load_stock_history(sid, db_path=db_path)
    return hist_df, {
        "from_cache": from_cache,
        "stock_id": sid,
        "market": resolved_market or "TWSE",
        "security_type": classify_security(sid) or "stock",
        "row_count": len(hist_df),
        "min_date": hist_df["trade_date"].iloc[0] if not hist_df.empty else None,
        "max_date": hist_df["trade_date"].iloc[-1] if not hist_df.empty else None,
        "has_finmind_token": bool(finmind_token),
        "warnings": warnings,
    }


# =============================================================================
# Monthly Revenue Pipeline (Stage 1 Official Bulk + Stage 2 FinMind History)
# =============================================================================


def parse_roc_year_month(value: Any) -> str | None:
    """Convert ROC year-month ('11511', '115/11') or ISO ('2026-11') into 'YYYY-MM'."""
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    if re.fullmatch(r"\d{4}-\d{2}", s):
        return s
    m = re.fullmatch(r"(\d{2,3})[/-](\d{1,2})", s)
    if m:
        return f"{int(m.group(1)) + 1911:04d}-{int(m.group(2)):02d}"
    m = re.fullmatch(r"(\d{2,3})(\d{2})", s)
    if m:
        return f"{int(m.group(1)) + 1911:04d}-{int(m.group(2)):02d}"
    return None


def parse_official_monthly_revenue(
    payload: list[dict[str, Any]],
    source: str,
) -> pd.DataFrame:
    """Parse TWSE t187ap05_L or TPEx mopsfin_t187ap05_O (revenue in 千元 -> unified to TWD 元)."""
    rows: list[dict[str, Any]] = []
    for item in payload:
        code = str(item.get("公司代號", "")).strip()
        if classify_security(code) != "stock":
            continue
        ym = parse_roc_year_month(item.get("資料年月"))
        if not ym:
            continue
        rev_k = parse_float(item.get("營業收入-當月營收"))
        rev_twd = (rev_k * 1000.0) if rev_k is not None else None
        rows.append(
            {
                "stock_id": code,
                "year_month": ym,
                "revenue": rev_twd,  # unified TWD 元
                "mom_pct": parse_float(item.get("營業收入-上月比較增減(%)")),
                "yoy_pct": parse_float(item.get("營業收入-去年同月增減(%)")),
                "cum_yoy_pct": parse_float(item.get("累計營業收入-前期比較增減(%)")),
                "source": source,
            }
        )
    return pd.DataFrame(rows)


def parse_finmind_monthly_revenue(stock_id: str, rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Parse FinMind TaiwanStockMonthRevenue (already in TWD 元) and compute exact MoM/YoY/CumYoY."""
    if not rows:
        return pd.DataFrame(columns=["stock_id", "year_month", "revenue", "mom_pct", "yoy_pct", "cum_yoy_pct", "source"])

    raw = pd.DataFrame(rows)
    if raw.empty or "revenue_year" not in raw.columns or "revenue_month" not in raw.columns:
        return pd.DataFrame(columns=["stock_id", "year_month", "revenue", "mom_pct", "yoy_pct", "cum_yoy_pct", "source"])

    raw["revenue_year"] = pd.to_numeric(raw["revenue_year"], errors="coerce")
    raw["revenue_month"] = pd.to_numeric(raw["revenue_month"], errors="coerce")
    raw["revenue"] = pd.to_numeric(raw["revenue"], errors="coerce")
    raw = raw.dropna(subset=["revenue_year", "revenue_month", "revenue"])
    if raw.empty:
        return pd.DataFrame(columns=["stock_id", "year_month", "revenue", "mom_pct", "yoy_pct", "cum_yoy_pct", "source"])

    raw["revenue_year"] = raw["revenue_year"].astype(int)
    raw["revenue_month"] = raw["revenue_month"].astype(int)
    raw["year_month"] = raw.apply(lambda r: f"{int(r['revenue_year']):04d}-{int(r['revenue_month']):02d}", axis=1)
    raw = raw.drop_duplicates(subset=["year_month"], keep="last").sort_values("year_month").reset_index(drop=True)

    # Build lookup by (year, month) for exact MoM, YoY, and YTD cumulative YoY
    rev_map: dict[tuple[int, int], float] = {
        (int(r["revenue_year"]), int(r["revenue_month"])): float(r["revenue"])
        for r in raw.to_dict(orient="records")
    }

    out_rows: list[dict[str, Any]] = []
    for r in raw.to_dict(orient="records"):
        y = int(r["revenue_year"])
        m = int(r["revenue_month"])
        rev = float(r["revenue"])

        prev_y, prev_m = (y - 1, 12) if m == 1 else (y, m - 1)
        prev_rev = rev_map.get((prev_y, prev_m))
        mom_pct = ((rev - prev_rev) / prev_rev * 100.0) if (prev_rev is not None and prev_rev > 0) else None

        last_yr_rev = rev_map.get((y - 1, m))
        yoy_pct = ((rev - last_yr_rev) / last_yr_rev * 100.0) if (last_yr_rev is not None and last_yr_rev > 0) else None

        # Cumulative YTD YoY if all months 1..m exist for both y and y-1
        cur_ytd = [rev_map.get((y, mm)) for mm in range(1, m + 1)]
        prev_ytd = [rev_map.get((y - 1, mm)) for mm in range(1, m + 1)]
        if all(v is not None for v in cur_ytd) and all(v is not None for v in prev_ytd):
            sum_cur = sum(float(v) for v in cur_ytd if v is not None)
            sum_prev = sum(float(v) for v in prev_ytd if v is not None)
            cum_yoy_pct = ((sum_cur - sum_prev) / sum_prev * 100.0) if sum_prev > 0 else None
        else:
            cum_yoy_pct = None

        out_rows.append(
            {
                "stock_id": stock_id.strip(),
                "year_month": r["year_month"],
                "revenue": rev,
                "mom_pct": round(mom_pct, 2) if mom_pct is not None else None,
                "yoy_pct": round(yoy_pct, 2) if yoy_pct is not None else None,
                "cum_yoy_pct": round(cum_yoy_pct, 2) if cum_yoy_pct is not None else None,
                "source": "finmind",
            }
        )
    return pd.DataFrame(out_rows)


def fetch_market_monthly_revenue_snapshot(
    db_path: str | Path = DEFAULT_DB_PATH,
    force_refresh: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Stage 1: Fetch latest market-wide monthly revenue (TWSE + TPEx in 2 requests), cache-first."""
    info = get_monthly_revenue_snapshot_info(db_path=db_path)
    today = date.today()
    if not force_refresh and info.get("latest_ym") and info.get("updated_at"):
        try:
            upd_dt = datetime.fromisoformat(str(info["updated_at"])).date()
            if (today - upd_dt).days <= 3 and info["row_count"] >= 500:
                df = get_latest_market_revenue_map(db_path=db_path)
                return df, {
                    "from_cache": True,
                    "latest_ym": info["latest_ym"],
                    "row_count": len(df),
                    "warnings": [],
                }
        except ValueError:
            pass

    session = _build_session()
    warnings: list[str] = []
    frames: list[pd.DataFrame] = []

    for url, source_label in (
        (TWSE_MONTHLY_REV_URL, "twse_openapi"),
        (TPEX_MONTHLY_REV_URL, "tpex_openapi"),
    ):
        try:
            raw = _get_json_with_retry(session, url)
            parsed = parse_official_monthly_revenue(raw, source=source_label)
            if not parsed.empty:
                frames.append(parsed)
        except Exception as exc:
            warnings.append(f"{source_label} 月營收抓取失敗：{exc}")
        time.sleep(0.35)

    if frames:
        combined = pd.concat(frames, ignore_index=True)
        upsert_monthly_revenue(combined, db_path=db_path)

    df = get_latest_market_revenue_map(db_path=db_path)
    new_info = get_monthly_revenue_snapshot_info(db_path=db_path)
    return df, {
        "from_cache": False if frames else True,
        "latest_ym": new_info.get("latest_ym"),
        "row_count": len(df),
        "warnings": warnings,
    }


def fetch_stock_monthly_revenue(
    stock_id: str,
    db_path: str | Path = DEFAULT_DB_PATH,
    years: int = 3,
    force_refresh: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Stage 2: Fetch individual stock monthly revenue history (skips ETFs, cache-first)."""
    sid = stock_id.strip()
    if classify_security(sid) == "etf":
        return pd.DataFrame(columns=["stock_id", "year_month", "revenue", "mom_pct", "yoy_pct", "cum_yoy_pct"]), {
            "from_cache": True,
            "skipped_etf": True,
            "row_count": 0,
            "warnings": [],
        }

    cached = load_monthly_revenue(sid, limit_months=years * 12, db_path=db_path)
    today = date.today()
    # Check if cache already has >= 18 months AND was updated within 7 days (or already has latest month)
    if not force_refresh and len(cached) >= 18:
        latest_upd = str(cached["updated_at"].max() or "")[:10]
        try:
            if latest_upd and (today - date.fromisoformat(latest_upd)).days <= 7:
                return cached, {
                    "from_cache": True,
                    "skipped_etf": False,
                    "row_count": len(cached),
                    "warnings": [],
                }
        except ValueError:
            pass

    warnings: list[str] = []
    finmind_token = os.getenv("FINMIND_TOKEN", "").strip()
    # Fetch years + 1 extra year so earliest returned months also have exact YoY
    start_year = today.year - (years + 1)
    start_date = f"{start_year:04d}-01-01"
    end_date = today.isoformat()

    try:
        session = _build_session()
        rows = _fetch_finmind_dataset(
            session,
            "TaiwanStockMonthRevenue",
            sid,
            start_date=start_date,
            end_date=end_date,
            token=finmind_token,
        )
        parsed = parse_finmind_monthly_revenue(sid, rows)
        if not parsed.empty:
            upsert_monthly_revenue(parsed, db_path=db_path)
    except Exception as exc:
        warnings.append(f"FinMind 歷史月營收補抓略過：{exc}")

    df = load_monthly_revenue(sid, limit_months=years * 12, db_path=db_path)
    return df, {
        "from_cache": False,
        "skipped_etf": False,
        "row_count": len(df),
        "warnings": warnings,
    }
