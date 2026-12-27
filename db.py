"""SQLite (WAL mode) persistence layer for Taiwan Stock Dual-Strategy Assistant."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

DEFAULT_DB_PATH = Path("data/tw_stocks.db")

SNAPSHOT_COLUMNS = [
    "trade_date",
    "stock_id",
    "stock_name",
    "market",
    "security_type",
    "open",
    "high",
    "low",
    "close",
    "change",
    "change_pct",
    "volume",
    "trade_value",
    "pe_ratio",
    "dividend_yield",
    "pb_ratio",
    "foreign_net",
    "trust_net",
    "dealer_net",
    "inst_total_net",
    "updated_at",
]

HISTORY_COLUMNS = [
    "stock_id",
    "trade_date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "dividends",
    "foreign_net",
    "trust_net",
    "dealer_net",
    "inst_total_net",
    "pe_ratio",
    "pb_ratio",
    "dividend_yield",
    "updated_at",
]


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _to_sql_value(val: Any) -> Any:
    if val is None or (isinstance(val, float) and pd.isna(val)) or pd.isna(val):
        return None
    if hasattr(val, "item"):
        return val.item()
    return val


@contextmanager
def get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection configured with WAL mode and safe pragmas."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """Initialize SQLite schema and indices."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS market_daily_snapshot (
                trade_date TEXT NOT NULL,
                stock_id TEXT NOT NULL,
                stock_name TEXT NOT NULL DEFAULT '',
                market TEXT NOT NULL,
                security_type TEXT NOT NULL DEFAULT 'stock',
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                change REAL,
                change_pct REAL,
                volume INTEGER,
                trade_value REAL,
                pe_ratio REAL,
                dividend_yield REAL,
                pb_ratio REAL,
                foreign_net INTEGER,
                trust_net INTEGER,
                dealer_net INTEGER,
                inst_total_net INTEGER,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (trade_date, stock_id)
            );

            CREATE INDEX IF NOT EXISTS idx_snapshot_stock_date
                ON market_daily_snapshot (stock_id, trade_date);
            CREATE INDEX IF NOT EXISTS idx_snapshot_date_market
                ON market_daily_snapshot (trade_date, market);

            CREATE TABLE IF NOT EXISTS stock_history (
                stock_id TEXT NOT NULL,
                trade_date TEXT NOT NULL,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                volume INTEGER,
                dividends REAL DEFAULT 0.0,
                foreign_net INTEGER,
                trust_net INTEGER,
                dealer_net INTEGER,
                inst_total_net INTEGER,
                pe_ratio REAL,
                pb_ratio REAL,
                dividend_yield REAL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (stock_id, trade_date)
            );

            CREATE INDEX IF NOT EXISTS idx_history_stock_date
                ON stock_history (stock_id, trade_date);

            CREATE TABLE IF NOT EXISTS watchlist (
                stock_id TEXT NOT NULL,
                stock_name TEXT NOT NULL DEFAULT '',
                market TEXT NOT NULL DEFAULT '',
                strategy_mode TEXT NOT NULL CHECK (strategy_mode IN ('short_term', 'long_term')),
                note TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                PRIMARY KEY (stock_id, strategy_mode)
            );

            CREATE TABLE IF NOT EXISTS monthly_revenue (
                stock_id TEXT NOT NULL,
                year_month TEXT NOT NULL,
                revenue REAL,
                mom_pct REAL,
                yoy_pct REAL,
                cum_yoy_pct REAL,
                source TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL,
                PRIMARY KEY (stock_id, year_month)
            );

            CREATE INDEX IF NOT EXISTS idx_monthly_rev_stock_ym
                ON monthly_revenue (stock_id, year_month);
            CREATE INDEX IF NOT EXISTS idx_monthly_rev_ym
                ON monthly_revenue (year_month);

            CREATE TABLE IF NOT EXISTS portfolio_transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tx_date TEXT NOT NULL,
                tx_type TEXT NOT NULL CHECK (tx_type IN ('BUY', 'SELL', 'DIVIDEND', 'DEPOSIT', 'WITHDRAW')),
                stock_id TEXT NOT NULL DEFAULT '',
                stock_name TEXT NOT NULL DEFAULT '',
                market TEXT NOT NULL DEFAULT '',
                security_type TEXT NOT NULL DEFAULT 'stock',
                strategy_mode TEXT NOT NULL DEFAULT 'short_term' CHECK (strategy_mode IN ('short_term', 'long_term', 'cash')),
                shares INTEGER NOT NULL DEFAULT 0,
                price REAL NOT NULL DEFAULT 0.0,
                fee INTEGER NOT NULL DEFAULT 0,
                tax INTEGER NOT NULL DEFAULT 0,
                amount REAL NOT NULL DEFAULT 0.0,
                odd_lot INTEGER NOT NULL DEFAULT 1,
                note TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_ptx_date
                ON portfolio_transactions (tx_date, id);
            CREATE INDEX IF NOT EXISTS idx_ptx_stock_mode
                ON portfolio_transactions (stock_id, strategy_mode);

            CREATE TABLE IF NOT EXISTS app_settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )


def upsert_market_snapshot(df: pd.DataFrame, db_path: str | Path = DEFAULT_DB_PATH) -> int:
    """Upsert full-market daily snapshot rows into SQLite.

    Preserves non-null institutional/valuation columns if a re-fetch returns NULLs.
    """
    if df.empty:
        return 0
    init_db(db_path)
    now = _now_iso()
    records = []
    for row in df.to_dict(orient="records"):
        records.append(
            (
                str(row["trade_date"]),
                str(row["stock_id"]).strip(),
                str(row.get("stock_name", "") or "").strip(),
                str(row["market"]),
                str(row.get("security_type", "stock")),
                _to_sql_value(row.get("open")),
                _to_sql_value(row.get("high")),
                _to_sql_value(row.get("low")),
                _to_sql_value(row.get("close")),
                _to_sql_value(row.get("change")),
                _to_sql_value(row.get("change_pct")),
                _to_sql_value(row.get("volume")),
                _to_sql_value(row.get("trade_value")),
                _to_sql_value(row.get("pe_ratio")),
                _to_sql_value(row.get("dividend_yield")),
                _to_sql_value(row.get("pb_ratio")),
                _to_sql_value(row.get("foreign_net")),
                _to_sql_value(row.get("trust_net")),
                _to_sql_value(row.get("dealer_net")),
                _to_sql_value(row.get("inst_total_net")),
                str(row.get("updated_at") or now),
            )
        )

    sql = """
        INSERT INTO market_daily_snapshot (
            trade_date, stock_id, stock_name, market, security_type,
            open, high, low, close, change, change_pct, volume, trade_value,
            pe_ratio, dividend_yield, pb_ratio,
            foreign_net, trust_net, dealer_net, inst_total_net, updated_at
        ) VALUES (
            ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?, ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?, ?, ?
        )
        ON CONFLICT(trade_date, stock_id) DO UPDATE SET
            stock_name = CASE WHEN excluded.stock_name != '' THEN excluded.stock_name ELSE market_daily_snapshot.stock_name END,
            market = excluded.market,
            security_type = excluded.security_type,
            open = COALESCE(excluded.open, market_daily_snapshot.open),
            high = COALESCE(excluded.high, market_daily_snapshot.high),
            low = COALESCE(excluded.low, market_daily_snapshot.low),
            close = COALESCE(excluded.close, market_daily_snapshot.close),
            change = COALESCE(excluded.change, market_daily_snapshot.change),
            change_pct = COALESCE(excluded.change_pct, market_daily_snapshot.change_pct),
            volume = COALESCE(excluded.volume, market_daily_snapshot.volume),
            trade_value = COALESCE(excluded.trade_value, market_daily_snapshot.trade_value),
            pe_ratio = COALESCE(excluded.pe_ratio, market_daily_snapshot.pe_ratio),
            dividend_yield = COALESCE(excluded.dividend_yield, market_daily_snapshot.dividend_yield),
            pb_ratio = COALESCE(excluded.pb_ratio, market_daily_snapshot.pb_ratio),
            foreign_net = COALESCE(excluded.foreign_net, market_daily_snapshot.foreign_net),
            trust_net = COALESCE(excluded.trust_net, market_daily_snapshot.trust_net),
            dealer_net = COALESCE(excluded.dealer_net, market_daily_snapshot.dealer_net),
            inst_total_net = COALESCE(excluded.inst_total_net, market_daily_snapshot.inst_total_net),
            updated_at = excluded.updated_at;
    """
    with get_connection(db_path) as conn:
        conn.executemany(sql, records)
    return len(records)


def get_latest_snapshot_info(db_path: str | Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Return metadata about the latest cached market_daily_snapshot."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT MAX(trade_date) AS latest_date FROM market_daily_snapshot"
        ).fetchone()
        latest_date = row["latest_date"] if row else None
        if not latest_date:
            return {
                "trade_date": None,
                "row_count": 0,
                "inst_non_null_count": 0,
                "inst_coverage_ratio": 0.0,
                "updated_at": None,
            }
        stats = conn.execute(
            """
            SELECT
                COUNT(*) AS row_count,
                SUM(CASE WHEN inst_total_net IS NOT NULL THEN 1 ELSE 0 END) AS inst_non_null_count,
                MAX(updated_at) AS updated_at
            FROM market_daily_snapshot
            WHERE trade_date = ?
            """,
            (latest_date,),
        ).fetchone()
        row_count = int(stats["row_count"] or 0)
        inst_non_null = int(stats["inst_non_null_count"] or 0)
        return {
            "trade_date": latest_date,
            "row_count": row_count,
            "inst_non_null_count": inst_non_null,
            "inst_coverage_ratio": (inst_non_null / row_count) if row_count > 0 else 0.0,
            "updated_at": stats["updated_at"],
        }


def load_market_snapshot(
    trade_date: str | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Load the latest (or specified) daily market snapshot from SQLite."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        if trade_date is None:
            row = conn.execute(
                "SELECT MAX(trade_date) AS latest_date FROM market_daily_snapshot"
            ).fetchone()
            trade_date = row["latest_date"] if row else None
        if not trade_date:
            return pd.DataFrame(columns=SNAPSHOT_COLUMNS)
        df = pd.read_sql_query(
            """
            SELECT * FROM market_daily_snapshot
            WHERE trade_date = ?
            ORDER BY stock_id ASC
            """,
            conn,
            params=(trade_date,),
        )
    return df


def get_stock_snapshot_row(
    stock_id: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Return the latest market_daily_snapshot row for a single stock_id."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT * FROM market_daily_snapshot
            WHERE stock_id = ?
            ORDER BY trade_date DESC
            LIMIT 1
            """,
            (stock_id.strip(),),
        ).fetchone()
    return dict(row) if row else None


def upsert_stock_ohlcv(
    stock_id: str,
    df: pd.DataFrame,
    db_path: str | Path = DEFAULT_DB_PATH,
    replace_older_than_window: bool = True,
) -> int:
    """Overwrite 3-year dividend-adjusted OHLCV & dividends while preserving FinMind enrichment."""
    if df.empty:
        return 0
    init_db(db_path)
    sid = stock_id.strip()
    now = _now_iso()
    records = []
    dates: list[str] = []
    for row in df.to_dict(orient="records"):
        td = str(row["trade_date"])
        dates.append(td)
        records.append(
            (
                sid,
                td,
                _to_sql_value(row.get("open")),
                _to_sql_value(row.get("high")),
                _to_sql_value(row.get("low")),
                _to_sql_value(row.get("close")),
                _to_sql_value(row.get("volume")),
                _to_sql_value(row.get("dividends", 0.0)),
                now,
            )
        )

    sql = """
        INSERT INTO stock_history (
            stock_id, trade_date, open, high, low, close, volume, dividends, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(stock_id, trade_date) DO UPDATE SET
            open = excluded.open,
            high = excluded.high,
            low = excluded.low,
            close = excluded.close,
            volume = excluded.volume,
            dividends = excluded.dividends,
            updated_at = excluded.updated_at;
    """
    with get_connection(db_path) as conn:
        if replace_older_than_window and dates:
            min_date = min(dates)
            conn.execute(
                "DELETE FROM stock_history WHERE stock_id = ? AND trade_date < ?",
                (sid, min_date),
            )
        conn.executemany(sql, records)
    return len(records)


def upsert_stock_enrichment(
    stock_id: str,
    df: pd.DataFrame,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Incrementally update institutional/valuation columns for existing stock_history dates."""
    if df.empty:
        return 0
    init_db(db_path)
    sid = stock_id.strip()
    now = _now_iso()
    records = []
    for row in df.to_dict(orient="records"):
        records.append(
            (
                _to_sql_value(row.get("foreign_net")),
                _to_sql_value(row.get("trust_net")),
                _to_sql_value(row.get("dealer_net")),
                _to_sql_value(row.get("inst_total_net")),
                _to_sql_value(row.get("pe_ratio")),
                _to_sql_value(row.get("pb_ratio")),
                _to_sql_value(row.get("dividend_yield")),
                now,
                sid,
                str(row["trade_date"]),
            )
        )

    sql = """
        UPDATE stock_history SET
            foreign_net = COALESCE(?, foreign_net),
            trust_net = COALESCE(?, trust_net),
            dealer_net = COALESCE(?, dealer_net),
            inst_total_net = COALESCE(?, inst_total_net),
            pe_ratio = COALESCE(?, pe_ratio),
            pb_ratio = COALESCE(?, pb_ratio),
            dividend_yield = COALESCE(?, dividend_yield),
            updated_at = ?
        WHERE stock_id = ? AND trade_date = ?;
    """
    with get_connection(db_path) as conn:
        cursor = conn.executemany(sql, records)
        return cursor.rowcount if cursor.rowcount is not None and cursor.rowcount >= 0 else len(records)


def get_stock_history_meta(
    stock_id: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Return cached date range and FinMind enrichment high-water marks for a stock."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS row_count,
                MIN(trade_date) AS min_date,
                MAX(trade_date) AS max_date,
                MAX(CASE WHEN inst_total_net IS NOT NULL THEN trade_date END) AS inst_max_date,
                MAX(CASE WHEN pe_ratio IS NOT NULL OR dividend_yield IS NOT NULL THEN trade_date END) AS val_max_date,
                MAX(updated_at) AS updated_at
            FROM stock_history
            WHERE stock_id = ?
            """,
            (stock_id.strip(),),
        ).fetchone()
    if not row or int(row["row_count"] or 0) == 0:
        return {
            "row_count": 0,
            "min_date": None,
            "max_date": None,
            "inst_max_date": None,
            "val_max_date": None,
            "updated_at": None,
        }
    return {
        "row_count": int(row["row_count"]),
        "min_date": row["min_date"],
        "max_date": row["max_date"],
        "inst_max_date": row["inst_max_date"],
        "val_max_date": row["val_max_date"],
        "updated_at": row["updated_at"],
    }


def load_stock_history(
    stock_id: str,
    start_date: str | None = None,
    end_date: str | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Load individual stock history ordered chronologically by trade_date."""
    init_db(db_path)
    clauses = ["stock_id = ?"]
    params: list[Any] = [stock_id.strip()]
    if start_date:
        clauses.append("trade_date >= ?")
        params.append(start_date)
    if end_date:
        clauses.append("trade_date <= ?")
        params.append(end_date)
    query = f"""
        SELECT * FROM stock_history
        WHERE {' AND '.join(clauses)}
        ORDER BY trade_date ASC
    """
    with get_connection(db_path) as conn:
        df = pd.read_sql_query(query, conn, params=params)
    return df


def sync_snapshot_to_history(
    stock_id: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Sync any cached market_daily_snapshot institutional/valuation records into stock_history."""
    init_db(db_path)
    sid = stock_id.strip()
    with get_connection(db_path) as conn:
        df = pd.read_sql_query(
            """
            SELECT trade_date, foreign_net, trust_net, dealer_net, inst_total_net,
                   pe_ratio, pb_ratio, dividend_yield
            FROM market_daily_snapshot
            WHERE stock_id = ?
            """,
            conn,
            params=(sid,),
        )
    if df.empty:
        return 0
    return upsert_stock_enrichment(sid, df, db_path=db_path)


def add_to_watchlist(
    stock_id: str,
    strategy_mode: str,
    stock_name: str = "",
    market: str = "",
    note: str = "",
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    """Add or update a stock in the watchlist under 'short_term' or 'long_term'."""
    if strategy_mode not in ("short_term", "long_term"):
        raise ValueError(f"Invalid strategy_mode: {strategy_mode}")
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO watchlist (stock_id, stock_name, market, strategy_mode, note, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(stock_id, strategy_mode) DO UPDATE SET
                stock_name = CASE WHEN excluded.stock_name != '' THEN excluded.stock_name ELSE watchlist.stock_name END,
                market = CASE WHEN excluded.market != '' THEN excluded.market ELSE watchlist.market END,
                note = excluded.note;
            """,
            (stock_id.strip(), stock_name.strip(), market.strip(), strategy_mode, note.strip(), _now_iso()),
        )


def remove_from_watchlist(
    stock_id: str,
    strategy_mode: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Remove a stock from the specified watchlist mode."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "DELETE FROM watchlist WHERE stock_id = ? AND strategy_mode = ?",
            (stock_id.strip(), strategy_mode),
        )
        return cur.rowcount


def list_watchlist(
    strategy_mode: str | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """List watchlist items, optionally filtered by strategy_mode."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        if strategy_mode:
            df = pd.read_sql_query(
                """
                SELECT * FROM watchlist
                WHERE strategy_mode = ?
                ORDER BY created_at DESC
                """,
                conn,
                params=(strategy_mode,),
            )
        else:
            df = pd.read_sql_query(
                "SELECT * FROM watchlist ORDER BY strategy_mode ASC, created_at DESC",
                conn,
            )
    return df


# =============================================================================
# Monthly Revenue Persistence
# =============================================================================


def upsert_monthly_revenue(
    df: pd.DataFrame,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Upsert monthly revenue rows (revenue unified in TWD 元)."""
    if df.empty:
        return 0
    init_db(db_path)
    now = _now_iso()
    records = []
    for row in df.to_dict(orient="records"):
        records.append(
            (
                str(row["stock_id"]).strip(),
                str(row["year_month"]).strip(),
                _to_sql_value(row.get("revenue")),
                _to_sql_value(row.get("mom_pct")),
                _to_sql_value(row.get("yoy_pct")),
                _to_sql_value(row.get("cum_yoy_pct")),
                str(row.get("source") or ""),
                str(row.get("updated_at") or now),
            )
        )

    sql = """
        INSERT INTO monthly_revenue (
            stock_id, year_month, revenue, mom_pct, yoy_pct, cum_yoy_pct, source, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(stock_id, year_month) DO UPDATE SET
            revenue = COALESCE(excluded.revenue, monthly_revenue.revenue),
            mom_pct = COALESCE(excluded.mom_pct, monthly_revenue.mom_pct),
            yoy_pct = COALESCE(excluded.yoy_pct, monthly_revenue.yoy_pct),
            cum_yoy_pct = COALESCE(excluded.cum_yoy_pct, monthly_revenue.cum_yoy_pct),
            source = CASE WHEN excluded.source != '' THEN excluded.source ELSE monthly_revenue.source END,
            updated_at = excluded.updated_at;
    """
    with get_connection(db_path) as conn:
        conn.executemany(sql, records)
    return len(records)


def load_monthly_revenue(
    stock_id: str,
    limit_months: int = 36,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Load chronological monthly revenue records for a single stock."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        df = pd.read_sql_query(
            """
            SELECT * FROM (
                SELECT * FROM monthly_revenue
                WHERE stock_id = ?
                ORDER BY year_month DESC
                LIMIT ?
            ) sub
            ORDER BY year_month ASC
            """,
            conn,
            params=(stock_id.strip(), int(limit_months)),
        )
    return df


def get_latest_market_revenue_map(
    db_path: str | Path = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Return latest available monthly revenue row per stock_id across the market."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        df = pd.read_sql_query(
            """
            SELECT m.stock_id, m.year_month, m.revenue, m.mom_pct, m.yoy_pct, m.cum_yoy_pct
            FROM monthly_revenue m
            INNER JOIN (
                SELECT stock_id, MAX(year_month) AS max_ym
                FROM monthly_revenue
                GROUP BY stock_id
            ) latest
            ON m.stock_id = latest.stock_id AND m.year_month = latest.max_ym
            """,
            conn,
        )
    return df


def get_monthly_revenue_snapshot_info(db_path: str | Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Return metadata about the latest market-wide monthly revenue cache."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT MAX(year_month) AS latest_ym, MAX(updated_at) AS updated_at
            FROM monthly_revenue
            WHERE source IN ('twse_openapi', 'tpex_openapi')
            """
        ).fetchone()
        latest_ym = row["latest_ym"] if row else None
        if not latest_ym:
            return {"latest_ym": None, "row_count": 0, "updated_at": None}
        cnt = conn.execute(
            "SELECT COUNT(*) AS c FROM monthly_revenue WHERE year_month = ?",
            (latest_ym,),
        ).fetchone()["c"]
    return {
        "latest_ym": latest_ym,
        "row_count": int(cnt or 0),
        "updated_at": row["updated_at"],
    }


# =============================================================================
# Portfolio Transactions & App Settings
# =============================================================================


def add_portfolio_transaction(
    tx_date: str,
    tx_type: str,
    stock_id: str = "",
    stock_name: str = "",
    market: str = "",
    security_type: str = "stock",
    strategy_mode: str = "short_term",
    shares: int = 0,
    price: float = 0.0,
    fee: int = 0,
    tax: int = 0,
    amount: float = 0.0,
    odd_lot: bool = True,
    note: str = "",
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Insert a BUY, SELL, DIVIDEND, DEPOSIT, or WITHDRAW ledger record and return row id."""
    if tx_type not in ("BUY", "SELL", "DIVIDEND", "DEPOSIT", "WITHDRAW"):
        raise ValueError(f"Invalid tx_type: {tx_type}")
    if strategy_mode not in ("short_term", "long_term", "cash"):
        raise ValueError(f"Invalid strategy_mode: {strategy_mode}")
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO portfolio_transactions (
                tx_date, tx_type, stock_id, stock_name, market, security_type,
                strategy_mode, shares, price, fee, tax, amount, odd_lot, note, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(tx_date).strip(),
                tx_type,
                str(stock_id).strip(),
                str(stock_name).strip(),
                str(market).strip(),
                str(security_type).strip() or "stock",
                strategy_mode,
                int(shares),
                float(price),
                int(fee),
                int(tax),
                float(amount),
                1 if odd_lot else 0,
                str(note).strip(),
                _now_iso(),
            ),
        )
        return int(cur.lastrowid)


def list_portfolio_transactions(
    db_path: str | Path = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Return all portfolio transactions ordered chronologically (tx_date ASC, id ASC)."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        df = pd.read_sql_query(
            "SELECT * FROM portfolio_transactions ORDER BY tx_date ASC, id ASC",
            conn,
        )
    return df


def delete_portfolio_transaction(
    tx_id: int,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Delete a portfolio transaction by its ID."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM portfolio_transactions WHERE id = ?", (int(tx_id),))
        return cur.rowcount


def get_app_setting(
    key: str,
    default: str | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> str | None:
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT value FROM app_settings WHERE key = ?", (key,)).fetchone()
    return str(row["value"]) if row else default


def set_app_setting(
    key: str,
    value: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO app_settings (key, value, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                updated_at = excluded.updated_at;
            """,
            (key, str(value), _now_iso()),
        )
