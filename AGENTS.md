# Project Rules: Taiwan Stock Dual-Strategy Assistant

## 1. Environment & Resource Constraints (STRICT)

- **OS & Hardware**: Fedora Linux 45 (x86_64, KDE Plasma Wayland), Intel Core Ultra 5 125H, 16 GB RAM, integrated Intel Arc GPU.
- **Language & Env**: Python 3.12+ inside an isolated virtual environment (`uv` preferred, fallback `python3 -m venv`).
- **Lightweight Stack Only**:
  - UI: `streamlit` + `plotly` (local browser dashboard at `127.0.0.1`).
  - Data & Indicators: `pandas`, `numpy`, `requests`, stdlib `sqlite3` (WAL mode). Write technical indicators (MA, EMA, RSI, KD, MACD, ATR, Bollinger) in pure vectorized `pandas`/`numpy` instead of heavy or fragile indicator wrappers (avoid Python 3.13/3.14 & NumPy 2.x build issues).
  - ML (Phase 3 only): CPU-based `lightgbm` + `scikit-learn` ONLY.
  - LLM (Phase 4 only): `google-genai` SDK using lightweight Flash models.
- **Forbidden Heavy Dependencies**: NEVER install `torch`, `tensorflow`, `keras`, `transformers`, `jax`, `selenium`, or browser automation frameworks.
- **Dependency Approval**: Do NOT add new Python packages without explaining why and getting user confirmation first.
- **Memory & CPU Discipline**: Avoid loading full multi-year multi-stock DataFrames into RAM at once; query SQLite by date/symbol range and use vectorized operations.

## 2. Two-Stage Free Data Architecture (Rate-Limit Safe)

- **Local Cache First (`data/tw_stocks.db`)**: Always query SQLite first; only fetch missing trading dates incrementally.
- **Stage 1 — Full-Market Daily Snapshot (1,800+ TWSE & TPEx stocks)**:
  - Use official TWSE & TPEx OpenAPI / bulk daily endpoints (e.g., daily closing quotes, P/E, dividend yield, institutional buy/sell summary) so an entire market scan completes in < 10 requests.
  - NEVER loop 1,800 individual HTTP requests to `yfinance` or `FinMind` for market screening.
- **Stage 2 — Deep History (Watchlist & Screened Top Candidates)**:
  - Use `FinMind` (free tier) or `yfinance` (`.TW` / `.TWO`) strictly on-demand for selected/shortlisted stocks to fetch dividend-adjusted historical OHLCV, institutional chips, and monthly revenue.
  - Include polite request throttling and retry backoff.

## 3. Dual Strategy Architecture (MUST STAY SEPARATE)

Never blend short-term and long-term signals into one ambiguous score. Maintain two isolated strategy modules and UI tabs:

- **Mode A: Short-Term / Overnight Momentum (`short_term`)**
  - Holding horizon: 1–5 trading days.
  - Focus: Price-volume breakout, short MAs (5/10/20), KD/RSI momentum, consecutive foreign/investment trust (外資/投信) net buying, tight stop-loss (default -5%) & take-profit / next-day exit logic.
- **Mode B: Mid/Long-Term Dividend & Value Investing (`long_term`)**
  - Holding horizon: Months to years (存股 / ETF 配置).
  - Focus: Dividend yield, historical P/E & P/B percentile, monthly revenue YoY growth, 60/120/240-day MA pullback zones (加碼區 / 過熱警戒區). Do NOT apply tight short-term stop-losses here; trigger alerts on fundamental deterioration instead.

## 4. Taiwan Market Reality & Risk Rules (CRITICAL)

- **Capital & Odd-Lot (零股) Cost Model**:
  - Default total capital: **200,000 TWD**, odd-lot trading (`零股為主`), max single short-term position configurable (default 20% = 40,000 TWD).
  - Commission: `max(1, floor(trade_value * 0.001425 * 0.28))` (2.8折, 零股低消 1 元; whole-lot option = 20 元).
  - Securities Transaction Tax (sell only): `0.3%` for common stocks, `0.1%` for ETFs.
  - Odd-lot Slippage: Include configurable slippage (default `0.15%` per side in backtests) to reflect odd-lot bid-ask spreads.
- **Default Market Safety Filters (Applied to Screener & Backtest)**:
  - Liquidity: 20-day average daily volume >= 500,000 shares (500 張) so odd-lot fills remain realistic.
  - Price floor: Close >= 10 TWD (filter out distressed penny stocks).
  - Limit-Up / Limit-Down Execution Guard: In backtests, skip buy fills if next trading day opens locked at limit-up (`open == high` and change >= +9.5%); skip sell fills if locked at limit-down (`open == low` and change <= -9.5%).
- **Strict Anti-Look-Ahead Policy (嚴禁未來函數)**:
  - Signals calculated from day `T` end-of-day data can ONLY execute at day `T+1` open price (or clearly labeled `T+1` close).
  - All ML models (Phase 3) must use chronological walk-forward validation; never fit scalers or train/test splits randomly across time.
  - Always use **dividend/split-adjusted prices (還原權息股價)** for indicators, ML features, and return calculations.

## 5. LLM News Summary Guardrails (Phase 4 Only)

- Strictly respect Google AI Studio free-tier quotas: NEVER run LLM across the whole market.
- Only trigger LLM summaries manually via button click (or for <= 10 shortlisted stocks/day).
- Cache every summary in SQLite keyed by `(stock_id, date)` so UI reloads make 0 API calls.

## 6. UI, Output & Verification Conventions

- **UI Language**: Traditional Chinese (繁體中文).
- **Explainable Recommendations**: Every buy/hold/sell suggestion MUST display:
  1. Strategy Mode (短線動能 vs. 長線存股) & Signal Score
  2. Specific Triggered Reasons (e.g., 站上 5 日線、投信連買 3 日、殖利率 > 5%)
  3. Backtest metrics (Net Return after tax/fee/slippage, Win Rate, Max Drawdown, comparison vs. Buy & Hold) and a concise risk reminder.
- **Testing**: Keep signal generation and backtesting as pure, unit-testable Python modules decoupled from Streamlit UI. Always write/run `pytest` checks for transaction cost accuracy and zero look-ahead bias before finishing a phase.
