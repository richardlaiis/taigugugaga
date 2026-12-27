"""Taiwan Stock Dual-Strategy Decision Assistant — Streamlit Interactive Dashboard."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from backtest import (
    BacktestResult,
    default_long_term_config,
    default_short_term_config,
    run_backtest,
)
from data_fetcher import (
    classify_security,
    fetch_market_daily_snapshot,
    fetch_stock_history,
)
from db import (
    DEFAULT_DB_PATH,
    add_to_watchlist,
    get_latest_snapshot_info,
    get_stock_snapshot_row,
    init_db,
    list_watchlist,
    remove_from_watchlist,
)
from strategies import (
    DiagnosisResult,
    diagnose_long_term,
    diagnose_short_term,
    generate_long_term_signals,
    generate_short_term_signals,
    screen_long_term,
    screen_short_term,
)

PAGE_SCREENER = "🔍 全市場每日初篩"
PAGE_DIAGNOSIS = "📈 個股深度診斷與回測"

MODE_SHORT_LABEL = "⚡ 短線／隔日沖動能"
MODE_LONG_LABEL = "🏦 中長線存股／價值配置"

STARTER_STOCKS = [
    ("2330", "台積電", "TWSE", "short_term"),
    ("0050", "元大台灣50", "TWSE", "long_term"),
    ("00878", "國泰永續高股息", "TWSE", "long_term"),
]


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "active_page": PAGE_SCREENER,
        "top_nav_segmented": PAGE_SCREENER,
        "selected_stock_id": "2330",
        "diagnosis_stock_input": "2330",
        "selected_strategy_mode": "short_term",
        "diagnosis_mode_radio": "short_term",
        "screener_mode": "short_term",
        "snapshot_df": None,
        "snapshot_meta": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # Apply any pending programmatic navigation BEFORE widgets are instantiated
    if st.session_state.get("_pending_nav"):
        nav = st.session_state.pop("_pending_nav")
        st.session_state["selected_stock_id"] = nav["stock_id"]
        st.session_state["diagnosis_stock_input"] = nav["stock_id"]
        st.session_state["selected_strategy_mode"] = nav["strategy_mode"]
        st.session_state["diagnosis_mode_radio"] = nav["strategy_mode"]
        st.session_state["active_page"] = nav["page"]
        st.session_state["top_nav_segmented"] = nav["page"]


def _navigate_to_diagnosis(stock_id: str, strategy_mode: str) -> None:
    st.session_state["_pending_nav"] = {
        "page": PAGE_DIAGNOSIS,
        "stock_id": str(stock_id).strip(),
        "strategy_mode": strategy_mode,
    }


def _load_snapshot(force_refresh: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not force_refresh and st.session_state["snapshot_df"] is not None:
        return st.session_state["snapshot_df"], st.session_state["snapshot_meta"]
    with st.spinner("正在讀取全市場每日快照（本機快取優先）..."):
        df, meta = fetch_market_daily_snapshot(db_path=DEFAULT_DB_PATH, force_refresh=force_refresh)
    st.session_state["snapshot_df"] = df
    st.session_state["snapshot_meta"] = meta
    return df, meta


def _render_sidebar() -> None:
    with st.sidebar:
        st.title("🇹🇼 台股雙策略助手")
        st.caption("輕量本機量化決策與零股回測（Phase 1 + 2 MVP）")

        snap_info = get_latest_snapshot_info(DEFAULT_DB_PATH)
        has_token = bool(os.getenv("FINMIND_TOKEN", "").strip())

        with st.container(border=True):
            st.markdown("**資料庫快取狀態**")
            if snap_info["trade_date"]:
                st.write(f"最新交易日：`{snap_info['trade_date']}`")
                st.write(f"全市場快取：`{snap_info['row_count']:,}` 檔")
                st.write(f"法人覆蓋率：`{snap_info['inst_coverage_ratio'] * 100:.1f}%`")
            else:
                st.write("尚無全市場快照（進入初篩頁自動抓取）")
            st.write(
                f"FinMind Token：`{'已設定' if has_token else '未設定（使用免費額度）'}`"
            )

        st.divider()
        st.markdown("**🚀 熱門範例一鍵診斷**")
        for sid, sname, _mkt, smode in STARTER_STOCKS:
            badge = "短線" if smode == "short_term" else "存股"
            if st.button(f"{sid} {sname}（{badge}）", key=f"starter_{sid}", width="stretch"):
                _navigate_to_diagnosis(sid, smode)
                st.rerun()

        st.divider()
        st.markdown("**⭐ 自選股清單（短線／存股分流）**")
        wl_tab_short, wl_tab_long = st.tabs(["⚡ 短線觀察", "🏦 長線存股"])

        for tab, mode in ((wl_tab_short, "short_term"), (wl_tab_long, "long_term")):
            with tab:
                wl_df = list_watchlist(strategy_mode=mode, db_path=DEFAULT_DB_PATH)
                if wl_df.empty:
                    st.caption("尚無標的，可於個股診斷頁點擊加入。")
                else:
                    for row in wl_df.to_dict(orient="records"):
                        sid = row["stock_id"]
                        sname = row["stock_name"] or ""
                        col_go, col_del = st.columns([4, 1])
                        with col_go:
                            if st.button(
                                f"{sid} {sname}".strip(),
                                key=f"wl_go_{mode}_{sid}",
                                width="stretch",
                            ):
                                _navigate_to_diagnosis(sid, mode)
                                st.rerun()
                        with col_del:
                            if st.button("✕", key=f"wl_del_{mode}_{sid}", help="移除自選"):
                                remove_from_watchlist(sid, mode, db_path=DEFAULT_DB_PATH)
                                st.rerun()


def _format_screener_display(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    disp = pd.DataFrame(
        {
            "代號": df["stock_id"],
            "名稱": df["stock_name"],
            "市場": df["market"],
            "類型": df["security_type"].map({"stock": "個股", "etf": "ETF"}).fillna("個股"),
            "收盤價": pd.to_numeric(df["close"], errors="coerce").round(2),
            "漲跌幅(%)": pd.to_numeric(df["change_pct"], errors="coerce").round(2),
            "成交量(張)": (pd.to_numeric(df["volume"], errors="coerce") / 1000.0).round(0).astype("Int64"),
            "殖利率(%)": pd.to_numeric(df["dividend_yield"], errors="coerce").round(2),
            "本益比": pd.to_numeric(df["pe_ratio"], errors="coerce").round(2),
            "外資買賣超(張)": (pd.to_numeric(df["foreign_net"], errors="coerce") / 1000.0).round(0).astype("Int64"),
            "投信買賣超(張)": (pd.to_numeric(df["trust_net"], errors="coerce") / 1000.0).round(0).astype("Int64"),
            "評分": pd.to_numeric(df["score"], errors="coerce").round(1),
            "訊號": df["signal_label"],
            "觸發理由": df["reasons"],
        }
    )
    return disp


def _render_screener_page() -> None:
    st.subheader("🔍 全市場每日初篩（TWSE + TPEx 批次快照）")

    col_mode, col_type, col_refresh = st.columns([2.2, 1.5, 1.3])
    with col_mode:
        mode_choice = st.radio(
            "初篩策略模式（嚴格分離）",
            options=["short_term", "long_term"],
            format_func=lambda m: "⚡ 短線動能 Top 20" if m == "short_term" else "🏦 中長線存股 Top 20",
            horizontal=True,
            key="screener_mode_radio",
            index=0 if st.session_state["screener_mode"] == "short_term" else 1,
        )
        st.session_state["screener_mode"] = mode_choice

    with col_type:
        sec_filter = st.selectbox(
            "標的類型",
            options=["all", "stock", "etf"],
            format_func=lambda x: {"all": "全部（個股 + ETF）", "stock": "僅一般個股", "etf": "僅 ETF"}[x],
        )

    with col_refresh:
        st.write("")
        force_btn = st.button("🔄 重新抓取最新快照", width="stretch")

    with st.expander("🛡️ 預設市場安全過濾條件（依據 AGENTS.md）", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            min_lots = st.number_input("最低成交量（張）", min_value=0, max_value=50000, value=500, step=100)
        with c2:
            min_price = st.number_input("最低股價（元）", min_value=0.0, max_value=500.0, value=10.0, step=1.0)

    try:
        snapshot_df, meta = _load_snapshot(force_refresh=force_btn)
    except Exception as exc:
        st.error(f"無法載入全市場快照：{exc}")
        return

    cache_badge = "💾 快取命中" if meta.get("from_cache") else "🌐 最新抓取"
    st.info(f"{cache_badge} ｜ {meta.get('message', '')}")
    for w in meta.get("warnings", []):
        st.warning(w)

    if mode_choice == "short_term":
        screened = screen_short_term(
            snapshot_df,
            top_n=20,
            min_volume_shares=int(min_lots) * 1000,
            min_price=float(min_price),
            security_filter=sec_filter,
        )
        st.caption("⚡ 短線初篩聚焦：價量強勢（避開已鎖死漲停）、收盤位階與外資／投信買超動能。")
    else:
        screened = screen_long_term(
            snapshot_df,
            top_n=20,
            min_volume_shares=int(min_lots) * 1000,
            min_price=float(min_price),
            security_filter=sec_filter,
        )
        st.caption("🏦 存股初篩聚焦：殖利率、本益比與股價淨值比合理性（今日估值僅用於初篩與診斷卡，不回填歷史回測）。")

    if screened.empty:
        st.warning("目前篩選條件下無符合標的，請放寬成交量或類型過濾條件。")
        return

    display_df = _format_screener_display(screened)
    st.caption("💡 點擊表格左側核取方塊選取任一列，將立即跳轉至「個股深度診斷與回測」。")

    event = st.dataframe(
        display_df,
        width="stretch",
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key=f"screener_table_{mode_choice}_{sec_filter}",
    )

    selected_rows = event.selection.rows if event and hasattr(event, "selection") else []
    if selected_rows:
        chosen_idx = selected_rows[0]
        chosen_stock_id = str(screened.iloc[chosen_idx]["stock_id"])
        _navigate_to_diagnosis(chosen_stock_id, mode_choice)
        st.rerun()


def _build_kline_figure(
    df: pd.DataFrame,
    executions: pd.DataFrame,
    strategy_mode: str,
    title: str,
) -> go.Figure:
    has_inst = "inst_total_net" in df.columns and df["inst_total_net"].notna().any()
    rows = 3 if has_inst else 2
    row_heights = [0.58, 0.21, 0.21] if has_inst else [0.72, 0.28]
    subplot_titles = (
        [f"{title}（還原權息日 K 線與買賣點）", "成交量（張）", "三大法人買賣超（張）"]
        if has_inst
        else [f"{title}（還原權息日 K 線與買賣點）", "成交量（張）"]
    )

    fig = make_subplots(
        rows=rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=row_heights,
        subplot_titles=subplot_titles,
    )

    x_dates = df["trade_date"].astype(str)

    # Taiwan stock color convention: Red = Up, Green = Down
    fig.add_trace(
        go.Candlestick(
            x=x_dates,
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name="日K",
            increasing_line_color="#ef5350",
            increasing_fillcolor="#ef5350",
            decreasing_line_color="#26a69a",
            decreasing_fillcolor="#26a69a",
        ),
        row=1,
        col=1,
    )

    # Moving averages per strategy mode
    ma_specs = (
        [("ma5", "MA5", "#f59e0b"), ("ma10", "MA10", "#3b82f6"), ("ma20", "MA20", "#a855f7")]
        if strategy_mode == "short_term"
        else [("ma60", "季線 MA60", "#3b82f6"), ("ma120", "半年線 MA120", "#f59e0b"), ("ma240", "年線 MA240", "#ec4899")]
    )
    for col_name, label, color in ma_specs:
        if col_name in df.columns and df[col_name].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=x_dates,
                    y=df[col_name],
                    mode="lines",
                    name=label,
                    line=dict(width=1.4, color=color),
                ),
                row=1,
                col=1,
            )

    # Execution markers (Buy ▲ / Sell ▼)
    if not executions.empty:
        buys = executions[executions["action"] == "BUY"]
        sells = executions[executions["action"] == "SELL"]
        if not buys.empty:
            fig.add_trace(
                go.Scatter(
                    x=buys["trade_date"].astype(str),
                    y=buys["price"],
                    mode="markers",
                    name="買進成交 (T+1開盤)",
                    marker=dict(symbol="triangle-up", size=12, color="#facc15", line=dict(color="#111827", width=1)),
                    text=[f"買進 {s} 股 @ {p:.2f} ({r})" for s, p, r in zip(buys["shares"], buys["price"], buys["reason"])],
                    hoverinfo="x+text",
                ),
                row=1,
                col=1,
            )
        if not sells.empty:
            fig.add_trace(
                go.Scatter(
                    x=sells["trade_date"].astype(str),
                    y=sells["price"],
                    mode="markers",
                    name="賣出成交 (T+1開盤)",
                    marker=dict(symbol="triangle-down", size=12, color="#38bdf8", line=dict(color="#111827", width=1)),
                    text=[f"賣出 {s} 股 @ {p:.2f} ({r})" for s, p, r in zip(sells["shares"], sells["price"], sells["reason"])],
                    hoverinfo="x+text",
                ),
                row=1,
                col=1,
            )

    # Volume (lots)
    vol_colors = np.where(df["close"] >= df["open"], "#ef5350", "#26a69a")
    fig.add_trace(
        go.Bar(
            x=x_dates,
            y=df["volume"] / 1000.0,
            name="成交量(張)",
            marker_color=vol_colors,
            opacity=0.7,
        ),
        row=2,
        col=1,
    )

    if has_inst:
        if "foreign_net" in df.columns and df["foreign_net"].notna().any():
            fig.add_trace(
                go.Bar(
                    x=x_dates,
                    y=pd.to_numeric(df["foreign_net"], errors="coerce") / 1000.0,
                    name="外資(張)",
                    marker_color="#60a5fa",
                ),
                row=3,
                col=1,
            )
        if "trust_net" in df.columns and df["trust_net"].notna().any():
            fig.add_trace(
                go.Bar(
                    x=x_dates,
                    y=pd.to_numeric(df["trust_net"], errors="coerce") / 1000.0,
                    name="投信(張)",
                    marker_color="#f472b6",
                ),
                row=3,
                col=1,
            )

    fig.update_layout(
        height=720 if has_inst else 580,
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=10, r=10, t=50, b=10),
    )
    fig.update_xaxes(type="category", nticks=10)
    return fig


def _build_equity_figure(bt_result: BacktestResult) -> go.Figure:
    eq = bt_result.equity_curve
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=eq["trade_date"].astype(str),
            y=eq["equity"],
            mode="lines",
            name="策略淨值（扣稅費滑價）",
            line=dict(color="#f59e0b", width=2.4),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=eq["trade_date"].astype(str),
            y=eq["buy_hold_equity"],
            mode="lines",
            name="買進持有 Buy & Hold",
            line=dict(color="#64748b", width=1.8, dash="dash"),
        )
    )
    fig.update_layout(
        title="資金曲線對比（策略 vs. 買進持有）",
        height=360,
        hovermode="x unified",
        yaxis_title="總資產（TWD）",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=10, r=10, t=50, b=10),
    )
    fig.update_xaxes(type="category", nticks=8)
    return fig


def _render_diagnosis_card(
    stock_id: str,
    stock_name: str,
    market: str,
    sec_type: str,
    diag: DiagnosisResult,
) -> None:
    color_map = {"bullish": "🟢", "neutral": "🟡", "bearish": "🔴"}
    icon = color_map.get(diag.signal_level, "⚪")
    tax_txt = "0.1%（ETF）" if sec_type == "etf" else "0.3%（個股）"

    with st.container(border=True):
        h1, h2 = st.columns([3, 1.2])
        with h1:
            st.markdown(f"### {stock_id} {stock_name}　`{market}` · `證交稅 {tax_txt}`")
            st.markdown(f"**策略模式**：{diag.strategy_label}　｜　**綜合建議**：{icon} **{diag.signal_label}**")
        with h2:
            st.metric("策略評分", f"{diag.score:.1f} / 100")

        if diag.key_metrics:
            m_cols = st.columns(len(diag.key_metrics))
            for col, (k, v) in zip(m_cols, diag.key_metrics.items()):
                col.metric(k, str(v))

        st.markdown("**📌 具體觸發理由**")
        for r in diag.reasons:
            st.markdown(f"- {r}")

        st.warning(f"⚠️ 風險提醒：{diag.risk_reminder}")


def _render_diagnosis_page() -> None:
    st.subheader("📈 個股深度診斷與零股回測")

    c_in, c_mode, c_btn1, c_btn2 = st.columns([1.3, 2.0, 1.2, 1.1])
    with c_in:
        stock_id_input = st.text_input(
            "股票／ETF 代號",
            placeholder="例如 2330、0050、00878",
            key="diagnosis_stock_input",
        ).strip()
        if stock_id_input:
            st.session_state["selected_stock_id"] = stock_id_input

    with c_mode:
        mode = st.radio(
            "診斷與回測策略模式",
            options=["short_term", "long_term"],
            format_func=lambda m: MODE_SHORT_LABEL if m == "short_term" else MODE_LONG_LABEL,
            horizontal=True,
            key="diagnosis_mode_radio",
        )
        st.session_state["selected_strategy_mode"] = mode

    with c_btn1:
        st.write("")
        force_hist = st.button("🔄 更新 3 年歷史", width="stretch")

    with c_btn2:
        st.write("")
        add_wl_btn = st.button("⭐ 加入自選股", width="stretch")

    stock_id = st.session_state["selected_stock_id"].strip()
    if not stock_id:
        st.info("請輸入台股代號（例如 `2330`、`0050`、`00878`）。")
        return

    snap_row = get_stock_snapshot_row(stock_id, db_path=DEFAULT_DB_PATH)
    stock_name = (snap_row["stock_name"] if snap_row else "") or ""
    market_hint = snap_row["market"] if snap_row else None

    if add_wl_btn:
        add_to_watchlist(
            stock_id=stock_id,
            strategy_mode=mode,
            stock_name=stock_name,
            market=market_hint or "",
            db_path=DEFAULT_DB_PATH,
        )
        st.toast(f"已將 {stock_id} {stock_name} 加入「{'短線觀察' if mode == 'short_term' else '長線存股'}」清單！")

    with st.expander("⚙️ 回測與台股零股成本參數設定", expanded=False):
        p1, p2, p3 = st.columns(3)
        with p1:
            initial_capital = st.number_input("初始本金（TWD）", min_value=10_000, max_value=10_000_000, value=200_000, step=10_000)
            odd_lot = st.selectbox(
                "交易單位與手續費（2.8 折）",
                options=[True, False],
                format_func=lambda v: "零股為主（低消 1 元）" if v else "整張交易（低消 20 元）",
            )
        with p2:
            slippage_pct = st.number_input("單邊滑價（%）", min_value=0.0, max_value=1.0, value=0.15, step=0.05)
            if mode == "short_term":
                max_pos_pct = st.slider("單筆最高部位比例（%）", 5, 100, 20, 5)
            else:
                tranche_pct = st.slider("單次分批加碼比例（%）", 10, 50, 25, 5)
        with p3:
            if mode == "short_term":
                trailing_stop_pct = st.slider("移動停損（%）", 2, 15, 5, 1)
                max_hold_days = st.slider("最長持有交易日", 1, 15, 5, 1)
            else:
                max_pos_pct = st.slider("最高累計部位比例（%）", 25, 100, 100, 25)
                min_buy_interval = st.slider("分批加碼最小間隔（交易日）", 1, 20, 5, 1)
                st.caption("中長線模式不套用短線緊密停損，且因採還原股價不重複計入配息現金。")

    # Fetch 3y dividend-adjusted history
    try:
        with st.spinner(f"正在載入 {stock_id} 近 3 年還原股價與籌碼資料..."):
            hist_df, hist_meta = fetch_stock_history(
                stock_id,
                db_path=DEFAULT_DB_PATH,
                years=3,
                market=market_hint,
                force_refresh=force_hist,
            )
    except Exception as exc:
        st.error(f"抓取 {stock_id} 歷史資料失敗：{exc}")
        return

    if hist_df.empty:
        st.warning(f"查無 {stock_id} 的歷史交易資料。")
        return

    sec_type = hist_meta["security_type"]
    resolved_market = hist_meta["market"]

    st.caption(
        f"{'💾 歷史快取' if hist_meta['from_cache'] else '🌐 完整覆寫近 3 年還原價'} ｜ "
        f"期間：`{hist_meta['min_date']}` ~ `{hist_meta['max_date']}`（共 `{hist_meta['row_count']}` 個交易日）"
    )
    for w in hist_meta.get("warnings", []):
        st.caption(f"ℹ️ {w}")

    # Run selected isolated strategy & backtest
    if mode == "short_term":
        sig_df = generate_short_term_signals(hist_df)
        diag = diagnose_short_term(sig_df, snapshot_row=snap_row)
        bt_cfg = default_short_term_config(
            security_type=sec_type,
            initial_capital=float(initial_capital),
            max_position_pct=max_pos_pct / 100.0,
            tranche_pct=max_pos_pct / 100.0,
            odd_lot=odd_lot,
            slippage=slippage_pct / 100.0,
            trailing_stop_pct=trailing_stop_pct / 100.0,
            max_hold_days=int(max_hold_days),
        )
    else:
        sig_df = generate_long_term_signals(hist_df)
        diag = diagnose_long_term(sig_df, snapshot_row=snap_row)
        bt_cfg = default_long_term_config(
            security_type=sec_type,
            initial_capital=float(initial_capital),
            max_position_pct=max_pos_pct / 100.0,
            tranche_pct=tranche_pct / 100.0,
            min_buy_interval_days=int(min_buy_interval),
            odd_lot=odd_lot,
            slippage=slippage_pct / 100.0,
        )

    bt_result = run_backtest(sig_df, config=bt_cfg)

    # 1. Decision Card
    _render_diagnosis_card(stock_id, stock_name, resolved_market, sec_type, diag)

    # 2. Interactive K-line Chart (show recent 180 or full 3y toggle)
    chart_range = st.radio(
        "K 線圖顯示區間",
        options=["近半年 (120 日)", "近一年 (250 日)", "完整 3 年"],
        horizontal=True,
        index=1,
    )
    if chart_range.startswith("近半年"):
        plot_df = sig_df.tail(120)
    elif chart_range.startswith("近一年"):
        plot_df = sig_df.tail(250)
    else:
        plot_df = sig_df

    min_plot_date = str(plot_df["trade_date"].iloc[0])
    plot_execs = (
        bt_result.executions[bt_result.executions["trade_date"].astype(str) >= min_plot_date]
        if not bt_result.executions.empty
        else bt_result.executions
    )
    kline_fig = _build_kline_figure(
        plot_df,
        plot_execs,
        strategy_mode=mode,
        title=f"{stock_id} {stock_name}".strip(),
    )
    st.plotly_chart(kline_fig, width="stretch")

    # 3. Backtest Performance KPIs & Equity Curve
    st.markdown("### 📊 零股真實成本回測績效（T+1 開盤成交 · 嚴格無未來函數）")
    m = bt_result.metrics
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("策略淨報酬率", f"{m['net_return_pct']:+.2f}%", f"vs B&H {m['excess_return_pct']:+.2f}%")
    k2.metric("買進持有報酬率", f"{m['buy_hold_return_pct']:+.2f}%")
    k3.metric("勝率（已平倉）", f"{m['win_rate_pct']:.1f}%", f"平倉 {m['trade_count']} 筆")
    k4.metric("最大回撤 MDD", f"{m['max_drawdown_pct']:.2f}%", f"B&H {m['buy_hold_mdd_pct']:.2f}%")
    k5.metric("期末總資產", f"{m['final_equity']:,.0f} 元")
    k6.metric("總手續費 + 證交稅", f"{m['total_commission'] + m['total_tax']:,} 元", f"含滑價約 {m['total_slippage_est']:,.0f}")

    if m["open_shares"] > 0:
        st.caption(
            f"📌 回測期末仍持有 `{m['open_shares']:,}` 股（未實現損益：`{m['unrealized_pnl']:+,.0f}` 元），已按期末收盤價計入淨值曲線。"
        )
    if bt_result.skipped_limit_up > 0 or bt_result.skipped_limit_down > 0:
        st.caption(
            f"🛡️ 漲跌停保護觸發：跳過漲停鎖死買單 `{bt_result.skipped_limit_up}` 次、延後跌停鎖死賣單 `{bt_result.skipped_limit_down}` 次。"
        )

    st.plotly_chart(_build_equity_figure(bt_result), width="stretch")

    # 4. Trade Logs
    st.markdown("### 🧾 交易明細表")
    if bt_result.trades.empty:
        st.info("此回測期間尚無已平倉交易（若為中長線分批存股，可能目前仍在持股未觸發過熱賣出，可展開下方逐筆委託明細查看買進紀錄）。")
    else:
        tr_disp = bt_result.trades.rename(
            columns={
                "entry_date": "進場日",
                "exit_date": "出場日",
                "shares": "股數",
                "avg_entry_price": "均買價(含滑價)",
                "exit_price": "賣出價(含滑價)",
                "buy_fee": "買入手續費",
                "sell_fee": "賣出手續費",
                "tax": "證交稅",
                "net_pnl": "淨損益(元)",
                "net_pnl_pct": "淨報酬率(%)",
                "hold_days": "持有日數",
                "exit_reason": "出場原因",
            }
        )
        st.dataframe(tr_disp, width="stretch", hide_index=True)

    with st.expander("📋 逐筆委託成交明細（含長線分批加碼紀錄）", expanded=False):
        if bt_result.executions.empty:
            st.caption("尚無任何成交紀錄。")
        else:
            ex_disp = bt_result.executions.rename(
                columns={
                    "trade_date": "成交日(T+1開盤)",
                    "action": "方向",
                    "price": "成交價(含滑價)",
                    "shares": "股數",
                    "fee": "手續費",
                    "tax": "證交稅",
                    "reason": "觸發原因",
                }
            )
            st.dataframe(ex_disp, width="stretch", hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="台股雙策略決策助手",
        page_icon="🇹🇼",
        layout="wide",
    )
    init_db(DEFAULT_DB_PATH)
    _init_session_state()
    _render_sidebar()

    selected_page = st.segmented_control(
        "功能切換",
        options=[PAGE_SCREENER, PAGE_DIAGNOSIS],
        selection_mode="single",
        required=True,
        label_visibility="collapsed",
        key="top_nav_segmented",
    )
    if selected_page and selected_page != st.session_state["active_page"]:
        st.session_state["active_page"] = selected_page

    st.divider()

    if st.session_state["active_page"] == PAGE_SCREENER:
        _render_screener_page()
    else:
        _render_diagnosis_page()


if __name__ == "__main__":
    main()
