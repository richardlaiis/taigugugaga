"""Taiwan Stock Dual-Strategy Decision Assistant — Minimalist Streamlit Dashboard."""

from __future__ import annotations

import html
import os
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from backtest import (
    BacktestResult,
    calc_commission,
    calc_tax,
    default_long_term_config,
    default_short_term_config,
    run_backtest,
)
from data_fetcher import (
    classify_security,
    fetch_market_daily_snapshot,
    fetch_market_monthly_revenue_snapshot,
    fetch_stock_history,
    fetch_stock_monthly_revenue,
)
from db import (
    DEFAULT_DB_PATH,
    add_portfolio_transaction,
    add_to_watchlist,
    delete_portfolio_transaction,
    get_app_setting,
    get_latest_snapshot_info,
    get_monthly_revenue_snapshot_info,
    get_stock_snapshot_row,
    init_db,
    list_portfolio_transactions,
    list_watchlist,
    load_market_snapshot,
    remove_from_watchlist,
    set_app_setting,
)
from portfolio import (
    DEFAULT_INITIAL_CAPITAL,
    calculate_odd_lot_order,
    compute_peak_closes_from_db,
    compute_portfolio_state,
    generate_portfolio_alerts,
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

PAGE_PORTFOLIO = "持倉與掛單"
PAGE_SCREENER = "全市場初篩"
PAGE_DIAGNOSIS = "個股診斷"
ALL_PAGES = [PAGE_PORTFOLIO, PAGE_SCREENER, PAGE_DIAGNOSIS]

MODE_SHORT_LABEL = "短線動能"
MODE_LONG_LABEL = "長線存股"

STARTER_STOCKS = [
    ("2330", "台積電", "short_term"),
    ("0050", "元大台灣50", "long_term"),
    ("00878", "國泰永續高股息", "long_term"),
]

CUSTOM_CSS = """
<style>
.block-container {
    max-width: 1260px;
    padding-top: 4.5rem;
    padding-bottom: 3.5rem;
}
.section-eyebrow {
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    opacity: 0.62;
    margin-bottom: 0.25rem;
}
.page-title {
    font-size: 1.45rem;
    font-weight: 650;
    letter-spacing: -0.01em;
    margin: 0 0 0.2rem 0;
}
.page-subtitle {
    font-size: 0.88rem;
    opacity: 0.7;
    margin: 0 0 1.1rem 0;
}
.pill {
    display: inline-block;
    padding: 0.18rem 0.62rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    line-height: 1.4;
    margin-right: 0.35rem;
    vertical-align: middle;
}
.pill-bullish {
    background: rgba(16, 185, 129, 0.14);
    color: #059669;
    border: 1px solid rgba(16, 185, 129, 0.30);
}
.pill-neutral {
    background: rgba(148, 163, 184, 0.16);
    color: #64748b;
    border: 1px solid rgba(148, 163, 184, 0.30);
}
.pill-bearish {
    background: rgba(239, 68, 68, 0.14);
    color: #dc2626;
    border: 1px solid rgba(239, 68, 68, 0.30);
}
.pill-meta {
    background: rgba(59, 130, 246, 0.10);
    color: #3b82f6;
    border: 1px solid rgba(59, 130, 246, 0.24);
}
.alert-strip {
    padding: 0.75rem 1rem;
    border-radius: 8px;
    margin-bottom: 0.6rem;
    border: 1px solid rgba(128, 128, 128, 0.18);
    border-left-width: 3.5px;
    background: rgba(128, 128, 128, 0.04);
}
.alert-high { border-left-color: #dc2626; }
.alert-medium { border-left-color: #d97706; }
.alert-opportunity { border-left-color: #059669; }
.alert-title { font-weight: 600; font-size: 0.93rem; margin-bottom: 0.15rem; }
.alert-body { font-size: 0.84rem; opacity: 0.82; }
.risk-note {
    font-size: 0.82rem;
    opacity: 0.76;
    padding: 0.65rem 0.9rem;
    border-radius: 6px;
    border: 1px solid rgba(128, 128, 128, 0.20);
    background: rgba(128, 128, 128, 0.04);
    margin-top: 0.6rem;
}
.sidebar-brand {
    font-size: 1.15rem;
    font-weight: 700;
    letter-spacing: -0.01em;
    margin-bottom: 0.1rem;
}
.sidebar-meta {
    font-size: 0.78rem;
    opacity: 0.68;
    line-height: 1.55;
}
</style>
"""


def _pill(text: str, variant: str = "neutral") -> str:
    return f'<span class="pill pill-{variant}">{html.escape(text)}</span>'


def _get_saved_initial_capital() -> float:
    raw = get_app_setting("initial_capital", str(DEFAULT_INITIAL_CAPITAL), db_path=DEFAULT_DB_PATH)
    try:
        return float(raw) if raw is not None else DEFAULT_INITIAL_CAPITAL
    except ValueError:
        return DEFAULT_INITIAL_CAPITAL


def _get_saved_default_page() -> str:
    saved = get_app_setting("default_page", PAGE_SCREENER, db_path=DEFAULT_DB_PATH)
    return saved if saved in ALL_PAGES else PAGE_SCREENER


def _init_session_state() -> None:
    default_page = _get_saved_default_page()
    defaults: dict[str, Any] = {
        "active_page": default_page,
        "top_nav_radio": default_page,
        "selected_stock_id": "2330",
        "diagnosis_stock_input": "2330",
        "selected_strategy_mode": "short_term",
        "diagnosis_mode_radio": "short_term",
        "screener_mode": "short_term",
        "snapshot_df": None,
        "snapshot_meta": None,
        "market_rev_df": None,
        "table_nonce": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # Sanitize stale session_state values across hot reloads (e.g., old page names)
    if st.session_state.get("active_page") not in ALL_PAGES:
        st.session_state["active_page"] = default_page
    if st.session_state.get("top_nav_radio") not in ALL_PAGES:
        st.session_state["top_nav_radio"] = st.session_state["active_page"]

    if st.session_state.get("_pending_nav"):
        nav = st.session_state.pop("_pending_nav")
        if nav.get("stock_id"):
            st.session_state["selected_stock_id"] = nav["stock_id"]
            st.session_state["diagnosis_stock_input"] = nav["stock_id"]
        if nav.get("strategy_mode"):
            st.session_state["selected_strategy_mode"] = nav["strategy_mode"]
            st.session_state["diagnosis_mode_radio"] = nav["strategy_mode"]
        target_page = nav["page"] if nav.get("page") in ALL_PAGES else default_page
        st.session_state["active_page"] = target_page
        st.session_state["top_nav_radio"] = target_page
        st.session_state["table_nonce"] = int(st.session_state.get("table_nonce", 0)) + 1


def _navigate_to_diagnosis(stock_id: str, strategy_mode: str) -> None:
    st.session_state["_pending_nav"] = {
        "page": PAGE_DIAGNOSIS,
        "stock_id": str(stock_id).strip(),
        "strategy_mode": strategy_mode,
    }


PLOTLY_CONFIG = {
    "scrollZoom": False,
    "displaylogo": False,
    "responsive": True,
}


def _load_snapshot(force_refresh: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not force_refresh and st.session_state["snapshot_df"] is not None:
        return st.session_state["snapshot_df"], st.session_state["snapshot_meta"]
    with st.spinner("讀取全市場每日快照..."):
        df, meta = fetch_market_daily_snapshot(db_path=DEFAULT_DB_PATH, force_refresh=force_refresh)
    st.session_state["snapshot_df"] = df
    st.session_state["snapshot_meta"] = meta
    return df, meta


def _load_market_revenue(force_refresh: bool = False) -> pd.DataFrame:
    if not force_refresh and st.session_state["market_rev_df"] is not None:
        return st.session_state["market_rev_df"]
    try:
        rev_df, _ = fetch_market_monthly_revenue_snapshot(db_path=DEFAULT_DB_PATH, force_refresh=force_refresh)
        st.session_state["market_rev_df"] = rev_df
        return rev_df
    except Exception:
        return pd.DataFrame()


def _get_latest_price_map() -> dict[str, float]:
    snap = st.session_state.get("snapshot_df")
    if snap is None or snap.empty:
        snap = load_market_snapshot(db_path=DEFAULT_DB_PATH)
    if snap is None or snap.empty:
        return {}
    return {
        str(r["stock_id"]).strip(): float(r["close"])
        for r in snap.to_dict(orient="records")
        if pd.notna(r.get("close")) and float(r["close"]) > 0
    }


def _render_sidebar() -> None:
    with st.sidebar:
        st.markdown('<div class="sidebar-brand">台股雙策略</div>', unsafe_allow_html=True)
        snap_info = get_latest_snapshot_info(DEFAULT_DB_PATH)
        rev_info = get_monthly_revenue_snapshot_info(DEFAULT_DB_PATH)
        has_token = bool(os.getenv("FINMIND_TOKEN", "").strip())

        status_lines = []
        if snap_info["trade_date"]:
            status_lines.append(f"行情快照：{snap_info['trade_date']}（{snap_info['row_count']:,} 檔）")
        else:
            status_lines.append("行情快照：尚未建立")
        if rev_info.get("latest_ym"):
            status_lines.append(f"月營收：{rev_info['latest_ym']}（{rev_info['row_count']:,} 檔）")
        status_lines.append(f"FinMind：{'已設 Token' if has_token else '免費額度'}")
        st.markdown(f'<div class="sidebar-meta">{"<br/>".join(status_lines)}</div>', unsafe_allow_html=True)

        st.divider()
        st.markdown('<div class="section-eyebrow">快速檢視</div>', unsafe_allow_html=True)
        for sid, sname, smode in STARTER_STOCKS:
            tag = "短線" if smode == "short_term" else "存股"
            if st.button(f"{sid}  {sname} · {tag}", key=f"starter_{sid}", width="stretch"):
                _navigate_to_diagnosis(sid, smode)
                st.rerun()

        st.divider()
        st.markdown('<div class="section-eyebrow">自選股</div>', unsafe_allow_html=True)
        wl_short, wl_long = st.tabs(["短線觀察", "長線存股"])
        for tab, mode in ((wl_short, "short_term"), (wl_long, "long_term")):
            with tab:
                wl_df = list_watchlist(strategy_mode=mode, db_path=DEFAULT_DB_PATH)
                if wl_df.empty:
                    st.caption("尚未加入標的")
                else:
                    for row in wl_df.to_dict(orient="records"):
                        sid = row["stock_id"]
                        sname = row["stock_name"] or ""
                        col_go, col_del = st.columns([5, 1])
                        with col_go:
                            if st.button(
                                f"{sid} {sname}".strip(),
                                key=f"wl_go_{mode}_{sid}",
                                width="stretch",
                            ):
                                _navigate_to_diagnosis(sid, mode)
                                st.rerun()
                        with col_del:
                            if st.button("×", key=f"wl_del_{mode}_{sid}", help="移除"):
                                remove_from_watchlist(sid, mode, db_path=DEFAULT_DB_PATH)
                                st.rerun()

        st.divider()
        with st.expander("偏好設定", expanded=False):
            cur_default = _get_saved_default_page()
            chosen_default = st.selectbox(
                "開啟預設分頁",
                options=ALL_PAGES,
                index=ALL_PAGES.index(cur_default),
                key="sidebar_default_page_select",
            )
            if chosen_default != cur_default:
                set_app_setting("default_page", chosen_default, db_path=DEFAULT_DB_PATH)
                st.toast(f"已更新預設分頁：{chosen_default}")

            cur_cap = _get_saved_initial_capital()
            new_cap = st.number_input(
                "帳本初始本金（TWD）",
                min_value=10_000.0,
                max_value=50_000_000.0,
                value=float(cur_cap),
                step=10_000.0,
                key="sidebar_init_cap",
            )
            if new_cap != cur_cap and st.button("儲存本金設定", width="stretch"):
                set_app_setting("initial_capital", str(new_cap), db_path=DEFAULT_DB_PATH)
                st.toast(f"已更新初始本金為 {new_cap:,.0f} 元")
                st.rerun()


# =============================================================================
# Page 1: Portfolio Ledger, Alerts & Tomorrow Odd-Lot Calculator
# =============================================================================


def _render_portfolio_page() -> None:
    h_left, h_right = st.columns([4, 1.2])
    with h_left:
        st.markdown('<div class="page-title">持倉與掛單</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="page-subtitle">短線與長線部位隔離記帳，自動套用零股 2.8 折手續費與證交稅。</div>',
            unsafe_allow_html=True,
        )
    with h_right:
        st.write("")
        sync_btn = st.button("同步持倉資料", width="stretch")

    tx_df = list_portfolio_transactions(db_path=DEFAULT_DB_PATH)
    initial_capital = _get_saved_initial_capital()
    latest_prices = _get_latest_price_map()

    if sync_btn:
        with st.spinner("正在更新最新收盤價、持倉歷史與月營收..."):
            try:
                _load_snapshot(force_refresh=False)
                latest_prices = _get_latest_price_map()
            except Exception as exc:
                st.warning(f"全市場快照同步失敗：{exc}")
            prelim = compute_portfolio_state(tx_df, initial_capital=initial_capital, latest_prices=latest_prices)
            if not prelim.positions.empty:
                for sid in prelim.positions["stock_id"].unique():
                    try:
                        fetch_stock_history(str(sid), db_path=DEFAULT_DB_PATH, years=3, force_refresh=False)
                        fetch_stock_monthly_revenue(str(sid), db_path=DEFAULT_DB_PATH, years=3, force_refresh=False)
                    except Exception as exc:
                        st.warning(f"{sid} 同步略過：{exc}")
        st.toast("持倉資料同步完成")

    peak_closes = compute_peak_closes_from_db(tx_df, latest_prices=latest_prices, db_path=DEFAULT_DB_PATH)
    summary = compute_portfolio_state(
        tx_df,
        initial_capital=initial_capital,
        latest_prices=latest_prices,
        peak_closes=peak_closes,
        trailing_stop_pct=0.05,
    )

    tab_overview, tab_calc, tab_ledger = st.tabs(["戰報與持倉", "明日零股試算", "交易記帳與流水"])

    with tab_overview:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("總資產", f"{summary.total_equity:,.0f} 元", f"淨投入 {summary.net_contributed_capital:,.0f}")
        k2.metric("可用現金", f"{summary.cash_balance:,.0f} 元", f"資金使用率 {summary.capital_utilization_pct:.1f}%")
        k3.metric("含息總損益", f"{summary.total_net_return_twd:+,.0f} 元", f"{summary.total_net_return_pct:+.2f}%")
        k4.metric("累計領息 / 稅費", f"+{summary.total_dividends:,.0f} 元", f"已付稅費 {summary.total_fees + summary.total_taxes:,}")

        st.markdown('<div class="section-eyebrow" style="margin-top:1.1rem;">今日盤後警示</div>', unsafe_allow_html=True)
        alerts = generate_portfolio_alerts(summary.positions, db_path=DEFAULT_DB_PATH)
        if summary.positions.empty:
            st.caption("目前尚無持倉。請至「交易記帳與流水」登錄買進紀錄，或先前往「全市場初篩」挑選標的。")
        elif not alerts:
            st.caption("所有持倉目前皆正常，無觸及移動停損、過熱警戒或月營收惡化條件。")
        else:
            for idx, al in enumerate(alerts):
                c_msg, c_btn = st.columns([5.2, 1])
                with c_msg:
                    st.markdown(
                        f'<div class="alert-strip alert-{al.severity}">'
                        f'<div class="alert-title">{html.escape(al.title)}</div>'
                        f'<div class="alert-body">{html.escape(al.detail)}　·　{html.escape(al.action_hint)}</div>'
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                with c_btn:
                    st.write("")
                    if st.button("檢視", key=f"alert_go_{idx}_{al.stock_id}_{al.strategy_mode}", width="stretch"):
                        _navigate_to_diagnosis(al.stock_id, al.strategy_mode)
                        st.rerun()

        st.markdown('<div class="section-eyebrow" style="margin-top:1.1rem;">現有持倉明細</div>', unsafe_allow_html=True)
        if not summary.positions.empty:
            sub_st, sub_lt = st.tabs(["短線持倉", "長線存股持倉"])
            with sub_st:
                st_pos = summary.positions[summary.positions["strategy_mode"] == "short_term"].reset_index(drop=True)
                if st_pos.empty:
                    st.caption("目前無短線持倉。")
                else:
                    st_disp = pd.DataFrame(
                        {
                            "代號": st_pos["stock_id"],
                            "名稱": st_pos["stock_name"],
                            "股數": st_pos["shares"],
                            "均買價": st_pos["avg_buy_price"],
                            "損益兩平價": st_pos["breakeven_price"],
                            "現價": st_pos["current_price"],
                            "-5% 停損價": st_pos["trailing_stop_price"],
                            "距停損(%)": st_pos["distance_to_stop_pct"],
                            "未實現損益": st_pos["unrealized_pnl"],
                            "報酬率(%)": st_pos["unrealized_pnl_pct"],
                        }
                    )
                    ev_st = st.dataframe(
                        st_disp,
                        width="stretch",
                        hide_index=True,
                        on_select="rerun",
                        selection_mode="single-row",
                        key=f"portfolio_short_table_{st.session_state['table_nonce']}",
                    )
                    if ev_st and hasattr(ev_st, "selection") and ev_st.selection.rows:
                        chosen = str(st_pos.iloc[ev_st.selection.rows[0]]["stock_id"])
                        _navigate_to_diagnosis(chosen, "short_term")
                        st.rerun()

            with sub_lt:
                lt_pos = summary.positions[summary.positions["strategy_mode"] == "long_term"].reset_index(drop=True)
                if lt_pos.empty:
                    st.caption("目前無長線存股持倉。")
                else:
                    lt_disp = pd.DataFrame(
                        {
                            "代號": lt_pos["stock_id"],
                            "名稱": lt_pos["stock_name"],
                            "股數": lt_pos["shares"],
                            "均買價": lt_pos["avg_buy_price"],
                            "含息成本": lt_pos["div_adj_cost"],
                            "損益兩平價": lt_pos["breakeven_price"],
                            "現價": lt_pos["current_price"],
                            "累計領息": lt_pos["dividends_received"],
                            "含息總損益": lt_pos["total_pnl_incl_div"],
                            "含息報酬(%)": lt_pos["total_pnl_incl_div_pct"],
                        }
                    )
                    ev_lt = st.dataframe(
                        lt_disp,
                        width="stretch",
                        hide_index=True,
                        on_select="rerun",
                        selection_mode="single-row",
                        key=f"portfolio_long_table_{st.session_state['table_nonce']}",
                    )
                    if ev_lt and hasattr(ev_lt, "selection") and ev_lt.selection.rows:
                        chosen = str(lt_pos.iloc[ev_lt.selection.rows[0]]["stock_id"])
                        _navigate_to_diagnosis(chosen, "long_term")
                        st.rerun()
            st.caption("點選表格任一列可直接跳轉至該標的診斷頁。")

    with tab_calc:
        st.markdown('<div class="section-eyebrow">明日零股掛單試算</div>', unsafe_allow_html=True)
        oc1, oc2, oc3, oc4 = st.columns(4)
        with oc1:
            calc_sid = st.text_input("標的代號", value=st.session_state["selected_stock_id"], key="calc_order_sid").strip()
            calc_sec = classify_security(calc_sid) or "stock"
            snap_c = get_stock_snapshot_row(calc_sid, db_path=DEFAULT_DB_PATH) if calc_sid else None
            default_ref_p = float(snap_c["close"]) if (snap_c and pd.notna(snap_c.get("close"))) else 100.0
        with oc2:
            calc_mode = st.selectbox(
                "策略歸屬",
                options=["short_term", "long_term"],
                format_func=lambda m: "短線動能（上限 20%）" if m == "short_term" else "長線存股（單批 25%）",
                key="calc_order_mode",
            )
        with oc3:
            default_budget = round(summary.total_equity * (0.20 if calc_mode == "short_term" else 0.25), -2)
            calc_budget = st.number_input(
                "預計投入金額（TWD）",
                min_value=100.0,
                max_value=10_000_000.0,
                value=float(max(1000.0, default_budget)),
                step=1000.0,
            )
        with oc4:
            calc_price = st.number_input(
                "參考掛單價（元）",
                min_value=0.01,
                max_value=100_000.0,
                value=float(default_ref_p),
                step=0.5,
            )

        est = calculate_odd_lot_order(
            stock_id=calc_sid or "N/A",
            ref_price=float(calc_price),
            budget=float(calc_budget),
            security_type=calc_sec,  # type: ignore[arg-type]
            odd_lot=True,
            slippage=0.0015,
            strategy_mode=calc_mode,  # type: ignore[arg-type]
            total_equity=summary.total_equity,
        )

        with st.container(border=True):
            r1, r2, r3, r4, r5 = st.columns(5)
            r1.metric("建議掛單股數", f"{est.shares:,} 股", f"佔總資產 {est.position_pct_of_equity:.1f}%")
            r2.metric("含滑價預估價", f"{est.exec_price_with_slippage:.2f} 元", "滑價 0.15%")
            r3.metric("總需現金", f"{est.total_cash_needed:,.0f} 元", f"手續費 {est.buy_fee} 元")
            r4.metric("損益兩平賣價", f"{est.breakeven_sell_price:.2f} 元", f"稅 {'0.1%' if calc_sec == 'etf' else '0.3%'}")
            r5.metric(
                "-5% 停損參考價" if calc_mode == "short_term" else "長線紀律",
                f"{est.stop_loss_price:.2f} 元" if est.stop_loss_price else "不設短線停損",
            )

        if est.exceeds_short_term_limit:
            st.warning(f"預計投入佔總資產 {est.position_pct_of_equity:.1f}%，已超過短線單筆上限 20%（約 {summary.total_equity * 0.20:,.0f} 元）。")
        if est.total_cash_needed > summary.cash_balance:
            st.warning(f"帳本可用現金為 {summary.cash_balance:,.0f} 元，不足本次試算總需現金 {est.total_cash_needed:,.0f} 元。")

    with tab_ledger:
        tx_type = st.radio(
            "異動類型",
            options=["BUY", "SELL", "DIVIDEND", "DEPOSIT", "WITHDRAW"],
            format_func=lambda t: {
                "BUY": "買進",
                "SELL": "賣出",
                "DIVIDEND": "領息",
                "DEPOSIT": "追加本金",
                "WITHDRAW": "提領本金",
            }[t],
            horizontal=True,
        )

        with st.form("portfolio_tx_form", clear_on_submit=True):
            f1, f2, f3 = st.columns(3)
            with f1:
                tx_date_val = st.date_input("日期", value=date.today())
            if tx_type in ("BUY", "SELL"):
                with f2:
                    f_sid = st.text_input("標的代號", value=st.session_state["selected_stock_id"]).strip()
                with f3:
                    f_mode = st.selectbox(
                        "策略歸屬",
                        options=["short_term", "long_term"],
                        format_func=lambda m: MODE_SHORT_LABEL if m == "short_term" else MODE_LONG_LABEL,
                    )
                f4, f5, f6 = st.columns(3)
                with f4:
                    f_shares = st.number_input("股數", min_value=1, max_value=10_000_000, value=100, step=10)
                with f5:
                    snap_f = get_stock_snapshot_row(f_sid, db_path=DEFAULT_DB_PATH) if f_sid else None
                    f_def_price = float(snap_f["close"]) if (snap_f and pd.notna(snap_f.get("close"))) else 100.0
                    f_price = st.number_input("成交單價（元）", min_value=0.01, max_value=100_000.0, value=f_def_price, step=0.5)
                with f6:
                    f_odd = st.checkbox("零股 2.8 折（低消 1 元）", value=True)
                f_note = st.text_input("備註（選填）")
                submitted = st.form_submit_button("寫入帳本", width="stretch")
                if submitted and f_sid:
                    sec_t = classify_security(f_sid) or "stock"
                    snap_info_row = get_stock_snapshot_row(f_sid, db_path=DEFAULT_DB_PATH)
                    tval = float(f_shares) * float(f_price)
                    auto_fee = calc_commission(tval, odd_lot=f_odd)
                    auto_tax = calc_tax(tval, security_type=sec_t) if tx_type == "SELL" else 0
                    add_portfolio_transaction(
                        tx_date=tx_date_val.isoformat(),
                        tx_type=tx_type,
                        stock_id=f_sid,
                        stock_name=(snap_info_row["stock_name"] if snap_info_row else "") or "",
                        market=(snap_info_row["market"] if snap_info_row else "") or "",
                        security_type=sec_t,
                        strategy_mode=f_mode,
                        shares=int(f_shares),
                        price=float(f_price),
                        fee=auto_fee,
                        tax=auto_tax,
                        amount=tval,
                        odd_lot=f_odd,
                        note=f_note,
                        db_path=DEFAULT_DB_PATH,
                    )
                    st.toast(f"已登錄 {tx_type} {f_sid} {f_shares} 股 @ {f_price}")
                    st.rerun()

            elif tx_type == "DIVIDEND":
                with f2:
                    f_sid = st.text_input("配息代號", value="00878").strip()
                with f3:
                    f_mode = st.selectbox(
                        "策略歸屬",
                        options=["long_term", "short_term"],
                        format_func=lambda m: MODE_LONG_LABEL if m == "long_term" else MODE_SHORT_LABEL,
                    )
                f_amt = st.number_input("實領現金股利（TWD）", min_value=1.0, max_value=10_000_000.0, value=1000.0, step=100.0)
                f_note = st.text_input("備註（選填）")
                submitted = st.form_submit_button("寫入領息紀錄", width="stretch")
                if submitted and f_sid:
                    snap_info_row = get_stock_snapshot_row(f_sid, db_path=DEFAULT_DB_PATH)
                    add_portfolio_transaction(
                        tx_date=tx_date_val.isoformat(),
                        tx_type="DIVIDEND",
                        stock_id=f_sid,
                        stock_name=(snap_info_row["stock_name"] if snap_info_row else "") or "",
                        market=(snap_info_row["market"] if snap_info_row else "") or "",
                        security_type=classify_security(f_sid) or "stock",
                        strategy_mode=f_mode,
                        amount=float(f_amt),
                        note=f_note,
                        db_path=DEFAULT_DB_PATH,
                    )
                    st.toast(f"已登錄 {f_sid} 領息 +{f_amt:,.0f} 元")
                    st.rerun()

            else:
                with f2:
                    f_amt = st.number_input(
                        "追加金額（TWD）" if tx_type == "DEPOSIT" else "提領金額（TWD）",
                        min_value=100.0,
                        max_value=50_000_000.0,
                        value=10_000.0,
                        step=1_000.0,
                    )
                with f3:
                    f_note = st.text_input("備註（選填）")
                submitted = st.form_submit_button("寫入資金異動", width="stretch")
                if submitted:
                    add_portfolio_transaction(
                        tx_date=tx_date_val.isoformat(),
                        tx_type=tx_type,
                        strategy_mode="cash",
                        amount=float(f_amt),
                        note=f_note,
                        db_path=DEFAULT_DB_PATH,
                    )
                    st.toast(f"已登錄資金異動 {f_amt:,.0f} 元")
                    st.rerun()

        st.markdown(f'<div class="section-eyebrow" style="margin-top:1.1rem;">交易流水（共 {len(tx_df)} 筆）</div>', unsafe_allow_html=True)
        if tx_df.empty:
            st.caption("尚無紀錄。")
        else:
            tx_disp = tx_df[["id", "tx_date", "tx_type", "stock_id", "stock_name", "strategy_mode", "shares", "price", "fee", "tax", "amount", "note"]].rename(
                columns={
                    "id": "編號",
                    "tx_date": "日期",
                    "tx_type": "類型",
                    "stock_id": "代號",
                    "stock_name": "名稱",
                    "strategy_mode": "策略",
                    "shares": "股數",
                    "price": "單價",
                    "fee": "手續費",
                    "tax": "證交稅",
                    "amount": "金額",
                    "note": "備註",
                }
            )
            st.dataframe(tx_disp.iloc[::-1], width="stretch", hide_index=True)
            dc1, dc2 = st.columns([3, 1])
            with dc1:
                del_id = st.selectbox("欲刪除之流水編號", options=tx_df["id"].tolist()[::-1], key="del_tx_id")
            with dc2:
                st.write("")
                if st.button("刪除紀錄", width="stretch"):
                    delete_portfolio_transaction(int(del_id), db_path=DEFAULT_DB_PATH)
                    st.toast(f"已刪除編號 #{del_id}")
                    st.rerun()


# =============================================================================
# Page 2: Full-Market Daily Screener
# =============================================================================


def _format_screener_display(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    if df.empty:
        return df
    cols: dict[str, Any] = {
        "代號": df["stock_id"],
        "名稱": df["stock_name"],
        "市場": df["market"],
        "收盤": pd.to_numeric(df["close"], errors="coerce").round(2),
        "漲跌(%)": pd.to_numeric(df["change_pct"], errors="coerce").round(2),
        "量(張)": (pd.to_numeric(df["volume"], errors="coerce") / 1000.0).round(0).astype("Int64"),
    }
    if mode == "long_term":
        cols["殖利率(%)"] = pd.to_numeric(df["dividend_yield"], errors="coerce").round(2)
        cols["本益比"] = pd.to_numeric(df["pe_ratio"], errors="coerce").round(1)
        if "rev_yoy_pct" in df.columns:
            cols["月營收YoY(%)"] = pd.to_numeric(df["rev_yoy_pct"], errors="coerce").round(1)
    else:
        cols["外資(張)"] = (pd.to_numeric(df["foreign_net"], errors="coerce") / 1000.0).round(0).astype("Int64")
        cols["投信(張)"] = (pd.to_numeric(df["trust_net"], errors="coerce") / 1000.0).round(0).astype("Int64")

    cols["當日初篩分"] = pd.to_numeric(df["score"], errors="coerce").round(1)
    cols["判定"] = df["signal_label"]
    cols["摘要理由"] = df["reasons"]
    return pd.DataFrame(cols)


def _render_screener_page() -> None:
    st.markdown('<div class="page-title">全市場初篩</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">依據最新交易日 TWSE 與 TPEx 批次快照快速海選 Top 20，點選任一列即可進入個股深度診斷。</div>',
        unsafe_allow_html=True,
    )

    col_mode, col_type, col_refresh = st.columns([2.2, 1.5, 1.1])
    with col_mode:
        mode_choice = st.radio(
            "策略清單",
            options=["short_term", "long_term"],
            format_func=lambda m: "短線動能 Top 20" if m == "short_term" else "長線存股 Top 20",
            horizontal=True,
            key="screener_mode_radio",
            index=0 if st.session_state["screener_mode"] == "short_term" else 1,
        )
        st.session_state["screener_mode"] = mode_choice

    with col_type:
        sec_filter = st.selectbox(
            "標的類型",
            options=["all", "stock", "etf"],
            format_func=lambda x: {"all": "全部（個股 + ETF）", "stock": "一般個股", "etf": "ETF"}[x],
        )

    with col_refresh:
        st.write("")
        force_btn = st.button("更新快照", width="stretch")

    with st.expander("安全過濾條件", expanded=False):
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

    src_label = "本機快取" if meta.get("from_cache") else "即時更新"
    st.caption(f"{src_label} · {meta.get('message', '')}")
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
    else:
        market_rev_df = _load_market_revenue(force_refresh=force_btn)
        screened = screen_long_term(
            snapshot_df,
            top_n=20,
            min_volume_shares=int(min_lots) * 1000,
            min_price=float(min_price),
            security_filter=sec_filter,
            revenue_df=market_rev_df,
        )

    if screened.empty:
        st.info("目前過濾條件下無符合標的，請調整成交量或類型篩選。")
        return

    display_df = _format_screener_display(screened, mode=mode_choice)
    event = st.dataframe(
        display_df,
        width="stretch",
        height=460,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key=f"screener_table_{mode_choice}_{sec_filter}_{st.session_state['table_nonce']}",
    )

    selected_rows = event.selection.rows if event and hasattr(event, "selection") else []
    if selected_rows:
        chosen_stock_id = str(screened.iloc[selected_rows[0]]["stock_id"])
        _navigate_to_diagnosis(chosen_stock_id, mode_choice)
        st.rerun()


# =============================================================================
# Page 3: Deep Stock Diagnosis, Backtest & Fundamentals
# =============================================================================


def _build_kline_figure(
    df: pd.DataFrame,
    executions: pd.DataFrame,
    strategy_mode: str,
) -> go.Figure:
    has_inst = "inst_total_net" in df.columns and df["inst_total_net"].notna().any()
    rows = 3 if has_inst else 2
    row_heights = [0.60, 0.20, 0.20] if has_inst else [0.74, 0.26]
    subplot_titles = ["還原權息日 K 線", "成交量（張）", "三大法人（張）"] if has_inst else ["還原權息日 K 線", "成交量（張）"]

    fig = make_subplots(
        rows=rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.045,
        row_heights=row_heights,
        subplot_titles=subplot_titles,
    )

    x_dates = df["trade_date"].astype(str)

    fig.add_trace(
        go.Candlestick(
            x=x_dates,
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name="日K",
            increasing_line_color="#e11d48",
            increasing_fillcolor="#e11d48",
            decreasing_line_color="#0d9488",
            decreasing_fillcolor="#0d9488",
        ),
        row=1,
        col=1,
    )

    ma_specs = (
        [("ma5", "MA5", "#f59e0b"), ("ma10", "MA10", "#3b82f6"), ("ma20", "MA20", "#8b5cf6")]
        if strategy_mode == "short_term"
        else [("ma60", "MA60", "#3b82f6"), ("ma120", "MA120", "#f59e0b"), ("ma240", "MA240", "#ec4899")]
    )
    for col_name, label, color in ma_specs:
        if col_name in df.columns and df[col_name].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=x_dates,
                    y=df[col_name],
                    mode="lines",
                    name=label,
                    line=dict(width=1.35, color=color),
                ),
                row=1,
                col=1,
            )

    if not executions.empty:
        buys = executions[executions["action"] == "BUY"]
        sells = executions[executions["action"] == "SELL"]
        if not buys.empty:
            fig.add_trace(
                go.Scatter(
                    x=buys["trade_date"].astype(str),
                    y=buys["price"],
                    mode="markers",
                    name="買進",
                    marker=dict(symbol="triangle-up", size=10, color="#2563eb", line=dict(color="#ffffff", width=1)),
                    text=[f"買進 {s} 股 @ {p:.2f}（{r}）" for s, p, r in zip(buys["shares"], buys["price"], buys["reason"])],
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
                    name="賣出",
                    marker=dict(symbol="triangle-down", size=10, color="#64748b", line=dict(color="#ffffff", width=1)),
                    text=[f"賣出 {s} 股 @ {p:.2f}（{r}）" for s, p, r in zip(sells["shares"], sells["price"], sells["reason"])],
                    hoverinfo="x+text",
                ),
                row=1,
                col=1,
            )

    vol_colors = np.where(df["close"] >= df["open"], "rgba(225, 29, 72, 0.55)", "rgba(13, 148, 136, 0.55)")
    fig.add_trace(
        go.Bar(x=x_dates, y=df["volume"] / 1000.0, name="成交量", marker_color=vol_colors, showlegend=False),
        row=2,
        col=1,
    )

    if has_inst:
        if "foreign_net" in df.columns and df["foreign_net"].notna().any():
            fig.add_trace(
                go.Bar(
                    x=x_dates,
                    y=pd.to_numeric(df["foreign_net"], errors="coerce") / 1000.0,
                    name="外資",
                    marker_color="rgba(59, 130, 246, 0.72)",
                ),
                row=3,
                col=1,
            )
        if "trust_net" in df.columns and df["trust_net"].notna().any():
            fig.add_trace(
                go.Bar(
                    x=x_dates,
                    y=pd.to_numeric(df["trust_net"], errors="coerce") / 1000.0,
                    name="投信",
                    marker_color="rgba(244, 114, 182, 0.78)",
                ),
                row=3,
                col=1,
            )

    fig.update_layout(
        height=540 if has_inst else 440,
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=8, r=8, t=42, b=8),
    )
    fig.update_xaxes(type="category", nticks=9)
    return fig


def _build_monthly_revenue_figure(rev_df: pd.DataFrame, drop_threshold: float = -20.0) -> go.Figure:
    sub = rev_df.sort_values("year_month").tail(24)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    x = sub["year_month"].astype(str)
    rev_billion = pd.to_numeric(sub["revenue"], errors="coerce") / 1e8
    yoy = pd.to_numeric(sub["yoy_pct"], errors="coerce")
    bar_colors = np.where(yoy.fillna(0) >= 0, "rgba(37, 99, 235, 0.45)", "rgba(148, 163, 184, 0.45)")

    fig.add_trace(
        go.Bar(x=x, y=rev_billion, name="單月營收（億元）", marker_color=bar_colors),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=yoy,
            mode="lines+markers",
            name="年增率 YoY (%)",
            line=dict(color="#2563eb", width=2.1),
            marker=dict(size=5),
        ),
        secondary_y=True,
    )
    fig.add_hline(y=0, line_dash="dot", line_color="#94a3b8", secondary_y=True)
    fig.add_hline(
        y=drop_threshold,
        line_dash="dash",
        line_color="#dc2626",
        annotation_text=f"惡化警戒 {drop_threshold:.0f}%",
        secondary_y=True,
    )
    fig.update_layout(
        height=350,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=8, r=8, t=36, b=8),
    )
    fig.update_yaxes(title_text="營收（億元）", secondary_y=False)
    fig.update_yaxes(title_text="YoY (%)", secondary_y=True)
    fig.update_xaxes(type="category")
    return fig


def _build_equity_figure(bt_result: BacktestResult) -> go.Figure:
    eq = bt_result.equity_curve
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=eq["trade_date"].astype(str),
            y=eq["equity"],
            mode="lines",
            name="策略淨值",
            line=dict(color="#2563eb", width=2.2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=eq["trade_date"].astype(str),
            y=eq["buy_hold_equity"],
            mode="lines",
            name="買進持有（100% 滿倉）",
            line=dict(color="#94a3b8", width=1.6, dash="dash"),
        )
    )
    fig.update_layout(
        height=340,
        hovermode="x unified",
        yaxis_title="總資產（TWD）",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=8, r=8, t=32, b=8),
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
    tax_txt = "ETF · 稅 0.1%" if sec_type == "etf" else "個股 · 稅 0.3%"

    with st.container(border=True):
        h1, h2 = st.columns([3.4, 1.1])
        with h1:
            st.markdown(
                f'<div style="font-size:1.28rem;font-weight:700;margin-bottom:0.35rem;">'
                f"{html.escape(stock_id)} {html.escape(stock_name)}"
                f"</div>"
                f"{_pill(diag.strategy_label, 'meta')}"
                f"{_pill(diag.signal_label, diag.signal_level)}"
                f"{_pill(f'{market} · {tax_txt}', 'neutral')}",
                unsafe_allow_html=True,
            )
        with h2:
            st.metric("深度策略分", f"{diag.score:.1f} / 100")

        if diag.key_metrics:
            st.write("")
            m_cols = st.columns(len(diag.key_metrics))
            for col, (k, v) in zip(m_cols, diag.key_metrics.items()):
                col.metric(k, str(v))

        st.markdown('<div class="section-eyebrow" style="margin-top:0.8rem;">觸發理由</div>', unsafe_allow_html=True)
        for r in diag.reasons:
            st.markdown(f"- {r}")

        st.markdown(f'<div class="risk-note">風險提醒：{html.escape(diag.risk_reminder)}</div>', unsafe_allow_html=True)


def _render_diagnosis_page() -> None:
    c_in, c_mode, c_btn1, c_btn2 = st.columns([1.2, 1.9, 1.0, 1.0])
    with c_in:
        stock_id_input = st.text_input(
            "標的代號",
            placeholder="2330 / 0050 / 00878",
            key="diagnosis_stock_input",
        ).strip()
        if stock_id_input:
            st.session_state["selected_stock_id"] = stock_id_input

    with c_mode:
        mode = st.radio(
            "策略模式",
            options=["short_term", "long_term"],
            format_func=lambda m: MODE_SHORT_LABEL if m == "short_term" else MODE_LONG_LABEL,
            horizontal=True,
            key="diagnosis_mode_radio",
        )
        st.session_state["selected_strategy_mode"] = mode

    with c_btn1:
        st.write("")
        force_hist = st.button("更新資料", width="stretch")

    with c_btn2:
        st.write("")
        add_wl_btn = st.button("加入自選", width="stretch")

    stock_id = st.session_state["selected_stock_id"].strip()
    if not stock_id:
        st.info("請輸入台股代號（例如 2330、0050、00878）。")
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
        st.toast(f"已將 {stock_id} {stock_name} 加入{'短線觀察' if mode == 'short_term' else '長線存股'}")

    try:
        with st.spinner(f"載入 {stock_id} 近 3 年還原資料..."):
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

    rev_df = pd.DataFrame()
    if sec_type != "etf":
        if mode == "long_term" or force_hist:
            with st.spinner(f"載入 {stock_id} 月營收資料..."):
                rev_df, _ = fetch_stock_monthly_revenue(
                    stock_id,
                    db_path=DEFAULT_DB_PATH,
                    years=3,
                    force_refresh=force_hist,
                )
        else:
            from db import load_monthly_revenue
            rev_df = load_monthly_revenue(stock_id, limit_months=36, db_path=DEFAULT_DB_PATH)

    st.caption(
        f"{'歷史快取' if hist_meta['from_cache'] else '已更新 3 年還原價'} · "
        f"{hist_meta['min_date']} 至 {hist_meta['max_date']}（{hist_meta['row_count']} 個交易日）"
    )

    tab_diag, tab_bt, tab_fund = st.tabs(["診斷與走勢", "策略回測", "基本面與營收"])

    # Read backtest / revenue parameters (kept cleanly inside tab_bt / tab_fund with sensible defaults)
    rev_consec_months = int(st.session_state.get("cfg_rev_consec", 3))
    rev_drop_pct = float(st.session_state.get("cfg_rev_drop", -20.0))

    if mode == "short_term":
        sig_df = generate_short_term_signals(hist_df)
        diag = diagnose_short_term(sig_df, snapshot_row=snap_row)
    else:
        sig_df = generate_long_term_signals(hist_df)
        diag = diagnose_long_term(
            sig_df,
            snapshot_row=snap_row,
            revenue_df=rev_df,
            security_type=sec_type,
            rev_consecutive_neg_months=rev_consec_months,
            rev_single_drop_pct=rev_drop_pct,
        )

    # Backtest config from session state or defaults
    initial_capital = float(st.session_state.get("bt_capital", 200_000))
    odd_lot = bool(st.session_state.get("bt_odd_lot", True))
    slippage_pct = float(st.session_state.get("bt_slippage", 0.15))
    if mode == "short_term":
        bt_cfg = default_short_term_config(
            security_type=sec_type,
            initial_capital=initial_capital,
            max_position_pct=float(st.session_state.get("bt_st_pos", 20)) / 100.0,
            tranche_pct=float(st.session_state.get("bt_st_pos", 20)) / 100.0,
            odd_lot=odd_lot,
            slippage=slippage_pct / 100.0,
            trailing_stop_pct=float(st.session_state.get("bt_st_stop", 5)) / 100.0,
            max_hold_days=int(st.session_state.get("bt_st_hold", 5)),
            extend_winner_hold=bool(st.session_state.get("bt_st_extend", True)),
        )
    else:
        bt_cfg = default_long_term_config(
            security_type=sec_type,
            initial_capital=initial_capital,
            max_position_pct=float(st.session_state.get("bt_lt_max", 100)) / 100.0,
            tranche_pct=float(st.session_state.get("bt_lt_tranche", 25)) / 100.0,
            min_buy_interval_days=int(st.session_state.get("bt_lt_interval", 5)),
            overheated_sell_fraction=float(st.session_state.get("bt_lt_overheat_sell", 0.0)),
            odd_lot=odd_lot,
            slippage=slippage_pct / 100.0,
        )

    bt_result = run_backtest(sig_df, config=bt_cfg)

    with tab_diag:
        _render_diagnosis_card(stock_id, stock_name, resolved_market, sec_type, diag)

        chart_range = st.radio(
            "顯示區間",
            options=["近半年", "近一年", "完整三年"],
            index=1,
            horizontal=True,
            label_visibility="collapsed",
        )
        plot_df = sig_df.tail(120) if chart_range == "近半年" else (sig_df.tail(250) if chart_range == "近一年" else sig_df)
        min_plot_date = str(plot_df["trade_date"].iloc[0])
        plot_execs = (
            bt_result.executions[bt_result.executions["trade_date"].astype(str) >= min_plot_date]
            if not bt_result.executions.empty
            else bt_result.executions
        )
        st.plotly_chart(_build_kline_figure(plot_df, plot_execs, strategy_mode=mode), width="stretch", config=PLOTLY_CONFIG)

    with tab_bt:
        with st.expander("調整回測參數", expanded=False):
            p1, p2, p3 = st.columns(3)
            with p1:
                st.number_input("初始本金（TWD）", min_value=10_000, max_value=10_000_000, value=200_000, step=10_000, key="bt_capital")
                st.selectbox(
                    "交易單位",
                    options=[True, False],
                    format_func=lambda v: "零股（2.8 折、低消 1 元）" if v else "整張（2.8 折、低消 20 元）",
                    key="bt_odd_lot",
                )
            with p2:
                st.number_input("單邊滑價（%）", min_value=0.0, max_value=1.0, value=0.15, step=0.05, key="bt_slippage")
                if mode == "short_term":
                    st.slider("單筆最高部位（%）", 5, 100, 20, 5, key="bt_st_pos")
                    st.checkbox("獲利中改以移動停利續抱（不於第 N 日強制平倉）", value=True, key="bt_st_extend")
                else:
                    st.slider("單次分批加碼（%）", 10, 50, 25, 5, key="bt_lt_tranche")
                    st.selectbox(
                        "過熱警戒區處置方式",
                        options=[0.0, 0.25, 0.5, 1.0],
                        format_func=lambda f: {
                            0.0: "暫停加碼、核心續抱（0% 賣出）",
                            0.25: "部分獲利調節（賣出 25%）",
                            0.5: "減半調節（賣出 50%）",
                            1.0: "全數出清（賣出 100%）",
                        }[f],
                        key="bt_lt_overheat_sell",
                    )
            with p3:
                if mode == "short_term":
                    st.slider("移動停損（%）", 2, 15, 5, 1, key="bt_st_stop")
                    st.slider("未獲利最長持有日", 1, 15, 5, 1, key="bt_st_hold")
                else:
                    st.slider("最高累計部位（%）", 25, 100, 100, 25, key="bt_lt_max")
                    st.slider("分批加碼最小間隔（交易日）", 1, 20, 5, 1, key="bt_lt_interval")

        m = bt_result.metrics
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("總資產淨報酬", f"{m['net_return_pct']:+.2f}%", f"平均資金使用率 {m['avg_exposure_pct']:.1f}%")
        if mode == "short_term" and bt_cfg.max_position_pct < 0.99:
            k2.metric(
                f"配置部位報酬（{int(bt_cfg.max_position_pct * 100)}% 上限）",
                f"{m['allocated_return_pct']:+.2f}%",
                f"期末資產 {m['final_equity']:,.0f}",
            )
        else:
            k2.metric("期末總資產", f"{m['final_equity']:,.0f} 元", f"買進次數 {m['buy_execution_count']}")
        k3.metric("買進持有（100% 滿倉）", f"{m['buy_hold_return_pct']:+.2f}%", f"B&H MDD {m['buy_hold_mdd_pct']:.1f}%")
        k4.metric("策略最大回撤 MDD", f"{m['max_drawdown_pct']:.2f}%", f"平倉勝率 {m['win_rate_pct']:.1f}%")
        k5.metric("總稅費成本", f"{m['total_commission'] + m['total_tax']:,} 元", f"滑價約 {m['total_slippage_est']:,.0f}")

        notes = [f"T+1 開盤成交，嚴格無未來函數"]
        if m["open_shares"] > 0:
            notes.append(f"期末持有 {m['open_shares']:,} 股（未實現 {m['unrealized_pnl']:+,.0f} 元）")
        if bt_result.skipped_limit_up or bt_result.skipped_limit_down:
            notes.append(f"漲停跳過 {bt_result.skipped_limit_up} 次 / 跌停順延 {bt_result.skipped_limit_down} 次")
        st.caption(" · ".join(notes))

        st.plotly_chart(_build_equity_figure(bt_result), width="stretch", config=PLOTLY_CONFIG)

        st.markdown('<div class="section-eyebrow" style="margin-top:0.8rem;">已平倉交易明細</div>', unsafe_allow_html=True)
        if bt_result.trades.empty:
            st.caption("此期間尚無已平倉交易（長線核心續抱模式可展開下方逐筆委託明細查看分批買進紀錄）。")
        else:
            tr_disp = bt_result.trades.rename(
                columns={
                    "entry_date": "進場日",
                    "exit_date": "出場日",
                    "shares": "股數",
                    "avg_entry_price": "均買價",
                    "exit_price": "賣出價",
                    "buy_fee": "買費",
                    "sell_fee": "賣費",
                    "tax": "證交稅",
                    "net_pnl": "淨損益",
                    "net_pnl_pct": "報酬(%)",
                    "hold_days": "持有日",
                    "exit_reason": "出場原因",
                }
            )
            st.dataframe(tr_disp, width="stretch", hide_index=True)

        with st.expander(f"逐筆委託成交明細（{len(bt_result.executions)} 筆）", expanded=False):
            if bt_result.executions.empty:
                st.caption("尚無成交紀錄。")
            else:
                ex_disp = bt_result.executions.rename(
                    columns={
                        "trade_date": "成交日",
                        "action": "方向",
                        "price": "成交價",
                        "shares": "股數",
                        "fee": "手續費",
                        "tax": "證交稅",
                        "reason": "原因",
                    }
                )
                st.dataframe(ex_disp, width="stretch", hide_index=True)

    with tab_fund:
        if sec_type == "etf":
            st.caption("ETF 無單月營收申報資料；以下為最新官方快照與近期配息摘要。")
            if snap_row:
                c1, c2, c3 = st.columns(3)
                c1.metric("最新收盤", f"{float(snap_row['close']):.2f}" if pd.notna(snap_row.get("close")) else "N/A")
                c2.metric("外資買賣超", f"{int(round(float(snap_row['foreign_net'])/1000)):,} 張" if pd.notna(snap_row.get("foreign_net")) else "N/A")
                c3.metric("投信買賣超", f"{int(round(float(snap_row['trust_net'])/1000)):,} 張" if pd.notna(snap_row.get("trust_net")) else "N/A")
        else:
            with st.expander("月營收惡化警示門檻", expanded=False):
                rc1, rc2 = st.columns(2)
                with rc1:
                    st.slider("連續 YoY 負成長警示月數", 2, 6, 3, 1, key="cfg_rev_consec")
                with rc2:
                    st.slider("單月 YoY 驟降警示門檻（%）", -50, -5, -20, 5, key="cfg_rev_drop")

            if rev_df.empty:
                st.caption("目前尚無此標的之歷史月營收快取。")
                if st.button("載入歷史月營收", key=f"load_rev_btn_{stock_id}"):
                    with st.spinner(f"載入 {stock_id} 歷史月營收..."):
                        fetch_stock_monthly_revenue(stock_id, db_path=DEFAULT_DB_PATH, years=3, force_refresh=True)
                    st.rerun()
            else:
                st.plotly_chart(_build_monthly_revenue_figure(rev_df, drop_threshold=rev_drop_pct), width="stretch", config=PLOTLY_CONFIG)
                rev_disp = rev_df.sort_values("year_month", ascending=False).head(12).copy()
                rev_disp["營收(億元)"] = (pd.to_numeric(rev_disp["revenue"], errors="coerce") / 1e8).round(2)
                show_rev = rev_disp[["year_month", "營收(億元)", "mom_pct", "yoy_pct", "cum_yoy_pct"]].rename(
                    columns={
                        "year_month": "年月",
                        "mom_pct": "月增 MoM(%)",
                        "yoy_pct": "年增 YoY(%)",
                        "cum_yoy_pct": "累計年增(%)",
                    }
                )
                st.dataframe(show_rev, width="stretch", hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="台股雙策略決策助手",
        layout="wide",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_db(DEFAULT_DB_PATH)
    _init_session_state()
    _render_sidebar()

    selected_page = st.radio(
        "主導覽",
        options=ALL_PAGES,
        horizontal=True,
        label_visibility="collapsed",
        key="top_nav_radio",
    )
    if selected_page and selected_page != st.session_state["active_page"]:
        st.session_state["active_page"] = selected_page

    st.divider()

    if st.session_state["active_page"] == PAGE_PORTFOLIO:
        _render_portfolio_page()
    elif st.session_state["active_page"] == PAGE_SCREENER:
        _render_screener_page()
    else:
        _render_diagnosis_page()


if __name__ == "__main__":
    main()
