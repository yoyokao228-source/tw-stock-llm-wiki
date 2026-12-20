"""
src/paper_trader.py
三個月前瞻實盤模擬交易帳本（2026-12-21 ~ 2027-03-21，初始本金 NT$1,000,000）
特色：
1. 嚴格無未來函數：收盤後/盤前產生目標權重與委託單，下一個真實交易日「開盤價 (Open)」成交。
2. 真實台股交易成本：券商手續費 0.1425% × 6 折（最低 NT$20）＋ 賣出證交稅 0.3%。
3. 多週期共識 + 純做多三重優化（市場廣度現金降倉 + 換倉保留緩衝 + 14日 ATR 逆波動權重）。
4. 同步追蹤 0050.TW 買進持有與 10 檔等權重基準，並輸出帳面稅後淨利率與立即平倉實拿淨利率。
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import OUTPUTS_DIR, SUPPLY_CHAIN_TARGETS, TW_TZ, ensure_project_dirs
from src.feature_extractor import _fetch_yahoo_chart_requests, fetch_ohlcv_history

CHALLENGE_START_DATE = "2026-12-21"
CHALLENGE_END_DATE = "2027-03-21"
INITIAL_CAPITAL_NTD = 1_000_000
REBALANCE_INTERVAL_TRADING_DAYS = 5
BROKER_FEE_RATE = 0.001425
BROKER_DISCOUNT = 0.6
MIN_BROKER_FEE = 20
SELL_TAX_RATE = 0.003

LEDGER_JSON_PATH = OUTPUTS_DIR / "paper_trading_ledger.json"
LEDGER_REPORT_PATH = OUTPUTS_DIR / "paper_trading_report.md"
LATEST_PRED_PATH = OUTPUTS_DIR / "latest_predictions.json"


def calc_tw_fee(gross_ntd: float, discount: float = BROKER_DISCOUNT) -> int:
    """台股券商手續費（預設 6 折、最低 NT$20）"""
    if gross_ntd <= 0:
        return 0
    return max(MIN_BROKER_FEE, int(round(float(gross_ntd) * BROKER_FEE_RATE * float(discount))))


def calc_tw_sell_tax(gross_ntd: float) -> int:
    """台股一般上市櫃股票賣出證券交易稅 0.3%（無條件捨去至整數元）"""
    if gross_ntd <= 0:
        return 0
    return int(math.floor(float(gross_ntd) * SELL_TAX_RATE))


def _compute_atr_pct_from_df(df: pd.DataFrame, period: int = 14) -> float:
    if df is None or df.empty or not {"High", "Low", "Close"}.issubset(df.columns):
        return 3.0
    close = df["Close"].astype(float)
    prev_c = close.shift(1)
    tr = pd.concat(
        [
            (df["High"].astype(float) - df["Low"].astype(float)).abs(),
            (df["High"].astype(float) - prev_c).abs(),
            (df["Low"].astype(float) - prev_c).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(period, min_periods=1).mean().iloc[-1]
    last_c = float(close.iloc[-1])
    if last_c <= 0 or math.isnan(atr):
        return 3.0
    return float(np.clip(atr / last_c * 100.0, 1.5, 10.0))


def build_target_allocation(
    predictions: List[Dict[str, Any]],
    current_holdings: Dict[str, Any],
    atr_map: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """依據多週期共識（5日+兩週10日）與純做多三重優化建構目標權重"""
    scored: List[Dict[str, Any]] = []
    for p in predictions:
        tk = str(p["ticker"])
        cname = str(p.get("company_name", SUPPLY_CHAIN_TARGETS.get(tk).company_name if tk in SUPPLY_CHAIN_TARGETS else tk))
        hp = p.get("horizon_predictions", {}) or {}
        h5 = hp.get("5d", {}) or {}
        h10 = hp.get("10d", {}) or {}

        ret_5d = float(h5.get("predicted_return_pct", p.get("predicted_return_pct", 0.0)))
        conf_5d = float(h5.get("confidence_score", p.get("confidence_score", 0.55)))
        ret_10d = float(h10.get("predicted_return_pct", ret_5d * 1.4142))
        contra = float((p.get("llm_quantized_features") or {}).get("contradiction_index", 0.30))
        b20 = float((p.get("financial_snapshot") or {}).get("tech_bias_20ma_pct", 0.0))
        last_close = float(p.get("latest_close", 0.0))

        atr_pct = float(
            (atr_map or {}).get(tk, max(1.8, abs(b20) * 0.35 + 2.2))
        )
        raw_blend = 0.60 * ret_5d + 0.40 * (ret_10d * 0.7071)
        composite_alpha = raw_blend * (1.0 - 0.50 * contra) * (0.70 + 0.30 * conf_5d)
        is_held = tk in current_holdings and int(current_holdings[tk].get("shares", 0)) > 0
        rank_score = composite_alpha + (0.45 if is_held else 0.0)

        eligible = (ret_5d > 0.25) and (ret_10d > -2.5) and (contra <= 0.65) and (composite_alpha >= 0.30)
        scored.append(
            {
                "ticker": tk,
                "company_name": cname,
                "latest_close": round(last_close, 2),
                "ret_5d_pct": round(ret_5d, 2),
                "ret_10d_pct": round(ret_10d, 2),
                "conf_5d": round(conf_5d, 2),
                "contradiction_index": round(contra, 2),
                "b20_pct": round(b20, 2),
                "atr_pct": round(atr_pct, 2),
                "composite_alpha": round(composite_alpha, 4),
                "rank_score": round(rank_score, 4),
                "is_held": is_held,
                "eligible": eligible,
            }
        )

    breadth = (
        sum(1.0 for c in scored if (c["b20_pct"] > -1.5 or c["ret_5d_pct"] > 0.5)) / max(1, len(scored))
    )
    elig_sorted = sorted([c for c in scored if c["eligible"]], key=lambda x: x["rank_score"], reverse=True)

    if breadth >= 0.50:
        regime_label = "標準進攻 (廣度 ≥ 50%)"
        max_picks = 3
        max_equity_exposure = 0.90
    elif breadth >= 0.25:
        regime_label = "震盪防禦 (廣度 25%–50%)"
        max_picks = 2
        max_equity_exposure = 0.60
    else:
        if elig_sorted and elig_sorted[0]["composite_alpha"] >= 0.80 and elig_sorted[0]["ret_10d_pct"] > 0.0:
            regime_label = "空頭精選低曝險 (廣度 < 25%)"
            max_picks = 1
            max_equity_exposure = 0.30
        else:
            regime_label = "空頭全現金保護 (廣度 < 25%)"
            max_picks = 0
            max_equity_exposure = 0.0

    selected = elig_sorted[:max_picks] if max_picks > 0 else []
    target_weights: Dict[str, float] = {}
    if selected:
        inv_vals = [1.0 / float(np.clip(c["atr_pct"], 1.5, 10.0)) for c in selected]
        inv_sum = sum(inv_vals)
        for c, iv in zip(selected, inv_vals):
            raw_w = max_equity_exposure * (iv / inv_sum)
            target_weights[c["ticker"]] = round(min(0.38, raw_w), 4)

    return {
        "breadth_pct": round(breadth * 100.0, 1),
        "regime_label": regime_label,
        "max_picks": max_picks,
        "max_equity_exposure_pct": round(max_equity_exposure * 100.0, 1),
        "target_weights": target_weights,
        "target_cash_pct": round((1.0 - sum(target_weights.values())) * 100.0, 1),
        "scored_candidates": sorted(scored, key=lambda x: x["rank_score"], reverse=True),
    }


def _new_empty_ledger() -> Dict[str, Any]:
    return {
        "challenge_name": "三個月前瞻實盤模擬挑戰 (NT$1,000,000)",
        "start_date": CHALLENGE_START_DATE,
        "end_date": CHALLENGE_END_DATE,
        "rebalance_interval_trading_days": REBALANCE_INTERVAL_TRADING_DAYS,
        "initial_capital_ntd": INITIAL_CAPITAL_NTD,
        "cost_model": {
            "broker_fee_rate": BROKER_FEE_RATE,
            "broker_discount": BROKER_DISCOUNT,
            "min_broker_fee_ntd": MIN_BROKER_FEE,
            "sell_tax_rate": SELL_TAX_RATE,
        },
        "status": "ACTIVE",
        "initialized_at": datetime.now(TW_TZ).strftime("%Y-%m-%d %H:%M:%S CST"),
        "updated_at": datetime.now(TW_TZ).strftime("%Y-%m-%d %H:%M:%S CST"),
        "latest_market_date": None,
        "last_rebalance_market_date": None,
        "trading_days_completed": 0,
        "trading_days_since_rebalance": 0,
        "cash_ntd": INITIAL_CAPITAL_NTD,
        "holdings": {},
        "holdings_market_value_ntd": 0,
        "total_nav_ntd": INITIAL_CAPITAL_NTD,
        "net_profit_ntd": 0,
        "net_profit_rate_pct": 0.0,
        "est_exit_cost_ntd": 0,
        "liquidation_nav_ntd": INITIAL_CAPITAL_NTD,
        "liquidation_net_profit_rate_pct": 0.0,
        "realized_pnl_ntd": 0,
        "unrealized_pnl_ntd": 0,
        "cumulative_fees_ntd": 0,
        "cumulative_taxes_ntd": 0,
        "benchmarks": {
            "0050": {"symbol": None, "initialized": False, "shares": 0.0, "entry_date": None, "entry_price": 0.0, "nav_ntd": INITIAL_CAPITAL_NTD, "return_pct": 0.0},
            "equal_weight_10": {"initialized": False, "entry_date": None, "positions": {}, "nav_ntd": INITIAL_CAPITAL_NTD, "return_pct": 0.0},
        },
        "risk_state": {
            "breadth_pct": 0.0,
            "regime_label": "初始化中",
            "max_picks": 0,
            "max_equity_exposure_pct": 0.0,
            "target_cash_pct": 100.0,
        },
        "pending_rebalance": None,
        "trade_history": [],
        "daily_equity_history": [
            {
                "date": "2026-12-20",
                "label": "起始基準",
                "nav_ntd": INITIAL_CAPITAL_NTD,
                "net_profit_rate_pct": 0.0,
                "cash_ntd": INITIAL_CAPITAL_NTD,
                "holdings_mv_ntd": 0,
                "bm_0050_nav_ntd": INITIAL_CAPITAL_NTD,
                "bm_0050_return_pct": 0.0,
                "bm_eqw_nav_ntd": INITIAL_CAPITAL_NTD,
                "bm_eqw_return_pct": 0.0,
            }
        ],
    }


def _fetch_live_ohlcv_bundle(end_date: Optional[str] = None) -> Tuple[Dict[str, pd.DataFrame], Tuple[str, pd.DataFrame]]:
    """抓取 10 檔台股標的與 0050.TW（備援 ^TWII）最新 OHLCV"""
    ohlcv_map: Dict[str, pd.DataFrame] = {}
    for tk in SUPPLY_CHAIN_TARGETS:
        try:
            df, _ = fetch_ohlcv_history(tk, end_date=end_date, lookback_days=120, use_cache=False)
            if not df.empty:
                ohlcv_map[tk] = df
        except Exception as exc:
            print(f"[paper_trader] 警告：無法取得 {tk} OHLCV ({exc})")

    end_dt = (
        datetime.strptime(end_date, "%Y-%m-%d").replace(tzinfo=TW_TZ)
        if end_date
        else datetime.now(TW_TZ)
    )
    start_dt = end_dt - timedelta(days=120)
    bm_sym = "0050.TW"
    bm_df = _fetch_yahoo_chart_requests("0050.TW", start_dt, end_dt)
    if bm_df.empty:
        bm_sym = "^TWII"
        bm_df = _fetch_yahoo_chart_requests("^TWII", start_dt, end_dt)
    return ohlcv_map, (bm_sym, bm_df)


def _row_on_date(df: Optional[pd.DataFrame], date_str: str) -> Optional[pd.Series]:
    if df is None or df.empty:
        return None
    ts = pd.Timestamp(date_str)
    if ts in df.index:
        row = df.loc[ts]
        return row.iloc[-1] if isinstance(row, pd.DataFrame) else row
    sub = df[df.index <= ts]
    if sub.empty:
        return None
    return sub.iloc[-1]


def _all_market_dates(ohlcv_map: Dict[str, pd.DataFrame]) -> List[str]:
    ds: set[str] = set()
    for df in ohlcv_map.values():
        if df is not None and not df.empty:
            for d in df.index:
                ds.add(pd.Timestamp(d).strftime("%Y-%m-%d"))
    return sorted(ds)


def _build_estimated_order_sheet(
    alloc: Dict[str, Any],
    ledger: Dict[str, Any],
    pred_map: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    nav = float(ledger["total_nav_ntd"])
    holdings = ledger["holdings"]
    cand_map = {c["ticker"]: c for c in alloc["scored_candidates"]}
    target_w = alloc["target_weights"]
    all_tks = sorted(set(holdings.keys()) | set(target_w.keys()))
    orders: List[Dict[str, Any]] = []

    for tk in all_tks:
        c = cand_map.get(tk, {})
        p = pred_map.get(tk, {})
        ref_px = float(c.get("latest_close") or p.get("latest_close") or holdings.get(tk, {}).get("last_price") or 0.0)
        if ref_px <= 0:
            continue
        cur_shares = int(holdings.get(tk, {}).get("shares", 0))
        tw = float(target_w.get(tk, 0.0))
        tgt_budget = nav * tw
        tgt_shares = int(math.floor(tgt_budget / ref_px)) if tw > 0 else 0
        delta = tgt_shares - cur_shares
        cname = str(c.get("company_name") or holdings.get(tk, {}).get("company_name") or tk)

        if tw == 0.0 and cur_shares > 0:
            action = "SELL"
            est_sh = cur_shares
            reason = "未達本週進場條件或降倉保護，全數平倉"
        elif delta > 0 and (abs(delta * ref_px) >= nav * 0.05 or cur_shares == 0):
            action = "BUY"
            est_sh = delta
            reason = f"5日 {c.get('ret_5d_pct', 0):+.2f}% / 兩週 {c.get('ret_10d_pct', 0):+.2f}% / 矛盾度 {c.get('contradiction_index', 0):.2f} / 逆ATR權重 {tw*100:.1f}%"
        elif delta < 0 and abs(delta * ref_px) >= nav * 0.05:
            action = "SELL"
            est_sh = abs(delta)
            reason = f"調整權重至 {tw*100:.1f}%"
        elif cur_shares > 0:
            action = "HOLD"
            est_sh = cur_shares
            reason = f"續抱（維持權重 {tw*100:.1f}%，省換倉稅）"
        else:
            continue

        gross = int(round(est_sh * ref_px))
        est_fee = calc_tw_fee(gross) if action in ("BUY", "SELL") else 0
        est_tax = calc_tw_sell_tax(gross) if action == "SELL" else 0
        orders.append(
            {
                "ticker": tk,
                "company_name": cname,
                "action": action,
                "est_shares": est_sh,
                "ref_close_price": round(ref_px, 2),
                "est_gross_ntd": gross,
                "est_fee_ntd": est_fee,
                "est_tax_ntd": est_tax,
                "target_weight_pct": round(tw * 100.0, 1),
                "ret_5d_pct": c.get("ret_5d_pct", 0.0),
                "ret_10d_pct": c.get("ret_10d_pct", 0.0),
                "reason": reason,
            }
        )
    # SELL 排前，BUY 排中，HOLD 排後
    rank_act = {"SELL": 0, "BUY": 1, "HOLD": 2}
    orders.sort(key=lambda x: (rank_act.get(x["action"], 9), -x["target_weight_pct"], x["ticker"]))
    return orders


def _render_report_md(ledger: Dict[str, Any]) -> str:
    holdings_rows = []
    for tk, h in sorted(ledger["holdings"].items()):
        sh = int(h["shares"])
        if sh <= 0:
            continue
        mv = int(round(sh * float(h["last_price"])))
        upnl = int(round(mv - float(h["cost_basis_ntd"])))
        upct = (upnl / float(h["cost_basis_ntd"]) * 100.0) if h["cost_basis_ntd"] > 0 else 0.0
        holdings_rows.append(
            f"| {tk} {h['company_name']} | {sh:,} 股 | {h['avg_cost']:.2f} | {h['last_price']:.2f} | "
            f"NT${mv:,} | NT${upnl:+,} ({upct:+.2f}%) |"
        )
    h_table = (
        "\n".join(holdings_rows)
        if holdings_rows
        else "| （目前尚無已成交持股，待下一個交易日開盤成交） | - | - | - | - | - |"
    )

    pending = ledger.get("pending_rebalance")
    p_rows = []
    if pending:
        for o in pending.get("orders", []):
            p_rows.append(
                f"| **{o['action']}** | {o['ticker']} {o['company_name']} | {o['est_shares']:,} 股 | "
                f"{o['ref_close_price']:.2f} | NT${o['est_gross_ntd']:,} | NT${o['est_fee_ntd']:,} | "
                f"NT${o['est_tax_ntd']:,} | {o['target_weight_pct']:.1f}% | {o['reason']} |"
            )
    p_table = (
        "\n".join(p_rows)
        if p_rows
        else "| （目前無待執行委託單） | - | - | - | - | - | - | - | - |"
    )

    bm50 = ledger["benchmarks"]["0050"]
    bmeq = ledger["benchmarks"]["equal_weight_10"]
    t_rows = []
    for t in ledger.get("trade_history", [])[-20:]:
        t_rows.append(
            f"| {t['date']} | **{t['action']}** | {t['ticker']} {t['company_name']} | {t['shares']:,} | "
            f"{t['price']:.2f} | NT${t['gross_ntd']:,} | NT${t['fee_ntd']:,} | NT${t['tax_ntd']:,} | "
            f"NT${t['realized_pnl_ntd']:+,} |"
        )
    t_table = (
        "\n".join(t_rows)
        if t_rows
        else "| （尚無已交割交易紀錄） | - | - | - | - | - | - | - | - |"
    )

    return f"""# 三個月前瞻實盤模擬投資組合報表（{ledger['start_date']} ~ {ledger['end_date']}）

- **狀態**：`{ledger['status']}` ｜ **更新時間**：`{ledger['updated_at']}` ｜ **最新行情日**：`{ledger['latest_market_date'] or '尚未開盤'}`
- **初始本金**：`NT${ledger['initial_capital_ntd']:,}` ｜ **目前總淨值**：`NT${ledger['total_nav_ntd']:,}`（現金 `NT${ledger['cash_ntd']:,}` ＋ 持股 `NT${ledger['holdings_market_value_ntd']:,}`）
- **帳面稅後淨利率**：**`{ledger['net_profit_rate_pct']:+.2f}%`**（淨損益 `NT${ledger['net_profit_ntd']:+,}`）
- **立即全數賣出實拿淨利率**：**`{ledger['liquidation_net_profit_rate_pct']:+.2f}%`**（預估出場稅費 `NT${ledger['est_exit_cost_ntd']:,}`）
- **對照基準**：`0050.TW` `{bm50['return_pct']:+.2f}%`（`NT${bm50['nav_ntd']:,}`）｜ `10檔等權重` `{bmeq['return_pct']:+.2f}%`（`NT${bmeq['nav_ntd']:,}`）
- **累計實際交易成本**：手續費 `NT${ledger['cumulative_fees_ntd']:,}` ＋ 賣出證交稅 `NT${ledger['cumulative_taxes_ntd']:,}`
- **風控狀態**：{ledger['risk_state']['regime_label']}（市場廣度 `{ledger['risk_state']['breadth_pct']:.1f}%`，目標現金 `{ledger['risk_state']['target_cash_pct']:.1f}%`）

## 1. 目前具體持股部位
| 標的 | 持股數 | 均價 | 現價 | 市值 | 未實現損益 |
| :--- | ---: | ---: | ---: | ---: | ---: |
{h_table}

## 2. 待開盤執行具體委託單（訊號基準日：{pending['signal_market_date'] if pending else '無'}）
| 動作 | 標的 | 預估股數 | 參考收盤 | 預估金額 | 預估手續費 | 預估證交稅 | 目標權重 | 選股依據 |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
{p_table}

## 3. 已成交交割對帳單（最新 20 筆）
| 成交日 | 動作 | 標的 | 股數 | 開盤成交價 | 成交金額 | 手續費 | 證交稅 | 已實現損益 |
| :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
{t_table}
"""


def update_paper_trading_ledger(
    predictions_bundle: Optional[Dict[str, Any]] = None,
    ohlcv_override: Optional[Dict[str, pd.DataFrame]] = None,
    bm_override: Optional[Tuple[str, pd.DataFrame]] = None,
    save_files: bool = True,
) -> Dict[str, Any]:
    """執行零未來洩漏的開盤撮合、收盤估值、基準比較與下一期委託單排程"""
    ensure_project_dirs()
    if LEDGER_JSON_PATH.exists() and ohlcv_override is None:
        ledger = json.loads(LEDGER_JSON_PATH.read_text(encoding="utf-8"))
    else:
        ledger = _new_empty_ledger()

    if predictions_bundle is None and LATEST_PRED_PATH.exists():
        predictions_bundle = json.loads(LATEST_PRED_PATH.read_text(encoding="utf-8"))

    if ohlcv_override is not None:
        ohlcv_map = ohlcv_override
        bm_sym, bm_df = bm_override if bm_override is not None else ("0050.TW", pd.DataFrame())
    else:
        ohlcv_map, (bm_sym, bm_df) = _fetch_live_ohlcv_bundle()

    all_dates = _all_market_dates(ohlcv_map)
    if not all_dates:
        ledger["updated_at"] = datetime.now(TW_TZ).strftime("%Y-%m-%d %H:%M:%S CST")
        if save_files:
            LEDGER_JSON_PATH.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            LEDGER_REPORT_PATH.write_text(_render_report_md(ledger), encoding="utf-8")
        return ledger

    latest_mkt_date = all_dates[-1]
    ledger["latest_market_date"] = latest_mkt_date

    # Step A: 若有待執行委託單，且已出現嚴格晚於 signal_market_date 且 >= start_date 的真實開盤日，則以該日 Open 撮合
    pending = ledger.get("pending_rebalance")
    if ledger["status"] == "ACTIVE" and pending is not None:
        sig_date = str(pending.get("signal_market_date", ""))
        cand_exec_dates = [d for d in all_dates if d > sig_date and d >= ledger["start_date"]]
        if cand_exec_dates:
            exec_date = cand_exec_dates[0]

            # 初始化對照基準（以首個實際進場交易日開盤價買入並扣買進手續費）
            bm50 = ledger["benchmarks"]["0050"]
            if not bm50.get("initialized") and not bm_df.empty:
                bm_row = _row_on_date(bm_df, exec_date)
                if bm_row is not None and float(bm_row["Open"]) > 0:
                    entry_px = float(bm_row["Open"])
                    fee = calc_tw_fee(INITIAL_CAPITAL_NTD)
                    bm50.update(
                        {
                            "symbol": bm_sym,
                            "initialized": True,
                            "shares": round((INITIAL_CAPITAL_NTD - fee) / entry_px, 6),
                            "entry_date": exec_date,
                            "entry_price": round(entry_px, 2),
                            "entry_fee_ntd": fee,
                        }
                    )

            bmeq = ledger["benchmarks"]["equal_weight_10"]
            if not bmeq.get("initialized"):
                avail_eq = {}
                for tk in SUPPLY_CHAIN_TARGETS:
                    r = _row_on_date(ohlcv_map.get(tk), exec_date)
                    if r is not None and float(r["Open"]) > 0:
                        avail_eq[tk] = float(r["Open"])
                if avail_eq:
                    per_alloc = INITIAL_CAPITAL_NTD / float(len(avail_eq))
                    pos_map = {}
                    for tk, op in avail_eq.items():
                        fee = calc_tw_fee(per_alloc)
                        pos_map[tk] = {
                            "shares": round((per_alloc - fee) / op, 6),
                            "entry_price": round(op, 2),
                        }
                    bmeq.update({"initialized": True, "entry_date": exec_date, "positions": pos_map})

            # 以 exec_date 開盤價計算當前 NAV 並換算整數股目標
            holdings = ledger["holdings"]
            open_prices: Dict[str, float] = {}
            nav_at_open = float(ledger["cash_ntd"])
            for tk in set(holdings.keys()) | set(pending.get("target_weights", {}).keys()) | set(SUPPLY_CHAIN_TARGETS.keys()):
                r = _row_on_date(ohlcv_map.get(tk), exec_date)
                if r is not None and float(r["Open"]) > 0:
                    open_prices[tk] = float(r["Open"])
                elif tk in holdings:
                    open_prices[tk] = float(holdings[tk]["last_price"])

            for tk, h in holdings.items():
                nav_at_open += int(h["shares"]) * open_prices.get(tk, float(h["last_price"]))

            target_w = pending.get("target_weights", {})
            order_reasons = {o["ticker"]: o.get("reason", "模型再平衡") for o in pending.get("orders", [])}
            all_tks = sorted(set(holdings.keys()) | set(target_w.keys()))

            sells: List[Tuple[str, int, float, str]] = []
            buys: List[Tuple[str, int, float, str]] = []
            for tk in all_tks:
                op = open_prices.get(tk, 0.0)
                if op <= 0:
                    continue
                cur_sh = int(holdings.get(tk, {}).get("shares", 0))
                tw = float(target_w.get(tk, 0.0))
                tgt_sh = int(math.floor((nav_at_open * tw) / op)) if tw > 0 else 0
                delta = tgt_sh - cur_sh
                if tw == 0.0 and cur_sh > 0:
                    sells.append((tk, cur_sh, op, order_reasons.get(tk, "平倉出場")))
                elif delta < 0 and abs(delta * op) >= nav_at_open * 0.05:
                    sells.append((tk, abs(delta), op, order_reasons.get(tk, "減碼再平衡")))
                elif delta > 0 and (abs(delta * op) >= nav_at_open * 0.05 or cur_sh == 0):
                    buys.append((tk, delta, op, order_reasons.get(tk, "開盤建倉")))

            # 先執行賣出釋放現金
            for tk, sh_sell, op, reason in sells:
                h = holdings.get(tk)
                if not h or sh_sell <= 0:
                    continue
                sh_sell = min(sh_sell, int(h["shares"]))
                gross = int(round(sh_sell * op))
                fee = calc_tw_fee(gross)
                tax = calc_tw_sell_tax(gross)
                net_in = gross - fee - tax
                cost_part = float(h["avg_cost"]) * sh_sell
                rpnl = int(round(net_in - cost_part))

                ledger["cash_ntd"] = int(round(ledger["cash_ntd"] + net_in))
                ledger["realized_pnl_ntd"] = int(round(ledger["realized_pnl_ntd"] + rpnl))
                ledger["cumulative_fees_ntd"] = int(ledger["cumulative_fees_ntd"] + fee)
                ledger["cumulative_taxes_ntd"] = int(ledger["cumulative_taxes_ntd"] + tax)

                rem_sh = int(h["shares"]) - sh_sell
                if rem_sh <= 0:
                    holdings.pop(tk, None)
                else:
                    h["shares"] = rem_sh
                    h["cost_basis_ntd"] = round(float(h["avg_cost"]) * rem_sh, 2)
                    h["last_price"] = round(op, 2)

                cname = h["company_name"] if h else (SUPPLY_CHAIN_TARGETS[tk].company_name if tk in SUPPLY_CHAIN_TARGETS else tk)
                ledger["trade_history"].append(
                    {
                        "date": exec_date,
                        "ticker": tk,
                        "company_name": cname,
                        "action": "SELL",
                        "shares": sh_sell,
                        "price": round(op, 2),
                        "gross_ntd": gross,
                        "fee_ntd": fee,
                        "tax_ntd": tax,
                        "net_cash_delta_ntd": net_in,
                        "realized_pnl_ntd": rpnl,
                        "reason": reason,
                    }
                )

            # 再執行買進（嚴防現金變負）
            for tk, sh_buy, op, reason in buys:
                max_afford = int(
                    math.floor(max(0.0, float(ledger["cash_ntd"]) - MIN_BROKER_FEE) / (op * (1.0 + BROKER_FEE_RATE * BROKER_DISCOUNT)))
                )
                sh_buy = min(sh_buy, max_afford)
                if sh_buy <= 0:
                    continue
                gross = int(round(sh_buy * op))
                fee = calc_tw_fee(gross)
                total_cost = gross + fee
                if total_cost > ledger["cash_ntd"]:
                    sh_buy -= 1
                    if sh_buy <= 0:
                        continue
                    gross = int(round(sh_buy * op))
                    fee = calc_tw_fee(gross)
                    total_cost = gross + fee

                ledger["cash_ntd"] = int(round(ledger["cash_ntd"] - total_cost))
                ledger["cumulative_fees_ntd"] = int(ledger["cumulative_fees_ntd"] + fee)

                cname = SUPPLY_CHAIN_TARGETS[tk].company_name if tk in SUPPLY_CHAIN_TARGETS else tk
                if tk in holdings:
                    old_sh = int(holdings[tk]["shares"])
                    old_cost = float(holdings[tk]["cost_basis_ntd"])
                    new_sh = old_sh + sh_buy
                    new_cost = old_cost + total_cost
                    holdings[tk]["shares"] = new_sh
                    holdings[tk]["cost_basis_ntd"] = round(new_cost, 2)
                    holdings[tk]["avg_cost"] = round(new_cost / new_sh, 2)
                    holdings[tk]["last_price"] = round(op, 2)
                else:
                    holdings[tk] = {
                        "ticker": tk,
                        "company_name": cname,
                        "shares": sh_buy,
                        "avg_cost": round(total_cost / sh_buy, 2),
                        "cost_basis_ntd": round(float(total_cost), 2),
                        "entry_date": exec_date,
                        "last_price": round(op, 2),
                    }

                ledger["trade_history"].append(
                    {
                        "date": exec_date,
                        "ticker": tk,
                        "company_name": cname,
                        "action": "BUY",
                        "shares": sh_buy,
                        "price": round(op, 2),
                        "gross_ntd": gross,
                        "fee_ntd": fee,
                        "tax_ntd": 0,
                        "net_cash_delta_ntd": -total_cost,
                        "realized_pnl_ntd": 0,
                        "reason": reason,
                    }
                )

            ledger["pending_rebalance"] = None
            ledger["last_rebalance_market_date"] = exec_date

    # Step B: 以最新收盤價 (Close) 進行每日市值重估與淨利率計算
    mv_total = 0
    unrealized_total = 0
    exit_cost_total = 0
    for tk, h in ledger["holdings"].items():
        r = _row_on_date(ohlcv_map.get(tk), latest_mkt_date)
        close_px = float(r["Close"]) if (r is not None and float(r["Close"]) > 0) else float(h["last_price"])
        h["last_price"] = round(close_px, 2)
        pos_mv = int(round(int(h["shares"]) * close_px))
        h["market_value_ntd"] = pos_mv
        h["unrealized_pnl_ntd"] = int(round(pos_mv - float(h["cost_basis_ntd"])))
        h["unrealized_pnl_pct"] = round(
            (h["unrealized_pnl_ntd"] / float(h["cost_basis_ntd"]) * 100.0) if float(h["cost_basis_ntd"]) > 0 else 0.0, 2
        )
        mv_total += pos_mv
        unrealized_total += h["unrealized_pnl_ntd"]
        exit_cost_total += calc_tw_fee(pos_mv) + calc_tw_sell_tax(pos_mv)

    total_nav = int(round(int(ledger["cash_ntd"]) + mv_total))
    net_profit = total_nav - INITIAL_CAPITAL_NTD
    net_profit_rate = round(net_profit / float(INITIAL_CAPITAL_NTD) * 100.0, 2)
    liq_nav = total_nav - exit_cost_total
    liq_rate = round((liq_nav - INITIAL_CAPITAL_NTD) / float(INITIAL_CAPITAL_NTD) * 100.0, 2)

    ledger["holdings_market_value_ntd"] = mv_total
    ledger["total_nav_ntd"] = total_nav
    ledger["net_profit_ntd"] = net_profit
    ledger["net_profit_rate_pct"] = net_profit_rate
    ledger["est_exit_cost_ntd"] = exit_cost_total
    ledger["liquidation_nav_ntd"] = liq_nav
    ledger["liquidation_net_profit_rate_pct"] = liq_rate
    ledger["unrealized_pnl_ntd"] = unrealized_total

    # 更新基準報酬率
    bm50 = ledger["benchmarks"]["0050"]
    if bm50.get("initialized") and not bm_df.empty:
        br = _row_on_date(bm_df, latest_mkt_date)
        if br is not None and float(br["Close"]) > 0:
            bm_nav = int(round(float(bm50["shares"]) * float(br["Close"])))
            bm50["nav_ntd"] = bm_nav
            bm50["return_pct"] = round((bm_nav / float(INITIAL_CAPITAL_NTD) - 1.0) * 100.0, 2)

    bmeq = ledger["benchmarks"]["equal_weight_10"]
    if bmeq.get("initialized"):
        eq_nav = 0.0
        for tk, pos in bmeq.get("positions", {}).items():
            rr = _row_on_date(ohlcv_map.get(tk), latest_mkt_date)
            px = float(rr["Close"]) if (rr is not None and float(rr["Close"]) > 0) else float(pos["entry_price"])
            eq_nav += float(pos["shares"]) * px
        bmeq["nav_ntd"] = int(round(eq_nav))
        bmeq["return_pct"] = round((eq_nav / float(INITIAL_CAPITAL_NTD) - 1.0) * 100.0, 2)

    # 記錄交易日數與每日淨值曲線（僅記錄 >= start_date 的真實交易日）
    challenge_dates = [d for d in all_dates if d >= ledger["start_date"]]
    ledger["trading_days_completed"] = len(challenge_dates)
    if ledger.get("last_rebalance_market_date"):
        elapsed = sum(1 for d in challenge_dates if d > ledger["last_rebalance_market_date"])
    else:
        elapsed = 0
    ledger["trading_days_since_rebalance"] = elapsed

    if latest_mkt_date >= ledger["start_date"]:
        snap = {
            "date": latest_mkt_date,
            "label": latest_mkt_date[5:],
            "nav_ntd": total_nav,
            "net_profit_rate_pct": net_profit_rate,
            "cash_ntd": int(ledger["cash_ntd"]),
            "holdings_mv_ntd": mv_total,
            "bm_0050_nav_ntd": bm50["nav_ntd"],
            "bm_0050_return_pct": bm50["return_pct"],
            "bm_eqw_nav_ntd": bmeq["nav_ntd"],
            "bm_eqw_return_pct": bmeq["return_pct"],
        }
        hist = ledger["daily_equity_history"]
        existing_idx = next((i for i, e in enumerate(hist) if e["date"] == latest_mkt_date), None)
        if existing_idx is not None:
            hist[existing_idx] = snap
        else:
            hist.append(snap)
            hist.sort(key=lambda x: x["date"])

    if latest_mkt_date >= ledger["end_date"]:
        ledger["status"] = "COMPLETED"
        ledger["completed_at"] = datetime.now(TW_TZ).strftime("%Y-%m-%d %H:%M:%S CST")

    # Step C: 判斷是否排入下一期開盤具體委託單
    if (
        ledger["status"] == "ACTIVE"
        and ledger.get("pending_rebalance") is None
        and predictions_bundle
        and predictions_bundle.get("predictions")
    ):
        need_rebalance = (
            ledger.get("last_rebalance_market_date") is None
            or ledger["trading_days_since_rebalance"] >= REBALANCE_INTERVAL_TRADING_DAYS
        )
        if need_rebalance:
            preds = predictions_bundle["predictions"]
            atr_map = {tk: _compute_atr_pct_from_df(df) for tk, df in ohlcv_map.items()}
            alloc = build_target_allocation(preds, ledger["holdings"], atr_map=atr_map)
            pred_map = {str(p["ticker"]): p for p in preds}
            orders = _build_estimated_order_sheet(alloc, ledger, pred_map)

            ledger["risk_state"] = {
                "breadth_pct": alloc["breadth_pct"],
                "regime_label": alloc["regime_label"],
                "max_picks": alloc["max_picks"],
                "max_equity_exposure_pct": alloc["max_equity_exposure_pct"],
                "target_cash_pct": alloc["target_cash_pct"],
            }
            ledger["pending_rebalance"] = {
                "signal_base_date": predictions_bundle.get("base_date", latest_mkt_date),
                "signal_market_date": latest_mkt_date,
                "execute_on": "下一個台股交易日開盤價 (Open)",
                "target_weights": alloc["target_weights"],
                "orders": orders,
            }

    ledger["updated_at"] = datetime.now(TW_TZ).strftime("%Y-%m-%d %H:%M:%S CST")
    if save_files:
        LEDGER_JSON_PATH.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        LEDGER_REPORT_PATH.write_text(_render_report_md(ledger), encoding="utf-8")
    return ledger


if __name__ == "__main__":
    out = update_paper_trading_ledger()
    print(
        f"[Paper Trader] status={out['status']} | market={out['latest_market_date']} | "
        f"NAV=NT${out['total_nav_ntd']:,} ({out['net_profit_rate_pct']:+.2f}%) | "
        f"cash=NT${out['cash_ntd']:,} | pending={len((out.get('pending_rebalance') or {}).get('orders', []))} orders"
    )
