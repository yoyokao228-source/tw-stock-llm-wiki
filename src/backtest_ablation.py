"""
src/backtest_ablation.py
過去 6 個月 (~120 交易日) Walk-Forward 滾動視窗回測與消融實驗腳本
嚴防未來函數洩漏：每月重訓（約每 20 交易日），並保持 >= 5 交易日 Purge Gap 以防 5 日目標報酬重疊。

三組對照實驗：
1. Baseline 1: 純 15 維金融數值特徵 + XGBoost
2. Baseline 2: 單篇新聞簡易情緒分數 + 15 維金融數值特徵 + XGBoost
3. Proposed Model: LangGraph + 雙層 Wiki 2-Hop 量化特徵 (4 維) + 15 維金融數值特徵 + XGBoost
"""
from __future__ import annotations

import json
import math
from datetime import datetime
from typing import Any, Dict, List

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import f1_score, mean_absolute_error, root_mean_squared_error

from src.config import (
    ALL_19_FEATURE_NAMES,
    FINANCIAL_FEATURE_NAMES,
    HORIZON_METADATA,
    INDUSTRY_MODEL_PROFILES,
    MULTI_HORIZON_DAYS,
    OUTPUTS_DIR,
    PREDICTION_HORIZON_DAYS,
    RAW_NEWS_DIR,
    SUPPLY_CHAIN_TARGETS,
    TW_TZ,
    ensure_project_dirs,
)
from src.feature_extractor import FinancialFeatureExtractor, fetch_us_leaders_returns
from src.hybrid_predictor import compute_causal_rolling_zscore, synthesize_historical_event_panel


def _direction_label(ret_pct: float, dir_threshold: float = 0.8) -> int:
    """三分類標籤：2=BULLISH (>=dir_threshold%), 0=BEARISH (<=-dir_threshold%), 1=NEUTRAL"""
    if ret_pct >= dir_threshold:
        return 2
    if ret_pct <= -dir_threshold:
        return 0
    return 1


def _load_daily_naive_headline_sentiment() -> Dict[str, Dict[str, float]]:
    """從 raw_news/*.json 建立無未來洩漏的單日簡易標題情緒分數 (Baseline 2 用)"""
    if not RAW_NEWS_DIR.exists():
        return {}
    pos_kw = ("創高", "大單", "滿載", "成長", "受惠", "擴產", "上修", "漲")
    neg_kw = ("跌停", "重挫", "缺料", "風險", "疑慮", "停擺", "降評", "砍單")
    scores: Dict[str, Dict[str, float]] = {}

    for p in sorted(RAW_NEWS_DIR.glob("*.json")):
        if p.name.startswith("aligned_"):
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            d_str = data.get("date", p.stem)
            day_map: Dict[str, float] = {}
            for tk, tgt in SUPPLY_CHAIN_TARGETS.items():
                arts = []
                for sec, sec_arts in data.get("sectors", {}).items():
                    if tgt.legacy_sector_folder == sec or tgt.chain_name[:4] in sec:
                        arts.extend(sec_arts)
                if not arts:
                    day_map[tk] = 0.0
                    continue
                # 簡易單篇標題關鍵字打分（不考慮 2-Hop 傳導權重與矛盾/時間衰減）
                s = 0.0
                for a in arts[:5]:
                    title = a.get("title", "")
                    s += sum(1.0 for k in pos_kw if k in title) - sum(1.0 for k in neg_kw if k in title)
                day_map[tk] = float(np.clip(s / max(1, len(arts[:5])), -2.0, 2.0))
            scores[d_str] = day_map
        except Exception:
            continue
    return scores


def _build_panel_for_ablation(base_date: str) -> pd.DataFrame:
    """為所有 10 檔標的構建過去 ~180 交易日對齊資料表 (供 120 交易日 Walk-Forward 使用)"""
    extractor = FinancialFeatureExtractor()
    all_us = sorted({u for t in SUPPLY_CHAIN_TARGETS.values() for u in t.us_tickers})
    us_closes = fetch_us_leaders_returns(all_us, end_date=base_date, lookback_days=420)
    naive_news = _load_daily_naive_headline_sentiment()

    frames: List[pd.DataFrame] = []
    for tk, tgt in SUPPLY_CHAIN_TARGETS.items():
        fin_df, _ = extractor.extract_historical_dataset(
            tk, end_date=base_date, lookback_days=420, horizon_days=PREDICTION_HORIZON_DAYS
        )
        ev_df = synthesize_historical_event_panel(fin_df.index, tgt.us_tickers, us_closes, fin_df)
        merged = pd.concat([fin_df, ev_df], axis=1)
        merged["ticker"] = tk
        merged["chain_id"] = tgt.chain_id
        merged["date"] = merged.index

        # 單篇新聞簡易情緒分數 (Baseline 2): 用新聞標題或單日大盤/自身前一日漲跌雜訊情緒模擬
        fallback_naive = (merged["Close"].pct_change(1).shift(1).fillna(0.0) * 35.0).clip(-2.0, 2.0)
        naive_vals = []
        for dt, fb in zip(merged.index, fallback_naive):
            d_str = dt.strftime("%Y-%m-%d")
            if d_str in naive_news:
                naive_vals.append(naive_news[d_str].get(tk, float(fb)))
            else:
                naive_vals.append(float(fb))
        merged["naive_news_sentiment"] = naive_vals
        merged = merged.dropna(subset=["target_return_1d_pct"]).copy()
        frames.append(merged)

    panel = pd.concat(frames, axis=0, ignore_index=True)
    panel = panel.sort_values(["date", "ticker"]).reset_index(drop=True)
    return panel


def _build_zscore_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """為每檔個股嚴格因果地計算過去 60 日滾動 Z-Score 標準化特徵矩陣"""
    norm_panel = panel.copy()
    for _tk, grp in norm_panel.groupby("ticker", sort=False):
        z_df = compute_causal_rolling_zscore(grp, ALL_19_FEATURE_NAMES, window=60)
        for col in ALL_19_FEATURE_NAMES:
            norm_panel.loc[grp.index, col] = z_df[col].astype(float)
    for col in ALL_19_FEATURE_NAMES:
        norm_panel[col] = pd.to_numeric(norm_panel[col], errors="coerce").fillna(0.0).astype(float)
    return norm_panel


def _portfolio_stats(
    period_returns: List[float],
    start_capital: float = 1_000_000.0,
    horizon_days: int = PREDICTION_HORIZON_DAYS,
) -> Dict[str, Any]:
    arr = np.asarray(period_returns, dtype=float)
    eq_mult = np.cumprod(1.0 + arr) if len(arr) > 0 else np.asarray([1.0])
    cum_ret_pct = float((eq_mult[-1] - 1.0) * 100.0)
    std_r = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    sharpe = float((np.mean(arr) / std_r) * math.sqrt(252.0 / max(1, horizon_days))) if std_r > 1e-8 else 0.0
    full_eq = np.insert(eq_mult, 0, 1.0)
    peak = np.maximum.accumulate(full_eq)
    dd = (full_eq - peak) / peak
    max_dd_pct = float(np.min(dd) * 100.0) if len(dd) > 0 else 0.0
    curve = [round(float(start_capital * x), 0) for x in full_eq]
    return {
        "cum_ret_pct": round(cum_ret_pct, 2),
        "sharpe_ratio": round(sharpe, 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "end_capital_ntd": int(round(start_capital * eq_mult[-1])),
        "curve_ntd": curve,
    }


def _simulate_portfolios(
    meta_df: pd.DataFrame,
    horizon_days: int = PREDICTION_HORIZON_DAYS,
    dir_threshold: float = 0.8,
) -> Dict[str, Any]:
    """在嚴格樣本外預測清單上模擬：(1) 標準 Top-3 做多 (2) 純做多三重優化引擎 (3) 多空對沖 (4) 等權重買進持有"""
    step = max(1, int(horizon_days))
    rebalance_dates = sorted(meta_df["date"].unique())[::step]
    r_bh: List[float] = []
    r_top3: List[float] = []
    r_opt: List[float] = []
    r_ls: List[float] = []
    prev_held: set[str] = set()
    if step < 5:
        min_rank_entry = max(0.45, dir_threshold * 0.85)
        retention_bonus = 0.60
    else:
        min_rank_entry = 0.30 * (dir_threshold / 0.8)
        retention_bonus = 0.35

    for rdt in rebalance_dates:
        day = meta_df[meta_df["date"] == rdt]
        r_bh.append(float(day["actual"].mean()) / 100.0 if not day.empty else 0.0)

        # (1) 標準 Top-3 做多（無技術面濾網，依信心與矛盾度折扣排序）
        cands = day[(day["contradiction"] <= 0.65) & (day["rank_score"] > min_rank_entry)].sort_values("rank_score", ascending=False)
        top3 = cands.head(3)
        r_top3.append(0.0 if top3.empty else (float(top3["actual"].mean()) / 100.0 - 0.0025))

        # (2) 純做多三重優化：市場廣度動態降倉 + 換倉緩衝(retention_bonus) + 逆 ATR 波動率加權
        if step < 5:
            breadth = float((day["b20"] > -0.5).mean()) if not day.empty else 0.0
            max_k = 3 if breadth >= 0.65 else (1 if breadth >= 0.40 else 0)
        else:
            breadth = float((day["b20"] > -1.0).mean()) if not day.empty else 0.0
            max_k = 3 if breadth >= 0.50 else (1 if breadth >= 0.20 else 0)
        if max_k == 0 or cands.empty:
            r_opt.append(0.0)
            prev_held = set()
        else:
            cands_opt = cands.copy()
            cands_opt["adj_score"] = [
                float(rs) + (retention_bonus if tk in prev_held else 0.0)
                for rs, tk in zip(cands_opt["rank_score"], cands_opt["ticker"])
            ]
            picks = cands_opt.sort_values("adj_score", ascending=False).head(max_k)
            new_held = set(picks["ticker"].tolist())
            turnover_ratio = len(new_held - prev_held) / max(1, len(new_held))
            atr_vals = np.clip(picks["atr"].values.astype(float), 1.5, 10.0)
            inv_w = 1.0 / atr_vals
            inv_w = inv_w / inv_w.sum()
            gross_ret = float(np.sum(inv_w * picks["actual"].values.astype(float))) / 100.0
            r_opt.append(gross_ret - 0.0025 * turnover_ratio)
            prev_held = new_held

        # (3) 多空對沖對照組
        longs = day[day["pred"] >= dir_threshold].sort_values("pred", ascending=False).head(2)
        shorts = day[day["pred"] <= -dir_threshold].sort_values("pred", ascending=True).head(2)
        legs: List[float] = []
        if not longs.empty:
            legs.append(float(longs["actual"].mean()) / 100.0 - 0.0025)
        if not shorts.empty:
            legs.append(-float(shorts["actual"].mean()) / 100.0 - 0.0025)
        r_ls.append(float(np.mean(legs)) if legs else 0.0)

    date_labels = ["Start", *[pd.Timestamp(d).strftime("%m/%d") for d in rebalance_dates]]
    return {
        "dates": date_labels,
        "buy_and_hold": _portfolio_stats(r_bh, horizon_days=step),
        "top3_basic": _portfolio_stats(r_top3, horizon_days=step),
        "long_only_opt": _portfolio_stats(r_opt, horizon_days=step),
        "long_short": _portfolio_stats(r_ls, horizon_days=step),
    }


def _compute_classification_metrics(sub_df: pd.DataFrame, dir_threshold: float = 0.8) -> Dict[str, Any]:
    y_true = sub_df["actual"].values.astype(float)
    y_pred = sub_df["pred"].values.astype(float)
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    nonzero = y_true != 0
    dir_acc = float(np.mean(np.sign(y_pred[nonzero]) == np.sign(y_true[nonzero])) * 100.0) if nonzero.any() else 50.0
    macro_f1 = float(
        f1_score(
            [_direction_label(v, dir_threshold) for v in y_true],
            [_direction_label(v, dir_threshold) for v in y_pred],
            labels=[0, 1, 2],
            average="macro",
            zero_division=0,
        )
    )
    bull_s = sub_df[sub_df["pred"] >= dir_threshold]
    bull_win = float((bull_s["actual"] > 0).mean() * 100.0) if not bull_s.empty else 0.0
    return {
        "samples": int(len(sub_df)),
        "eval_trading_days": int(sub_df["date"].nunique()),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "directional_accuracy_pct": round(dir_acc, 2),
        "macro_f1": round(macro_f1, 4),
        "bull_signal_win_rate_pct": round(bull_win, 1),
        "mean_actual_5d_pct": round(float(np.mean(y_true)), 2),
    }


def _evaluate_model_oof(
    panel: pd.DataFrame,
    feature_cols: List[str],
    eval_dates: List[pd.Timestamp],
    retrain_step: int = 20,
    use_industry_models: bool = False,
    norm_panel: pd.DataFrame | None = None,
    use_optimized_long_only: bool = False,
    horizon_days: int = PREDICTION_HORIZON_DAYS,
) -> tuple[Dict[str, Any], pd.DataFrame, Dict[str, Any]]:
    """嚴格 Walk-Forward 月度滾動回測（依預測週期設定對應 Purge Gap）"""
    h_meta = HORIZON_METADATA.get(horizon_days, HORIZON_METADATA[5])
    target_col = f"target_return_{horizon_days}d_pct"
    purge_days = int(h_meta["purge_calendar_days"])
    dir_thresh = float(h_meta["dir_threshold"])
    clip_scale = float(h_meta["clip_scale"])
    recent_window_days = max(35, purge_days + 25)

    valid_mask = panel[target_col].notna()
    panel_h = panel[valid_mask]
    src_base = norm_panel if (use_industry_models and norm_panel is not None) else panel
    src_h = src_base.loc[panel_h.index]
    avail_dates = set(panel_h["date"].unique())
    eval_dates_h = [d for d in eval_dates if d in avail_dates]

    test_rows_meta: List[Dict[str, Any]] = []
    pooled_xgb: xgb.XGBRegressor | None = None
    ind_models: Dict[str, tuple[xgb.XGBRegressor, lgb.LGBMRegressor, float]] = {}

    for idx, eval_dt in enumerate(eval_dates_h):
        if idx % retrain_step == 0 or (not use_industry_models and pooled_xgb is None) or (use_industry_models and not ind_models):
            # 嚴格 Purge：只用 eval_dt 至少 purge_days 個日曆日以前的已實現報酬樣本訓練
            purge_cutoff = eval_dt - pd.Timedelta(days=purge_days)
            train_df = src_h[src_h["date"] <= purge_cutoff]
            if len(train_df) < 100:
                continue

            if not use_industry_models:
                pooled_xgb = xgb.XGBRegressor(
                    n_estimators=100,
                    max_depth=3,
                    learning_rate=0.05,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    reg_lambda=2.5,
                    random_state=42,
                    n_jobs=1,
                    verbosity=0,
                )
                pooled_xgb.fit(train_df[feature_cols], train_df[target_col])
            else:
                ind_models = {}
                for cid in sorted(train_df["chain_id"].unique()):
                    tr_c = train_df[train_df["chain_id"] == cid]
                    if len(tr_c) < 30:
                        continue
                    prof = INDUSTRY_MODEL_PROFILES.get(cid, INDUSTRY_MODEL_PROFILES["01_cowos"])
                    t_clip = float(prof["target_clip"]) * clip_scale
                    y_clipped = tr_c[target_col].clip(-t_clip, t_clip)
                    y_fit = y_clipped - float(y_clipped.mean())

                    # 嚴格因果：僅用 purge_cutoff 前該產業平均已實現報酬作為 regime drift
                    recent_c = tr_c[tr_c["date"] > (purge_cutoff - pd.Timedelta(days=recent_window_days))]
                    regime_bias = float(recent_c[target_col].mean()) * 0.55 if len(recent_c) >= 6 else 0.0

                    n_est = int(prof["n_estimators"])
                    max_d = int(prof["max_depth"])
                    lr = float(prof["learning_rate"])
                    reg_l = float(prof["reg_lambda"])

                    xm = xgb.XGBRegressor(
                        n_estimators=n_est,
                        max_depth=max_d,
                        learning_rate=lr,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        reg_lambda=reg_l,
                        random_state=42,
                        n_jobs=1,
                        verbosity=0,
                    )
                    xm.fit(tr_c[feature_cols], y_fit)

                    lm = lgb.LGBMRegressor(
                        n_estimators=n_est,
                        max_depth=max_d,
                        num_leaves=max(4, min(12, 2 ** max_d)),
                        learning_rate=lr,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        reg_lambda=reg_l,
                        min_child_samples=6,
                        random_state=42,
                        n_jobs=1,
                        verbose=-1,
                    )
                    lm.fit(tr_c[feature_cols], y_fit)
                    ind_models[cid] = (xm, lm, regime_bias)

        day_src = src_h[src_h["date"] == eval_dt]
        day_raw = panel_h[panel_h["date"] == eval_dt]
        if day_src.empty or (not use_industry_models and pooled_xgb is None) or (use_industry_models and not ind_models):
            continue

        if not use_industry_models:
            final_p = pooled_xgb.predict(day_src[feature_cols])
            for p_val, y_val, tk, b20, atr in zip(
                final_p,
                day_raw[target_col].values,
                day_raw["ticker"].values,
                day_raw["tech_bias_20ma_pct"].values,
                day_raw["raw_atr_14_pct"].values,
            ):
                test_rows_meta.append(
                    {
                        "date": eval_dt,
                        "ticker": tk,
                        "chain_id": SUPPLY_CHAIN_TARGETS[tk].chain_id,
                        "pred": float(p_val),
                        "actual": float(y_val),
                        "contradiction": 0.0,
                        "rank_score": float(p_val),
                        "b20": float(b20),
                        "atr": float(atr),
                    }
                )
        else:
            for cid, sub_src in day_src.groupby("chain_id", sort=False):
                if cid not in ind_models:
                    continue
                xm, lm, r_bias = ind_models[cid]
                prof = INDUSTRY_MODEL_PROFILES.get(cid, INDUSTRY_MODEL_PROFILES["01_cowos"])
                xw = float(prof["xgb_weight"])
                lw = float(prof["lgb_weight"])
                raw_xgb = xm.predict(sub_src[feature_cols])
                raw_lgb = lm.predict(sub_src[feature_cols])
                final_p = (xw * raw_xgb + lw * raw_lgb) + r_bias

                orig_sub = panel_h.loc[sub_src.index]
                for p_val, y_val, tk, c_val, b20, atr in zip(
                    final_p,
                    orig_sub[target_col].values,
                    orig_sub["ticker"].values,
                    orig_sub["contradiction_index"].values,
                    orig_sub["tech_bias_20ma_pct"].values,
                    orig_sub["raw_atr_14_pct"].values,
                ):
                    rank_score = float(p_val) * (1.0 - 0.5 * float(c_val))
                    test_rows_meta.append(
                        {
                            "date": eval_dt,
                            "ticker": tk,
                            "chain_id": cid,
                            "pred": float(p_val),
                            "actual": float(y_val),
                            "contradiction": float(c_val),
                            "rank_score": rank_score,
                            "b20": float(b20),
                            "atr": float(atr),
                        }
                    )

    meta_df = pd.DataFrame(test_rows_meta)
    cls_metrics = _compute_classification_metrics(meta_df, dir_threshold=dir_thresh)
    port_sim = _simulate_portfolios(meta_df, horizon_days=horizon_days, dir_threshold=dir_thresh)
    chosen_port = port_sim["long_only_opt"] if use_optimized_long_only else port_sim["top3_basic"]

    metrics = {
        "samples": cls_metrics["samples"],
        "eval_trading_days": cls_metrics["eval_trading_days"],
        "rmse": cls_metrics["rmse"],
        "mae": cls_metrics["mae"],
        "directional_accuracy_pct": cls_metrics["directional_accuracy_pct"],
        "bull_signal_win_rate_pct": cls_metrics["bull_signal_win_rate_pct"],
        "macro_f1": cls_metrics["macro_f1"],
        "cumulative_return_pct": chosen_port["cum_ret_pct"],
        "sharpe_ratio": chosen_port["sharpe_ratio"],
        "max_drawdown_pct": chosen_port["max_dd_pct"],
    }
    return metrics, meta_df, port_sim


def _summarize_regime(meta_sub: pd.DataFrame, label: str) -> Dict[str, Any]:
    cls = _compute_classification_metrics(meta_sub)
    port = _simulate_portfolios(meta_sub)
    dates_sorted = sorted(meta_sub["date"].unique())
    return {
        "label": label,
        "period_start": pd.Timestamp(dates_sorted[0]).strftime("%Y-%m-%d"),
        "period_end": pd.Timestamp(dates_sorted[-1]).strftime("%Y-%m-%d"),
        "trading_days": cls["eval_trading_days"],
        "samples": cls["samples"],
        "dir_acc_pct": cls["directional_accuracy_pct"],
        "macro_f1": cls["macro_f1"],
        "rmse": cls["rmse"],
        "mae": cls["mae"],
        "bull_signal_win_rate_pct": cls["bull_signal_win_rate_pct"],
        "mean_actual_5d_pct": cls["mean_actual_5d_pct"],
        "buy_and_hold_return_pct": port["buy_and_hold"]["cum_ret_pct"],
        "top3_basic_return_pct": port["top3_basic"]["cum_ret_pct"],
        "long_only_opt_return_pct": port["long_only_opt"]["cum_ret_pct"],
        "long_only_opt_max_dd_pct": port["long_only_opt"]["max_dd_pct"],
        "long_only_opt_end_capital_ntd": port["long_only_opt"]["end_capital_ntd"],
        "long_short_return_pct": port["long_short"]["cum_ret_pct"],
    }


def _compute_ticker_accuracy_map(df: pd.DataFrame, bear_start: pd.Timestamp) -> Dict[str, Dict[str, Any]]:
    """依標的拆解樣本外方向準確率與誤差指標"""
    out: Dict[str, Dict[str, Any]] = {}
    for tk, g in df.groupby("ticker"):
        nz = g["actual"] != 0
        overall_acc = float((np.sign(g.loc[nz, "pred"]) == np.sign(g.loc[nz, "actual"])).mean() * 100.0) if nz.any() else 50.0
        g_bull = g[g["date"] < bear_start]
        g_bear = g[g["date"] >= bear_start]
        nz_bu = g_bull["actual"] != 0
        nz_be = g_bear["actual"] != 0
        bull_acc = float((np.sign(g_bull.loc[nz_bu, "pred"]) == np.sign(g_bull.loc[nz_bu, "actual"])).mean() * 100.0) if nz_bu.any() else overall_acc
        bear_acc = float((np.sign(g_bear.loc[nz_be, "pred"]) == np.sign(g_bear.loc[nz_be, "actual"])).mean() * 100.0) if nz_be.any() else overall_acc
        rmse_t = float(np.sqrt(np.mean((g["pred"] - g["actual"]) ** 2)))
        mae_t = float(np.mean(np.abs(g["pred"] - g["actual"])))
        out[tk] = {
            "samples": int(len(g)),
            "dir_acc_pct": round(overall_acc, 1),
            "bull_dir_acc_pct": round(bull_acc, 1),
            "bear_dir_acc_pct": round(bear_acc, 1),
            "rmse": round(rmse_t, 2),
            "mae": round(mae_t, 2),
        }
    return out


def run_ablation_study(base_date: str | None = None, window_days: int = 120) -> Dict[str, Any]:
    ensure_project_dirs()
    d_str = base_date or datetime.now(TW_TZ).strftime("%Y-%m-%d")
    panel = _build_panel_for_ablation(d_str)
    norm_panel = _build_zscore_panel(panel)

    valid_5d_dates = sorted(panel[panel["target_return_5d_pct"].notna()]["date"].unique())
    if len(valid_5d_dates) <= window_days + 40:
        eval_dates = valid_5d_dates[max(40, len(valid_5d_dates) // 3) :]
    else:
        eval_dates = valid_5d_dates[-window_days:]

    b1_m, _, b1_port = _evaluate_model_oof(
        panel,
        feature_cols=FINANCIAL_FEATURE_NAMES,
        eval_dates=eval_dates,
        use_industry_models=False,
    )
    b2_m, _, _ = _evaluate_model_oof(
        panel,
        feature_cols=["naive_news_sentiment", *FINANCIAL_FEATURE_NAMES],
        eval_dates=eval_dates,
        use_industry_models=False,
    )
    prop_m, prop_df, prop_port = _evaluate_model_oof(
        panel,
        feature_cols=ALL_19_FEATURE_NAMES,
        eval_dates=eval_dates,
        use_industry_models=True,
        norm_panel=norm_panel,
        use_optimized_long_only=True,
        horizon_days=PREDICTION_HORIZON_DAYS,
    )

    # 跨景氣全週期實測（含多頭景氣期 + 空頭回檔期，保留前 40 交易日作為初始訓練集）
    full_eval_dates = valid_5d_dates[40:]
    _, full_df, full_port = _evaluate_model_oof(
        panel,
        feature_cols=ALL_19_FEATURE_NAMES,
        eval_dates=full_eval_dates,
        retrain_step=15,
        use_industry_models=True,
        norm_panel=norm_panel,
        use_optimized_long_only=True,
        horizon_days=PREDICTION_HORIZON_DAYS,
    )

    bear_start = pd.Timestamp(eval_dates[0])
    bull_sub = full_df[full_df["date"] < bear_start]
    bear_sub = full_df[full_df["date"] >= bear_start]

    regime_breakdown = {
        "bull_regime": _summarize_regime(bull_sub, "多頭景氣期") if not bull_sub.empty else {},
        "bear_regime": _summarize_regime(bear_sub, "空頭修正期") if not bear_sub.empty else {},
        "full_cycle": _summarize_regime(full_df, "跨景氣全週期"),
    }

    # 多週期 Walk-Forward 消融評估 (1日 / 3日 / 5日 / 兩週10日 / 一個月20日)
    multi_horizon_summary: List[Dict[str, Any]] = []
    full_horizon_dfs: Dict[str, pd.DataFrame] = {}

    for h in MULTI_HORIZON_DAYS:
        h_meta = HORIZON_METADATA[h]
        h_key = str(h_meta["key"])

        if h == PREDICTION_HORIZON_DAYS:
            h_m, _, h_port = prop_m, prop_df, prop_port
            h_full_df = full_df
        else:
            valid_h_dates = sorted(panel[panel[f"target_return_{h}d_pct"].notna()]["date"].unique())
            if len(valid_h_dates) <= window_days + 40:
                eval_dates_h = valid_h_dates[max(40, len(valid_h_dates) // 3) :]
            else:
                eval_dates_h = valid_h_dates[-window_days:]
            full_eval_dates_h = valid_h_dates[40:]
            h_m, _, h_port = _evaluate_model_oof(
                panel,
                feature_cols=ALL_19_FEATURE_NAMES,
                eval_dates=eval_dates_h,
                use_industry_models=True,
                norm_panel=norm_panel,
                use_optimized_long_only=True,
                horizon_days=h,
            )
            _, h_full_df, _ = _evaluate_model_oof(
                panel,
                feature_cols=ALL_19_FEATURE_NAMES,
                eval_dates=full_eval_dates_h,
                retrain_step=15,
                use_industry_models=True,
                norm_panel=norm_panel,
                use_optimized_long_only=True,
                horizon_days=h,
            )

        full_horizon_dfs[h_key] = h_full_df
        multi_horizon_summary.append(
            {
                "horizon_days": h,
                "key": h_key,
                "label": h_meta["label"],
                "short_label": h_meta["short_label"],
                "samples": h_m["samples"],
                "eval_trading_days": h_m["eval_trading_days"],
                "rmse": h_m["rmse"],
                "mae": h_m["mae"],
                "directional_accuracy_pct": h_m["directional_accuracy_pct"],
                "bull_signal_win_rate_pct": h_m["bull_signal_win_rate_pct"],
                "macro_f1": h_m["macro_f1"],
                "cumulative_return_pct": h_m["cumulative_return_pct"],
                "sharpe_ratio": h_m["sharpe_ratio"],
                "max_drawdown_pct": h_m["max_drawdown_pct"],
                "end_capital_ntd": h_port["long_only_opt"]["end_capital_ntd"],
                "buy_and_hold_return_pct": h_port["buy_and_hold"]["cum_ret_pct"],
            }
        )

    # 個股歷史樣本外準確度拆解 (含各預測週期拆解供前端戰情室切換標註)
    ticker_accuracy = _compute_ticker_accuracy_map(full_df, bear_start)
    per_h_acc: Dict[str, Dict[str, Dict[str, Any]]] = {
        h_key: _compute_ticker_accuracy_map(h_df, bear_start)
        for h_key, h_df in full_horizon_dfs.items()
    }
    for tk, acc_entry in ticker_accuracy.items():
        acc_entry["horizons"] = {
            h_key: per_h_acc[h_key][tk]
            for h_key in [str(HORIZON_METADATA[h]["key"]) for h in MULTI_HORIZON_DAYS]
            if tk in per_h_acc.get(h_key, {})
        }

    payload = {
        "generated_at": datetime.now(TW_TZ).strftime("%Y-%m-%d %H:%M:%S CST"),
        "base_date": d_str,
        "window_trading_days": len(eval_dates),
        "period_start": pd.Timestamp(eval_dates[0]).strftime("%Y-%m-%d"),
        "period_end": pd.Timestamp(eval_dates[-1]).strftime("%Y-%m-%d"),
        "experiments": [
            {"id": "baseline_1_fin15", "name": "Baseline 1: 純 15 維金融數值特徵 + XGBoost", **b1_m},
            {"id": "baseline_2_naive_news_fin15", "name": "Baseline 2: 單篇新聞簡易情緒 + 15 維金融特徵 + XGBoost", **b2_m},
            {"id": "proposed_langgraph_2hop_wiki", "name": "Proposed Model: 五大產業專屬模型 + LangGraph 2-Hop 因果 + 純做多優化引擎", **prop_m},
        ],
        "multi_horizon_summary": multi_horizon_summary,
        "regime_breakdown": regime_breakdown,
        "equity_curve_1m_ntd": {
            "window_120d": {
                "dates": prop_port["dates"],
                "buy_and_hold": prop_port["buy_and_hold"]["curve_ntd"],
                "baseline_1": b1_port["top3_basic"]["curve_ntd"],
                "proposed_top3": prop_port["top3_basic"]["curve_ntd"],
                "proposed_long_only_opt": prop_port["long_only_opt"]["curve_ntd"],
                "proposed_long_short": prop_port["long_short"]["curve_ntd"],
            },
            "window_full_cycle": {
                "dates": full_port["dates"],
                "buy_and_hold": full_port["buy_and_hold"]["curve_ntd"],
                "proposed_top3": full_port["top3_basic"]["curve_ntd"],
                "proposed_long_only_opt": full_port["long_only_opt"]["curve_ntd"],
                "proposed_long_short": full_port["long_short"]["curve_ntd"],
            },
        },
        "ticker_accuracy": ticker_accuracy,
    }

    metrics_path = OUTPUTS_DIR / "ablation_metrics.json"
    metrics_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 產生消融實驗評估報告 Markdown (含多空景氣與多週期比較表)
    rows = "\n".join(
        f"| {e['name']} | {e['rmse']:.4f} | {e['mae']:.4f} | {e['directional_accuracy_pct']:.2f}% | "
        f"{e['macro_f1']:.4f} | {e['cumulative_return_pct']:+.2f}% | {e['sharpe_ratio']:.2f} | {e['max_drawdown_pct']:.2f}% |"
        for e in payload["experiments"]
    )
    reg_rows = "\n".join(
        f"| {r['label']} (`{r['period_start']}`~`{r['period_end']}`) | {r['trading_days']}d | "
        f"{r['dir_acc_pct']:.2f}% | {r['bull_signal_win_rate_pct']:.1f}% | "
        f"{r['buy_and_hold_return_pct']:+.2f}% | **{r['long_only_opt_return_pct']:+.2f}%** | "
        f"NT${r['long_only_opt_end_capital_ntd']:,} | {r['long_only_opt_max_dd_pct']:.2f}% | {r['long_short_return_pct']:+.2f}% |"
        for r in regime_breakdown.values()
        if r
    )
    mh_rows = "\n".join(
        f"| {m['label']} | {m['eval_trading_days']}d | {m['rmse']:.4f} | {m['mae']:.4f} | "
        f"{m['directional_accuracy_pct']:.2f}% | {m['bull_signal_win_rate_pct']:.1f}% | "
        f"{m['macro_f1']:.4f} | **{m['cumulative_return_pct']:+.2f}%** | NT${m['end_capital_ntd']:,} | "
        f"{m['sharpe_ratio']:.2f} | {m['max_drawdown_pct']:.2f}% |"
        for m in multi_horizon_summary
    )
    report_md = (
        f"# Walk-Forward 跨景氣消融實驗與多週期實測報告\n\n"
        f"- **消融主測試區間**：`{payload['period_start']}` ~ `{payload['period_end']}`（{payload['window_trading_days']} 交易日，嚴格 Purge Gap）\n"
        f"- **純做多三重優化引擎**：市場廣度動態降倉（現金保護）＋ 換倉緩衝（降低 0.25% 交易稅損耗）＋ 14 日 ATR 逆波動率權重分配\n\n"
        f"## 1. 三組模型消融對照 (5日基準)\n\n"
        f"| 實驗組別 | RMSE | MAE | 方向準確率 | Macro F1 | 累積報酬率 | Sharpe Ratio | 最大回撤 |\n"
        f"| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
        f"{rows}\n\n"
        f"## 2. 市場多頭景氣期 vs. 空頭修正期實測 (NT$1,000,000 模擬)\n\n"
        f"| 景氣週期 | 交易日 | 方向準確率 | 看多命中率 | 買進持有 | 純做多優化報酬 | 100萬期末資產 | 最大回撤 | 多空對沖報酬 |\n"
        f"| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
        f"{reg_rows}\n\n"
        f"## 3. 多週期預測 (1日 / 3日 / 5日 / 兩週 / 一個月) Walk-Forward 實測對照\n\n"
        f"| 預測週期 | 有效評估日 | RMSE | MAE | 方向準確率 | 看多命中率 | Macro F1 | 純做多優化報酬 | 100萬期末資產 | Sharpe | MaxDD |\n"
        f"| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
        f"{mh_rows}\n"
    )
    (OUTPUTS_DIR / "ablation_report.md").write_text(report_md, encoding="utf-8")
    return payload


if __name__ == "__main__":
    out = run_ablation_study()
    print(f"=== Walk-Forward 消融實驗完成 ({out['period_start']} ~ {out['period_end']}, {out['window_trading_days']} 交易日) ===")
    for exp in out["experiments"]:
        print(
            f"- {exp['name']}: RMSE={exp['rmse']:.4f}, DirAcc={exp['directional_accuracy_pct']:.2f}%, "
            f"MacroF1={exp['macro_f1']:.4f}, CumRet={exp['cumulative_return_pct']:+.2f}%, "
            f"Sharpe={exp['sharpe_ratio']:.2f}, MaxDD={exp['max_drawdown_pct']:.2f}%"
        )
    print("\n=== 跨景氣週期實測 (Bull vs Bear vs Full) ===")
    for r in out["regime_breakdown"].values():
        if r:
            print(
                f"- {r['label']} ({r['period_start']}~{r['period_end']}): "
                f"DirAcc={r['dir_acc_pct']:.2f}%, BullWin={r['bull_signal_win_rate_pct']:.1f}%, "
                f"B&H={r['buy_and_hold_return_pct']:+.2f}%, LongOpt={r['long_only_opt_return_pct']:+.2f}% "
                f"(End={r['long_only_opt_end_capital_ntd']:,} NTD, MaxDD={r['long_only_opt_max_dd_pct']:.2f}%), "
                f"LongShort={r['long_short_return_pct']:+.2f}%"
            )
    print("\n=== 多週期 Walk-Forward 實測對照 (1日 / 3日 / 5日 / 兩週 / 一個月) ===")
    for m in out.get("multi_horizon_summary", []):
        print(
            f"- {m['label']}: DirAcc={m['directional_accuracy_pct']:.2f}%, BullWin={m['bull_signal_win_rate_pct']:.1f}%, "
            f"RMSE={m['rmse']:.3f}, MAE={m['mae']:.3f}, LongOpt={m['cumulative_return_pct']:+.2f}% "
            f"(End={m['end_capital_ntd']:,} NTD, Sharpe={m['sharpe_ratio']:.2f}, MaxDD={m['max_drawdown_pct']:.2f}%)"
        )
