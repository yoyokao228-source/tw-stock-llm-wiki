"""
src/hybrid_predictor.py
XGBoost / LightGBM 混合預測模型 + SHAP 可解釋性報告生成器
整合 4 維時間衰減事件量化特徵 + 15 維三維度金融特徵（共 19 維），
預測未來 N=5 個交易日累積報酬率、方向、信心分數，並輸出標準 Schema JSON 與深度推理報告。
"""
from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from src.config import (
    ALL_19_FEATURE_NAMES,
    FINANCIAL_FEATURE_NAMES,
    HORIZON_METADATA,
    INDUSTRY_MODEL_PROFILES,
    MULTI_HORIZON_DAYS,
    OUTPUTS_DIR,
    PREDICTION_HORIZON_DAYS,
    SUPPLY_CHAIN_TARGETS,
    TW_TZ,
    ensure_project_dirs,
)
from src.feature_extractor import FinancialFeatureExtractor, fetch_us_leaders_returns

FEATURE_LABELS_ZH: Dict[str, str] = {
    "event_impact_score": "跨市場事件衝擊強度",
    "supply_chain_weight": "供應鏈傳導權重",
    "contradiction_index": "多空敘事矛盾度",
    "decay_horizon_days": "事件影響衰減週期",
    "fund_rev_yoy_pct": "月營收年增率 YoY (%)",
    "fund_rev_mom_pct": "月營收月增率 MoM (%)",
    "fund_rev_growth_streak": "營收連增月數",
    "fund_valuation_percentile": "估值歷史分位數",
    "chip_foreign_net_vol_ratio": "外資買賣超佔量比",
    "chip_trust_net_vol_ratio": "投信買賣超佔量比",
    "chip_dealer_net_vol_ratio": "自營商買賣超佔量比",
    "chip_foreign_streak_days": "外資連買賣天數",
    "chip_institutional_alignment": "三大法人同向指標",
    "tech_bias_5ma_pct": "5MA 乖離率 (%)",
    "tech_bias_20ma_pct": "20MA 乖離率 (%)",
    "tech_bias_60ma_pct": "60MA 乖離率 (%)",
    "tech_rsi_14": "14日 RSI 強弱指標",
    "tech_macd_hist_slope": "MACD 柱狀體斜率",
    "tech_vol_ratio_and_atr_pct": "量比×14日ATR複合動能",
}


def apply_time_decay(event_features: Dict[str, Any], delta_days: float = 0.0) -> Dict[str, float]:
    """依據 specs 2.4 時間衰減公式 w(t) = exp(-Δt / τ) 計算有效事件特徵"""
    raw_impact = float(event_features.get("event_impact_score", 0.0))
    weight = float(np.clip(float(event_features.get("supply_chain_weight", 0.5)), 0.0, 1.0))
    contra = float(np.clip(float(event_features.get("contradiction_index", 0.3)), 0.0, 1.0))
    tau = int(np.clip(int(round(float(event_features.get("decay_horizon_days", 7)))), 1, 30))

    decay_w = math.exp(-max(0.0, delta_days) / float(tau))
    # 有效衝擊強調整合傳導權重、時間衰減與高矛盾折減，維持在 [-5, +5]
    decayed_impact = raw_impact * decay_w
    return {
        "event_impact_score": round(float(np.clip(decayed_impact, -5.0, 5.0)), 4),
        "supply_chain_weight": round(weight, 4),
        "contradiction_index": round(contra, 4),
        "decay_horizon_days": float(tau),
    }


def compute_horizon_decay_factor(tau: float, horizon_days: int) -> float:
    """計算事件在未來 H 個交易日視窗內的平均時間衰減存活權重 (1/H) * Σ exp(-t/τ)"""
    h = max(1, int(horizon_days))
    t_scale = max(1.0, float(tau))
    return float(sum(math.exp(-float(t) / t_scale) for t in range(h)) / float(h))


def compute_causal_rolling_zscore(
    df: pd.DataFrame, feature_cols: List[str], window: int = 60
) -> pd.DataFrame:
    """嚴格因果之個股滾動 60 日 Z-Score 標準化（僅使用 <= t 期歷史資料，消除跨族群絕對水準偏差）"""
    z_df = pd.DataFrame(index=df.index)
    for col in feature_cols:
        series = pd.to_numeric(df[col], errors="coerce").astype(float)
        rm = series.rolling(window=window, min_periods=15).mean()
        rs = series.rolling(window=window, min_periods=15).std().replace(0.0, 1.0).fillna(1.0)
        z_df[col] = ((series - rm) / rs).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-3.5, 3.5)
    return z_df


def synthesize_historical_event_panel(
    trading_dates: pd.DatetimeIndex,
    us_tickers: List[str],
    us_closes: pd.DataFrame,
    stock_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    針對訓練窗口產生嚴格無未來函數洩漏的「跨市場歷史事件量化特徵面板」，
    以關聯美股前一日(shift 1) 5日異常報酬與台美籌碼分歧度作為訓練期因果代理訊號，
    讓樹模型能真實學習 4 維事件特徵與 5 日累積報酬間的非線性關係。
    """
    panel = pd.DataFrame(index=trading_dates)
    if not us_closes.empty:
        avail = [s for s in us_tickers if s in us_closes.columns]
        us_ret_5d = us_closes[avail].pct_change(5).mean(axis=1) * 100.0 if avail else pd.Series(0.0, index=trading_dates)
        # 嚴格使用前一個美股收盤 (<= 台股 08:30 CST)
        us_aligned = us_ret_5d.reindex(trading_dates).ffill().shift(1).fillna(0.0)
        us_disp = (
            us_closes[avail].pct_change(5).std(axis=1).reindex(trading_dates).ffill().shift(1).fillna(0.015)
            if len(avail) > 1
            else pd.Series(0.015, index=trading_dates)
        )
    else:
        us_aligned = stock_df["Close"].pct_change(5).shift(1).fillna(0.0) * 100.0
        us_disp = pd.Series(0.015, index=trading_dates)

    # 計算跨市場衝擊強度 [-5, 5]
    tw_ret_5d = (stock_df["Close"].pct_change(5).fillna(0.0) * 100.0).reindex(trading_dates).fillna(0.0)
    impact = (us_aligned * 0.45).clip(-5.0, 5.0)

    # 供應鏈權重：隨美股/台股連動強度動態落在 [0.45, 0.95]
    roll_corr = (
        us_aligned.rolling(30, min_periods=10).corr(tw_ret_5d).fillna(0.55).clip(0.0, 1.0)
    )
    weight = (0.45 + 0.50 * roll_corr).clip(0.1, 1.0)

    # 矛盾度：當美股方向與台股籌碼/短線動能相反時升高
    disagree = (np.sign(us_aligned) * np.sign(stock_df["chip_institutional_alignment"].reindex(trading_dates).fillna(0.0)) < 0).astype(float)
    contradiction = (0.15 + 0.35 * disagree + (us_disp * 8.0).clip(0.0, 0.45)).clip(0.0, 1.0)

    # 持續天數：強衝擊事件對應較長衰減期
    decay_days = (5.0 + impact.abs() * 3.5).round().clip(1, 30)

    panel["event_impact_score"] = impact
    panel["supply_chain_weight"] = weight
    panel["contradiction_index"] = contradiction
    panel["decay_horizon_days"] = decay_days
    return panel


class HybridStockPredictor:
    """XGBoost + LightGBM 混合預測器與 SHAP 可解釋性分析引擎"""

    def __init__(self, horizon_days: int = PREDICTION_HORIZON_DAYS) -> None:
        self.horizon_days = horizon_days
        self.extractor = FinancialFeatureExtractor()

    def _fit_hybrid_models(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        chain_id: str = "01_cowos",
    ) -> Tuple[xgb.XGBRegressor, lgb.LGBMRegressor, float, float]:
        prof = INDUSTRY_MODEL_PROFILES.get(chain_id, INDUSTRY_MODEL_PROFILES["01_cowos"])
        n_est = int(prof["n_estimators"])
        max_d = int(prof["max_depth"])
        lr = float(prof["learning_rate"])
        reg_l = float(prof["reg_lambda"])

        xgb_model = xgb.XGBRegressor(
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
        xgb_model.fit(X_train, y_train)

        lgb_model = lgb.LGBMRegressor(
            n_estimators=n_est,
            max_depth=max_d,
            num_leaves=max(4, min(12, 2 ** max_d)),
            learning_rate=lr,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=reg_l,
            min_child_samples=8,
            random_state=42,
            n_jobs=1,
            verbose=-1,
        )
        lgb_model.fit(X_train, y_train)
        return xgb_model, lgb_model, float(prof["xgb_weight"]), float(prof["lgb_weight"])

    def predict_ticker(
        self,
        ticker: str,
        base_date: str,
        event_features: Dict[str, Any],
        wiki_context: Optional[Dict[str, Any]] = None,
        fin_dataset: Optional[pd.DataFrame] = None,
        us_closes: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """針對單一台股標的執行 19 維產業專屬模型預測、SHAP 解釋與 Markdown 報告生成"""
        target = SUPPLY_CHAIN_TARGETS[ticker]
        prof = INDUSTRY_MODEL_PROFILES.get(target.chain_id, INDUSTRY_MODEL_PROFILES["01_cowos"])

        if fin_dataset is None:
            fin_dataset, meta = self.extractor.extract_historical_dataset(
                ticker, end_date=base_date, horizon_days=self.horizon_days
            )
        else:
            meta = {"latest_trade_date": str(fin_dataset.index.max().strftime("%Y-%m-%d"))}

        if us_closes is None:
            us_closes = fetch_us_leaders_returns(target.us_tickers, end_date=base_date)

        # 建立歷史 4 維事件特徵並與 15 維金融特徵合併為 19 維訓練集
        hist_event = synthesize_historical_event_panel(
            fin_dataset.index, target.us_tickers, us_closes, fin_dataset
        )
        full_df = pd.concat([hist_event, fin_dataset[FINANCIAL_FEATURE_NAMES]], axis=1)

        # 組合基準日 T 的 19 維原始輸入向量 (前 4 維為 LLM 2-Hop 因果特徵 + 時間衰減)
        decayed_ev = apply_time_decay(event_features, delta_days=0.0)
        latest_fin = {k: float(fin_dataset.iloc[-1][k]) for k in FINANCIAL_FEATURE_NAMES}
        infer_row = {**decayed_ev, **latest_fin}
        X_infer_raw = pd.DataFrame([infer_row], columns=ALL_19_FEATURE_NAMES)

        # 嚴格因果 Z-Score 標準化 (將推論列置於歷史序列末端一起計算過去 60 日均值與標準差)
        hist_raw = full_df[ALL_19_FEATURE_NAMES].copy()
        seq_raw = pd.concat([hist_raw.iloc[:-1], X_infer_raw], axis=0, ignore_index=True)
        seq_z = compute_causal_rolling_zscore(seq_raw, ALL_19_FEATURE_NAMES, window=60)
        hist_z = pd.concat([seq_z.iloc[:-1].set_axis(hist_raw.index[:-1]), seq_z.iloc[[-1]].set_axis([hist_raw.index[-1]])], axis=0)
        X_infer_z = seq_z.iloc[[-1]].reset_index(drop=True)

        # 針對多週期 (1日 / 3日 / 5日 / 兩週 10日 / 一個月 20日) 分別進行防未來洩漏訓練、預測與 SHAP 歸因
        ev_tilt_base = (
            decayed_ev["event_impact_score"]
            * decayed_ev["supply_chain_weight"]
            * (1.0 - 0.5 * decayed_ev["contradiction_index"])
            * 0.45
        )
        horizon_predictions: Dict[str, Dict[str, Any]] = {}

        for h in MULTI_HORIZON_DAYS:
            h_meta = HORIZON_METADATA[h]
            h_key = str(h_meta["key"])
            clip_scale = float(h_meta["clip_scale"])
            dir_thresh = float(h_meta["dir_threshold"])
            target_col = f"target_return_{h}d_pct"

            if target_col in fin_dataset.columns:
                target_series = fin_dataset[target_col]
            else:
                target_series = (fin_dataset["Close"].shift(-h) / fin_dataset["Close"] - 1.0) * 100.0

            # 嚴格剔除離 base_date 不足 h 個交易日的尾部資料以免 target_return 發生未來函數洩漏
            valid_mask = target_series.notna()
            valid_dates = fin_dataset.index[valid_mask]
            cutoff_idx = max(0, len(valid_dates) - h)
            train_idx = valid_dates[:cutoff_idx] if cutoff_idx >= 30 else valid_dates

            X_train = hist_z.loc[train_idx, ALL_19_FEATURE_NAMES]
            y_raw = target_series.loc[train_idx]
            t_clip = float(prof["target_clip"]) * clip_scale
            y_clipped = y_raw.clip(-t_clip, t_clip)
            y_debiased = y_clipped - float(y_clipped.mean())
            recent_regime_bias = float(y_raw.tail(20).mean()) * 0.5 if len(y_raw) >= 20 else 0.0

            xgb_model, lgb_model, xgb_w, lgb_w = self._fit_hybrid_models(
                X_train, y_debiased, chain_id=target.chain_id
            )

            raw_xgb = float(xgb_model.predict(X_infer_z)[0])
            raw_lgb = float(lgb_model.predict(X_infer_z)[0])
            ml_pred = (xgb_w * raw_xgb + lgb_w * raw_lgb) + recent_regime_bias

            # 結合時間衰減與預測窗長對事件的平方根放大因子
            decay_factor = compute_horizon_decay_factor(decayed_ev["decay_horizon_days"], h)
            ev_tilt_h = ev_tilt_base * decay_factor * math.sqrt(float(h) / 5.0)
            final_pred_h = float(np.clip(0.80 * ml_pred + 0.20 * ev_tilt_h, -18.0 * clip_scale, 18.0 * clip_scale))

            if final_pred_h >= dir_thresh:
                direction_h = "BULLISH"
            elif final_pred_h <= -dir_thresh:
                direction_h = "BEARISH"
            else:
                direction_h = "NEUTRAL"

            model_agreement = 1.0 - min(1.0, abs(raw_xgb - raw_lgb) / (6.0 * clip_scale))
            magnitude_conf = min(0.32, abs(final_pred_h) / (15.0 * clip_scale))
            contradiction_penalty = decayed_ev["contradiction_index"] * 0.18
            confidence_h = float(np.clip(0.55 + magnitude_conf + 0.12 * model_agreement - contradiction_penalty, 0.48, 0.94))

            # SHAP 可解釋性分析 (TreeExplainer on XGBRegressor)
            explainer = shap.TreeExplainer(xgb_model)
            shap_vals = explainer.shap_values(X_infer_z)
            sv = np.asarray(shap_vals).reshape(-1)
            shap_records_h = []
            for fname, val, s_val in zip(ALL_19_FEATURE_NAMES, X_infer_raw.iloc[0].values, sv):
                shap_records_h.append(
                    {
                        "feature": fname,
                        "label": FEATURE_LABELS_ZH.get(fname, fname),
                        "value": round(float(val), 4),
                        "shap_value": round(float(s_val), 4),
                        "direction": "positive" if s_val >= 0 else "negative",
                    }
                )
            shap_records_h.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
            shap_top_h = shap_records_h[:8]

            horizon_predictions[h_key] = {
                "horizon_days": h,
                "key": h_key,
                "label": h_meta["label"],
                "short_label": h_meta["short_label"],
                "predicted_return_pct": round(final_pred_h, 2),
                "predicted_direction": direction_h,
                "confidence_score": round(confidence_h, 2),
                "effective_event_decay": round(decay_factor, 4),
                "effective_event_impact": round(float(decayed_ev["event_impact_score"] * decay_factor), 2),
                "shap_top_features": shap_top_h,
            }

        # 向後相容：預設頂層欄位維持 5d 主週期
        primary_h_key = HORIZON_METADATA.get(self.horizon_days, HORIZON_METADATA[5])["key"]
        primary_res = horizon_predictions[primary_h_key]
        final_pred = float(primary_res["predicted_return_pct"])
        direction = str(primary_res["predicted_direction"])
        confidence = float(primary_res["confidence_score"])
        shap_top = list(primary_res["shap_top_features"])

        reasoning_md = self._build_reasoning_markdown(
            target=target,
            base_date=base_date,
            latest_trade_date=meta.get("latest_trade_date", base_date),
            latest_close=float(fin_dataset.iloc[-1]["Close"]),
            fin_vec=latest_fin,
            raw_vol_ratio=float(fin_dataset.iloc[-1]["raw_vol_ratio_5d"]),
            raw_atr_pct=float(fin_dataset.iloc[-1]["raw_atr_14_pct"]),
            decayed_ev=decayed_ev,
            raw_ev=event_features,
            pred_return=final_pred,
            direction=direction,
            confidence=confidence,
            shap_top=shap_top,
            wiki_context=wiki_context,
            horizon_predictions=horizon_predictions,
        )

        return {
            "ticker": target.ticker,
            "company_name": target.company_name,
            "industry_model_id": target.chain_id,
            "chain_name": target.chain_name,
            "us_leaders": target.us_leaders,
            "base_date": base_date,
            "latest_trade_date": meta.get("latest_trade_date", base_date),
            "latest_close": round(float(fin_dataset.iloc[-1]["Close"]), 2),
            "horizon_days": primary_res["horizon_days"],
            "predicted_return_pct": round(final_pred, 2),
            "predicted_direction": direction,
            "confidence_score": round(confidence, 2),
            "horizon_predictions": horizon_predictions,
            "llm_quantized_features": {
                "event_impact_score": round(float(decayed_ev["event_impact_score"]), 2),
                "supply_chain_weight": round(float(decayed_ev["supply_chain_weight"]), 2),
                "contradiction_index": round(float(decayed_ev["contradiction_index"]), 2),
                "decay_horizon_days": int(decayed_ev["decay_horizon_days"]),
            },
            "financial_snapshot": {k: round(v, 4) for k, v in latest_fin.items()},
            "shap_top_features": shap_top,
            "wiki_hop_summary": (wiki_context or {}).get("hop_summary", {}),
            "reasoning_report_md": reasoning_md,
        }

    def _build_reasoning_markdown(
        self,
        target: Any,
        base_date: str,
        latest_trade_date: str,
        latest_close: float,
        fin_vec: Dict[str, float],
        raw_vol_ratio: float,
        raw_atr_pct: float,
        decayed_ev: Dict[str, float],
        raw_ev: Dict[str, Any],
        pred_return: float,
        direction: str,
        confidence: float,
        shap_top: List[Dict[str, Any]],
        wiki_context: Optional[Dict[str, Any]],
        horizon_predictions: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> str:
        chain_summary = raw_ev.get("causal_chain_summary") or (
            f"[[{target.us_leaders[0]}]] 動態 ──► [[{target.chain_name}]] ──► [[{target.ticker}_{target.company_name}]]"
        )
        risk_note = raw_ev.get(
            "risk_note",
            "須持續追蹤美股龍頭資本支出節奏、法人籌碼延續性與短線技術面乖離修正風險。",
        )
        hop_info = (wiki_context or {}).get("hop_summary", {})
        hop1 = ", ".join(f"[[{n}]]" for n in hop_info.get("hop1_nodes", [])[:5]) or f"[[{target.chain_name}]]"
        hop2 = ", ".join(f"[[{n}]]" for n in hop_info.get("hop2_nodes", [])[:6]) or f"[[{target.us_leaders[0]}]]"

        shap_lines = "\n".join(
            f"- **{item['label']}** (`{item['value']}`): SHAP 貢獻 `{item['shap_value']:+.4f}`"
            for item in shap_top[:5]
        )

        horizon_table_md = ""
        if horizon_predictions:
            h_rows = []
            for h in MULTI_HORIZON_DAYS:
                hk = HORIZON_METADATA[h]["key"]
                hp = horizon_predictions.get(hk)
                if not hp:
                    continue
                top_driver = hp["shap_top_features"][0] if hp.get("shap_top_features") else None
                drv_str = (
                    f"{top_driver['label']} (`{top_driver['shap_value']:+.3f}`)"
                    if top_driver
                    else "-"
                )
                h_rows.append(
                    f"| {hp['label']} | `{hp['predicted_return_pct']:+.2f}%` | **{hp['predicted_direction']}** | "
                    f"{hp['confidence_score']:.0%} | {hp['effective_event_impact']:+.2f} (`×{hp['effective_event_decay']:.2f}`) | {drv_str} |"
                )
            if h_rows:
                horizon_table_md = (
                    "\n### 0. 多週期預測期限結構 (1日 / 3日 / 5日 / 兩週 / 一個月)\n"
                    "| 預測週期 | 預期報酬 | 多空方向 | 信心度 | 衰減後事件衝擊 | 首要 SHAP 驅動因子 |\n"
                    "| :--- | ---: | :---: | ---: | ---: | :--- |\n"
                    + "\n".join(h_rows)
                    + "\n"
                )

        return f"""# {target.ticker} {target.company_name} — 跨市場供應鏈多週期預測推理報告
- **預測基準日**：`{base_date}` (採用最新收盤日 `{latest_trade_date}` 股價 `{latest_close:.2f}`)
- **所屬供應鏈**：[[{target.chain_name}]] ｜ **5日核心基準預測**：`{direction}` (`{pred_return:+.2f}%` / 信心度 `{confidence:.0%}`)
{horizon_table_md}
### 1. 事件因果鏈摘要 (2-Hop Wiki 圖譜)
- **因果傳導路徑**：{chain_summary}
- **1-Hop 關聯節點**：{hop1}
- **2-Hop 擴散節點**：{hop2}
- **量化特徵**：事件衝擊 `{decayed_ev['event_impact_score']:+.2f}` ｜ 傳導權重 `{decayed_ev['supply_chain_weight']:.2f}` ｜ 矛盾度 `{decayed_ev['contradiction_index']:.2f}` ｜ 衰減常數 `{int(decayed_ev['decay_horizon_days'])} 天`

### 2. 三維度 15 維數據診斷與 SHAP 歸因
- **基本面 (4維)**：月營收 YoY `{fin_vec['fund_rev_yoy_pct']:+.2f}%`、MoM `{fin_vec['fund_rev_mom_pct']:+.2f}%`、連增月數 `{int(fin_vec['fund_rev_growth_streak'])}`、估值分位 `{fin_vec['fund_valuation_percentile']:.2f}`
- **法人籌碼 (5維)**：外資佔量比 `{fin_vec['chip_foreign_net_vol_ratio']:+.4f}`、投信佔量比 `{fin_vec['chip_trust_net_vol_ratio']:+.4f}`、自營商 `{fin_vec['chip_dealer_net_vol_ratio']:+.4f}`、外資連買賣 `{int(fin_vec['chip_foreign_streak_days'])}` 天、三法人同向度 `{fin_vec['chip_institutional_alignment']:+.2f}`
- **技術面 (6維)**：5MA 乖離 `{fin_vec['tech_bias_5ma_pct']:+.2f}%`、20MA 乖離 `{fin_vec['tech_bias_20ma_pct']:+.2f}%`、60MA 乖離 `{fin_vec['tech_bias_60ma_pct']:+.2f}%`、14日 RSI `{fin_vec['tech_rsi_14']:.1f}`、MACD 斜率 `{fin_vec['tech_macd_hist_slope']:+.4f}`、量比 `{raw_vol_ratio:.2f}` / 14日 ATR `{raw_atr_pct:.2f}%`

**SHAP 核心貢獻排行 (5日基準)**：
{shap_lines}

### 3. 多空風險提示
{risk_note}
"""


def save_predictions_bundle(predictions: List[Dict[str, Any]], base_date: str) -> Path:
    """同時輸出標準 outputs/latest_predictions.json 與日期歷史存檔"""
    ensure_project_dirs()
    bundle = {
        "generated_at": datetime.now(TW_TZ).strftime("%Y-%m-%d %H:%M:%S CST"),
        "base_date": base_date,
        "horizon_days": PREDICTION_HORIZON_DAYS,
        "horizons": MULTI_HORIZON_DAYS,
        "horizon_labels": {v["key"]: v["label"] for v in HORIZON_METADATA.values()},
        "model": "Hybrid XGBoost + LightGBM Industry Profiles + Multi-Horizon (1d/3d/5d/10d/20d) + LangGraph 2-Hop Wiki",
        "predictions": predictions,
    }
    latest_path = OUTPUTS_DIR / "latest_predictions.json"
    dated_path = OUTPUTS_DIR / f"{base_date}_predictions.json"
    text = json.dumps(bundle, ensure_ascii=False, indent=2) + "\n"
    latest_path.write_text(text, encoding="utf-8")
    dated_path.write_text(text, encoding="utf-8")
    return latest_path


if __name__ == "__main__":
    ensure_project_dirs()
    base_date_str = datetime.now(TW_TZ).strftime("%Y-%m-%d")
    predictor = HybridStockPredictor()
    preds: List[Dict[str, Any]] = []
    print(f"=== Milestone 2 Test: Hybrid XGBoost/LightGBM + SHAP ({base_date_str}) ===")
    for tk, target in SUPPLY_CHAIN_TARGETS.items():
        sample_event = {
            "event_impact_score": 2.4 if tk in ("2330", "3017", "1519") else 1.2,
            "supply_chain_weight": 0.82 if tk in ("2330", "3017", "2317", "1519") else 0.65,
            "contradiction_index": 0.45 if tk in ("3450", "3163") else 0.22,
            "decay_horizon_days": 10,
            "causal_chain_summary": f"[[{target.us_leaders[0]}]] ──► [[{target.chain_name}]] ──► [[{tk}_{target.company_name}]]",
        }
        res = predictor.predict_ticker(tk, base_date=base_date_str, event_features=sample_event)
        preds.append(res)
        top0 = res["shap_top_features"][0]
        print(
            f"[{tk} {target.company_name}] pred={res['predicted_return_pct']:+.2f}% "
            f"({res['predicted_direction']}, conf={res['confidence_score']}) "
            f"top_shap={top0['feature']}({top0['shap_value']:+.4f})"
        )
    out_file = save_predictions_bundle(preds, base_date_str)
    print(f"已寫入：{out_file}")
