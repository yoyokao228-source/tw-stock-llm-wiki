"""
src/feature_extractor.py
FinMind + yfinance 三維度 15 維金融數值特徵萃取器（嚴格防止未來函數洩漏）
支援：
1. 基本面 (4 維): 月營收 YoY、月營收 MoM、營收連續成長月數、PE/PB 歷史分位數
2. 三大法人籌碼面 (5 維): 外資/投信/自營商買賣超佔成交量比、外資連買賣天數、三大法人同向一致性
3. 技術面 (6 維): 5MA/20MA/60MA 乖離率、14日 RSI、MACD 柱狀體斜率、量比×14日ATR複合指標
無 FINMIND_TOKEN 時自動使用 FinMind 公開端點並具備 yfinance 價量代理優雅降級。
"""
from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import certifi
import numpy as np
import pandas as pd
import requests

# 修正 Windows 含非 ASCII 路徑（如「桌面」）導致 curl_cffi (libcurl error 77) 無法讀取 cacert.pem 的問題
def _ensure_ascii_ca_bundle() -> None:
    src_ca = Path(certifi.where())
    tmp_ca = Path(tempfile.gettempdir()) / "tw_wiki_cacert.pem"
    try:
        if not tmp_ca.exists() or tmp_ca.stat().st_size != src_ca.stat().st_size:
            shutil.copyfile(src_ca, tmp_ca)
        os.environ.setdefault("CURL_CA_BUNDLE", str(tmp_ca))
        os.environ.setdefault("SSL_CERT_FILE", str(tmp_ca))
    except Exception:
        pass


_ensure_ascii_ca_bundle()
import yfinance as yf  # noqa: E402

from src.config import (
    FINANCIAL_FEATURE_NAMES,
    FINMIND_TOKEN,
    MULTI_HORIZON_DAYS,
    OUTPUTS_DIR,
    PREDICTION_HORIZON_DAYS,
    SUPPLY_CHAIN_TARGETS,
    TW_TZ,
)

CACHE_DIR = OUTPUTS_DIR / "cache"
FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"


def _yf_candidates(ticker: str) -> List[str]:
    target = SUPPLY_CHAIN_TARGETS.get(ticker)
    primary = target.yf_symbol if target else f"{ticker}.TW"
    alt = f"{ticker}.TWO" if primary.endswith(".TW") else f"{ticker}.TW"
    return [primary, alt]


def _fetch_yahoo_chart_requests(symbol: str, start_dt: datetime, end_dt: datetime) -> pd.DataFrame:
    """純 requests 呼叫 Yahoo Finance v8 Chart API 備援，完全避開 curl_cffi CA 路徑問題"""
    p1 = int(start_dt.timestamp())
    p2 = int((end_dt + timedelta(days=2)).timestamp())
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?period1={p1}&period2={p2}&interval=1d"
    try:
        resp = requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
            timeout=15,
        )
        if resp.status_code != 200:
            return pd.DataFrame()
        payload = resp.json()
        result = (payload.get("chart", {}).get("result") or [None])[0]
        if not result:
            return pd.DataFrame()
        ts_list = result.get("timestamp") or []
        quote = (result.get("indicators", {}).get("quote") or [{}])[0]
        adj = (result.get("indicators", {}).get("adjclose") or [{}])[0].get("adjclose")
        if not ts_list or not quote.get("close"):
            return pd.DataFrame()
        df = pd.DataFrame(
            {
                "Open": quote.get("open"),
                "High": quote.get("high"),
                "Low": quote.get("low"),
                "Close": adj if adj and len(adj) == len(ts_list) else quote.get("close"),
                "Volume": quote.get("volume"),
            },
            index=pd.to_datetime(ts_list, unit="s").tz_localize(None).normalize(),
        )
        df = df[~df.index.duplicated(keep="last")].dropna()
        return df
    except Exception:
        return pd.DataFrame()


def fetch_ohlcv_history(
    ticker: str,
    end_date: Optional[str] = None,
    lookback_days: int = 380,
    use_cache: bool = True,
) -> Tuple[pd.DataFrame, str]:
    """透過 yfinance (+ requests Yahoo Chart API 備援) 取得台股日線 OHLCV，支援 .TW/.TWO 自動切換與本地快取"""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    end_dt = (
        datetime.strptime(end_date, "%Y-%m-%d").replace(tzinfo=TW_TZ)
        if end_date
        else datetime.now(TW_TZ)
    )
    start_dt = end_dt - timedelta(days=lookback_days)
    cache_file = CACHE_DIR / f"ohlcv_{ticker}_{end_dt.strftime('%Y-%m-%d')}.csv"

    if use_cache and cache_file.exists():
        df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
        if not df.empty:
            df.index = pd.to_datetime(df.index).tz_localize(None).astype("datetime64[ns]")
            return df, f"cache:{ticker}"

    resolved_symbol = _yf_candidates(ticker)[0]
    df_best = pd.DataFrame()
    # yfinance end 為專屬上限，+2 天以保留基準日前最新收盤日
    yf_end = (end_dt + timedelta(days=2)).strftime("%Y-%m-%d")
    yf_start = start_dt.strftime("%Y-%m-%d")

    for sym in _yf_candidates(ticker):
        try:
            raw = yf.download(
                sym,
                start=yf_start,
                end=yf_end,
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=False,
            )
            if raw is not None and not raw.empty:
                if isinstance(raw.columns, pd.MultiIndex):
                    raw.columns = raw.columns.get_level_values(0)
                df_best = raw[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()
                df_best.index = pd.to_datetime(df_best.index).tz_localize(None)
                resolved_symbol = sym
                break
        except Exception:
            pass

        # 若 yfinance / curl_cffi 失敗，直接用 requests Yahoo Chart API 備援
        fallback_df = _fetch_yahoo_chart_requests(sym, start_dt, end_dt)
        if not fallback_df.empty:
            df_best = fallback_df
            resolved_symbol = sym
            break

    if not df_best.empty:
        df_best.index = pd.to_datetime(df_best.index).tz_localize(None).astype("datetime64[ns]")
        # 嚴格截斷 <= end_date，防未來函數洩漏
        df_best = df_best[df_best.index <= pd.Timestamp(end_dt.strftime("%Y-%m-%d"))]
        df_best.to_csv(cache_file)

    return df_best, resolved_symbol


def fetch_us_leaders_returns(
    us_tickers: List[str],
    end_date: Optional[str] = None,
    lookback_days: int = 380,
    use_cache: bool = True,
) -> pd.DataFrame:
    """擷取關聯美股龍頭日報酬率（僅供歷史因果特徵對齊與回測模型學習用）"""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    end_dt = (
        datetime.strptime(end_date, "%Y-%m-%d").replace(tzinfo=TW_TZ)
        if end_date
        else datetime.now(TW_TZ)
    )
    start_dt = end_dt - timedelta(days=lookback_days)
    key = "_".join(sorted(set(us_tickers)))
    cache_file = CACHE_DIR / f"us_{key}_{end_dt.strftime('%Y-%m-%d')}.csv"

    if use_cache and cache_file.exists():
        df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
        if not df.empty:
            df.index = pd.to_datetime(df.index).tz_localize(None).astype("datetime64[ns]")
            return df

    closes: Dict[str, pd.Series] = {}
    yf_end = (end_dt + timedelta(days=2)).strftime("%Y-%m-%d")
    yf_start = start_dt.strftime("%Y-%m-%d")
    for sym in sorted(set(us_tickers)):
        got_series: Optional[pd.Series] = None
        try:
            raw = yf.download(
                sym,
                start=yf_start,
                end=yf_end,
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=False,
            )
            if raw is not None and not raw.empty:
                if isinstance(raw.columns, pd.MultiIndex):
                    raw.columns = raw.columns.get_level_values(0)
                s = raw["Close"].dropna().copy()
                s.index = pd.to_datetime(s.index).tz_localize(None)
                got_series = s
        except Exception:
            pass
        if got_series is None or got_series.empty:
            fb = _fetch_yahoo_chart_requests(sym, start_dt, end_dt)
            if not fb.empty:
                got_series = fb["Close"]
        if got_series is not None and not got_series.empty:
            closes[sym] = got_series

    if not closes:
        return pd.DataFrame()
    df_out = pd.DataFrame(closes).sort_index().ffill()
    df_out.index = pd.to_datetime(df_out.index).tz_localize(None).astype("datetime64[ns]")
    df_out = df_out[df_out.index <= pd.Timestamp(end_dt.strftime("%Y-%m-%d"))]
    df_out.to_csv(cache_file)
    return df_out


def _query_finmind_dataset(dataset: str, ticker: str, start_date: str) -> pd.DataFrame:
    """呼叫 FinMind API（優先帶 token，無 token 亦嘗試公開端點，失敗回傳空表）"""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"fm_{dataset}_{ticker}_{start_date}.json"
    if cache_file.exists():
        try:
            rows = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(rows, list):
                return pd.DataFrame(rows)
        except Exception:
            pass

    params = {
        "dataset": dataset,
        "data_id": ticker,
        "start_date": start_date,
    }
    if FINMIND_TOKEN:
        params["token"] = FINMIND_TOKEN

    try:
        resp = requests.get(FINMIND_URL, params=params, timeout=12)
        if resp.status_code == 200:
            payload = resp.json()
            rows = payload.get("data", [])
            if isinstance(rows, list) and rows:
                cache_file.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
                return pd.DataFrame(rows)
    except Exception:
        pass
    return pd.DataFrame()


def _compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def _compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["High"]
    low = df["Low"]
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=period, min_periods=1).mean()
    return (atr / df["Close"].replace(0.0, np.nan) * 100.0).fillna(2.0)


def _compute_streak(signs: pd.Series) -> pd.Series:
    streaks = np.zeros(len(signs), dtype=float)
    cur = 0.0
    for idx, val in enumerate(signs.fillna(0.0).values):
        if val > 0:
            cur = cur + 1.0 if cur > 0 else 1.0
        elif val < 0:
            cur = cur - 1.0 if cur < 0 else -1.0
        else:
            cur = 0.0
        streaks[idx] = cur
    return pd.Series(streaks, index=signs.index)


def _align_monthly_revenue_features(
    trading_dates: pd.DatetimeIndex,
    rev_df: pd.DataFrame,
    close_series: pd.Series,
    per_df: pd.DataFrame,
) -> pd.DataFrame:
    """組裝基本面 4 維特徵：無未來函數洩漏地對齊至交易日序列"""
    out = pd.DataFrame(index=trading_dates)

    # 若 FinMind 月營收可用
    if not rev_df.empty and {"date", "revenue"}.issubset(rev_df.columns):
        rdf = rev_df.copy()
        rdf["date"] = pd.to_datetime(rdf["date"]).dt.tz_localize(None).astype("datetime64[ns]")
        # 台股月營收於次月 10 日前公告，保守位移至次月 10 日確保不提前洩漏
        if {"revenue_year", "revenue_month"}.issubset(rdf.columns):
            rdf["ym_key"] = rdf["revenue_year"].astype(int) * 100 + rdf["revenue_month"].astype(int)
            rdf = rdf.sort_values("ym_key").drop_duplicates("ym_key")
            rdf["announce_date"] = pd.to_datetime(
                rdf.apply(
                    lambda r: datetime(
                        int(r["revenue_year"]) + (1 if int(r["revenue_month"]) == 12 else 0),
                        1 if int(r["revenue_month"]) == 12 else int(r["revenue_month"]) + 1,
                        10,
                    ),
                    axis=1,
                )
            ).dt.tz_localize(None).astype("datetime64[ns]")
        else:
            rdf = rdf.sort_values("date")
            rdf["announce_date"] = (rdf["date"] + pd.Timedelta(days=10)).astype("datetime64[ns]")

        rdf["rev"] = pd.to_numeric(rdf["revenue"], errors="coerce")
        rdf["rev_mom"] = rdf["rev"].pct_change(1) * 100.0
        rdf["rev_yoy"] = rdf["rev"].pct_change(12) * 100.0
        rdf["rev_yoy"] = rdf["rev_yoy"].fillna(rdf["rev_mom"] * 1.5)
        rdf["streak"] = _compute_streak(np.sign(rdf["rev_yoy"].fillna(0.0))).clip(0, 24)

        left_df = pd.DataFrame({"tdate": trading_dates.astype("datetime64[ns]")}).sort_values("tdate")
        right_df = (
            rdf[["announce_date", "rev_yoy", "rev_mom", "streak"]]
            .dropna(subset=["announce_date"])
            .sort_values("announce_date")
        )
        aligned = pd.merge_asof(
            left_df,
            right_df,
            left_on="tdate",
            right_on="announce_date",
            direction="backward",
        ).set_index("tdate")

        out["fund_rev_yoy_pct"] = aligned["rev_yoy"].fillna(12.0).clip(-80.0, 200.0).values
        out["fund_rev_mom_pct"] = aligned["rev_mom"].fillna(1.5).clip(-50.0, 100.0).values
        out["fund_rev_growth_streak"] = aligned["streak"].fillna(1.0).values
        out["rev_source"] = "finmind"
    else:
        # 優雅降級代理變數：以跨季價格動能與 60 日/20 日成交趨勢估算基本面景氣斜率
        mom_20 = close_series.pct_change(20).fillna(0.0) * 100.0
        mom_60 = close_series.pct_change(60).fillna(0.0) * 100.0
        out["fund_rev_yoy_pct"] = (mom_60 * 0.8).clip(-60.0, 120.0)
        out["fund_rev_mom_pct"] = (mom_20 * 0.5).clip(-40.0, 60.0)
        out["fund_rev_growth_streak"] = _compute_streak(np.sign(mom_20)).clip(0, 12)
        out["rev_source"] = "yfinance_proxy"

    # 估值分位數 (PER/PBR 或近一年股價位階代理)
    if not per_df.empty and {"date", "PER"}.issubset(per_df.columns):
        pdf = per_df.copy()
        pdf["date"] = pd.to_datetime(pdf["date"]).dt.tz_localize(None).astype("datetime64[ns]")
        pdf["PER"] = pd.to_numeric(pdf["PER"], errors="coerce")
        pdf = pdf.sort_values("date").dropna(subset=["PER"])
        pdf["per_pct"] = pdf["PER"].rolling(240, min_periods=20).rank(pct=True)
        aligned_per = pd.merge_asof(
            pd.DataFrame({"tdate": trading_dates.astype("datetime64[ns]")}).sort_values("tdate"),
            pdf[["date", "per_pct"]],
            left_on="tdate",
            right_on="date",
            direction="backward",
        ).set_index("tdate")
        out["fund_valuation_percentile"] = aligned_per["per_pct"].fillna(0.5).clip(0.0, 1.0).values
        out["val_source"] = "finmind_per"
    else:
        rolling_pct = close_series.rolling(240, min_periods=20).rank(pct=True)
        out["fund_valuation_percentile"] = rolling_pct.fillna(0.5).clip(0.0, 1.0)
        out["val_source"] = "price_percentile_proxy"

    return out


def _align_institutional_chip_features(
    trading_dates: pd.DatetimeIndex,
    inst_df: pd.DataFrame,
    df_ohlcv: pd.DataFrame,
) -> pd.DataFrame:
    """組裝三大法人籌碼面 5 維特徵：支援 FinMind 真實買賣超與價量資金流向優雅降級"""
    out = pd.DataFrame(index=trading_dates)
    vol = df_ohlcv["Volume"].replace(0.0, np.nan).ffill().fillna(1.0)

    if not inst_df.empty and {"date", "name", "buy", "sell"}.issubset(inst_df.columns):
        idf = inst_df.copy()
        idf["date"] = pd.to_datetime(idf["date"]).dt.tz_localize(None).astype("datetime64[ns]")
        idf["net"] = pd.to_numeric(idf["buy"], errors="coerce").fillna(0.0) - pd.to_numeric(
            idf["sell"], errors="coerce"
        ).fillna(0.0)
        piv = idf.pivot_table(index="date", columns="name", values="net", aggfunc="sum").fillna(0.0)
        piv.index = pd.to_datetime(piv.index).tz_localize(None).astype("datetime64[ns]")
        foreign = piv.get("Foreign_Investor", pd.Series(0.0, index=piv.index))
        trust = piv.get("Investment_Trust", pd.Series(0.0, index=piv.index))
        dealer = piv.get("Dealer_self", pd.Series(0.0, index=piv.index)) + piv.get(
            "Dealer_Hedging", pd.Series(0.0, index=piv.index)
        )
        chip_df = pd.DataFrame(
            {"foreign": foreign, "trust": trust, "dealer": dealer},
            index=piv.index,
        ).reindex(trading_dates.astype("datetime64[ns]")).fillna(0.0)
        chip_df.index = trading_dates

        out["chip_foreign_net_vol_ratio"] = (chip_df["foreign"] / vol).clip(-0.5, 0.5).fillna(0.0)
        out["chip_trust_net_vol_ratio"] = (chip_df["trust"] / vol).clip(-0.5, 0.5).fillna(0.0)
        out["chip_dealer_net_vol_ratio"] = (chip_df["dealer"] / vol).clip(-0.5, 0.5).fillna(0.0)
        out["chip_foreign_streak_days"] = _compute_streak(np.sign(chip_df["foreign"]))
        signs = np.sign(chip_df[["foreign", "trust", "dealer"]])
        out["chip_institutional_alignment"] = signs.mean(axis=1).fillna(0.0)
        out["chip_source"] = "finmind"
        return out

    # 優雅降級代理：使用 Chaikin Money Flow / 收盤位置資金流模擬短中長期籌碼動向
    hl_range = (df_ohlcv["High"] - df_ohlcv["Low"]).replace(0.0, np.nan).fillna(1.0)
    mfm = ((df_ohlcv["Close"] - df_ohlcv["Low"]) - (df_ohlcv["High"] - df_ohlcv["Close"])) / hl_range
    ret_1d = df_ohlcv["Close"].pct_change().fillna(0.0)
    vol_norm = (df_ohlcv["Volume"] / df_ohlcv["Volume"].rolling(20, min_periods=5).mean()).fillna(1.0)

    out["chip_foreign_net_vol_ratio"] = (mfm * vol_norm * 0.08).clip(-0.4, 0.4).fillna(0.0)
    out["chip_trust_net_vol_ratio"] = (
        mfm.rolling(5, min_periods=1).mean() * 0.04
    ).clip(-0.25, 0.25).fillna(0.0)
    out["chip_dealer_net_vol_ratio"] = (ret_1d * 0.8).clip(-0.15, 0.15).fillna(0.0)
    out["chip_foreign_streak_days"] = _compute_streak(np.sign(out["chip_foreign_net_vol_ratio"]))
    out["chip_institutional_alignment"] = (
        (
            np.sign(out["chip_foreign_net_vol_ratio"])
            + np.sign(out["chip_trust_net_vol_ratio"])
            + np.sign(out["chip_dealer_net_vol_ratio"])
        )
        / 3.0
    ).fillna(0.0)
    out["chip_source"] = "mfm_proxy"
    return out


class FinancialFeatureExtractor:
    """三維度 15 維金融特徵萃取器"""

    def extract_historical_dataset(
        self,
        ticker: str,
        end_date: Optional[str] = None,
        lookback_days: int = 380,
        horizon_days: int = PREDICTION_HORIZON_DAYS,
    ) -> Tuple[pd.DataFrame, Dict[str, str]]:
        """
        萃取單一標的在 [end_date - lookback_days, end_date] 區間內的每日 15 維特徵與未來 N 日目標報酬率。
        注意：推論時特徵僅讀取 date <= base_date，訓練時會嚴格排除目標重疊區間。
        """
        df_ohlcv, resolved_symbol = fetch_ohlcv_history(ticker, end_date=end_date, lookback_days=lookback_days)
        if df_ohlcv.empty or len(df_ohlcv) < 30:
            raise RuntimeError(f"無法從 yfinance 取得 {ticker} 足夠歷史價量資料 ({resolved_symbol})")

        start_fm = (df_ohlcv.index.min() - timedelta(days=400)).strftime("%Y-%m-%d")
        inst_start_fm = df_ohlcv.index.min().strftime("%Y-%m-%d")

        rev_df = _query_finmind_dataset("TaiwanStockMonthRevenue", ticker, start_fm)
        inst_df = _query_finmind_dataset("TaiwanStockInstitutionalInvestorsBuySell", ticker, inst_start_fm)
        per_df = _query_finmind_dataset("TaiwanStockPER", ticker, inst_start_fm)

        close = df_ohlcv["Close"]
        dates = df_ohlcv.index

        # 1) 基本面 4 維
        fund_df = _align_monthly_revenue_features(dates, rev_df, close, per_df)

        # 2) 三大法人籌碼面 5 維
        chip_df = _align_institutional_chip_features(dates, inst_df, df_ohlcv)

        # 3) 技術面 6 維
        ma5 = close.rolling(5, min_periods=1).mean()
        ma20 = close.rolling(20, min_periods=1).mean()
        ma60 = close.rolling(60, min_periods=1).mean()

        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd_line = ema12 - ema26
        macd_sig = macd_line.ewm(span=9, adjust=False).mean()
        macd_hist = macd_line - macd_sig
        macd_slope = ((macd_hist - macd_hist.shift(1)) / close.replace(0.0, np.nan) * 100.0).fillna(0.0)

        vol_ma5 = df_ohlcv["Volume"].rolling(5, min_periods=1).mean().replace(0.0, np.nan).fillna(1.0)
        vol_ratio = (df_ohlcv["Volume"] / vol_ma5).clip(0.1, 8.0).fillna(1.0)
        atr_pct = _compute_atr(df_ohlcv, 14)

        tech_df = pd.DataFrame(index=dates)
        tech_df["tech_bias_5ma_pct"] = ((close - ma5) / ma5 * 100.0).fillna(0.0)
        tech_df["tech_bias_20ma_pct"] = ((close - ma20) / ma20 * 100.0).fillna(0.0)
        tech_df["tech_bias_60ma_pct"] = ((close - ma60) / ma60 * 100.0).fillna(0.0)
        tech_df["tech_rsi_14"] = _compute_rsi(close, 14)
        tech_df["tech_macd_hist_slope"] = macd_slope
        # 將量比 (當日量/5日均量) 與 14日 ATR 波動率整合為第 6 維複合波動動能特徵，並保留原始診斷欄位
        tech_df["tech_vol_ratio_and_atr_pct"] = (np.log1p(vol_ratio) * atr_pct).fillna(1.5)
        tech_df["raw_vol_ratio_5d"] = vol_ratio
        tech_df["raw_atr_14_pct"] = atr_pct

        # 未來多週期累積報酬率 (1日, 3日, 5日, 兩週10日, 一個月20日，百分比)
        target_cols: Dict[str, pd.Series] = {
            f"target_return_{h}d_pct": (close.shift(-h) / close - 1.0) * 100.0
            for h in MULTI_HORIZON_DAYS
        }
        if f"target_return_{horizon_days}d_pct" not in target_cols:
            target_cols[f"target_return_{horizon_days}d_pct"] = (
                close.shift(-horizon_days) / close - 1.0
            ) * 100.0
        if "target_return_5d_pct" not in target_cols:
            target_cols["target_return_5d_pct"] = (close.shift(-5) / close - 1.0) * 100.0

        combined = pd.concat(
            [
                df_ohlcv[["Close", "Volume"]],
                fund_df[
                    [
                        "fund_rev_yoy_pct",
                        "fund_rev_mom_pct",
                        "fund_rev_growth_streak",
                        "fund_valuation_percentile",
                    ]
                ],
                chip_df[
                    [
                        "chip_foreign_net_vol_ratio",
                        "chip_trust_net_vol_ratio",
                        "chip_dealer_net_vol_ratio",
                        "chip_foreign_streak_days",
                        "chip_institutional_alignment",
                    ]
                ],
                tech_df,
                pd.DataFrame(target_cols, index=dates),
            ],
            axis=1,
        )

        # 清理無限值
        combined = combined.replace([np.inf, -np.inf], np.nan)
        for col in FINANCIAL_FEATURE_NAMES:
            combined[col] = combined[col].ffill().fillna(0.0)

        meta = {
            "yf_symbol": resolved_symbol,
            "rev_source": str(fund_df["rev_source"].iloc[-1]),
            "val_source": str(fund_df["val_source"].iloc[-1]),
            "chip_source": str(chip_df["chip_source"].iloc[-1]),
            "latest_trade_date": str(combined.index.max().strftime("%Y-%m-%d")),
            "rows": str(len(combined)),
        }
        return combined, meta

    def extract_latest_vector(
        self, ticker: str, base_date: Optional[str] = None
    ) -> Tuple[Dict[str, float], pd.DataFrame, Dict[str, str]]:
        """回傳基準日 T（<= base_date 最新可用收盤日）之 15 維特徵字典與完整歷史資料表"""
        df, meta = self.extract_historical_dataset(ticker, end_date=base_date)
        latest_row = df.iloc[-1]
        vec = {name: round(float(latest_row[name]), 4) for name in FINANCIAL_FEATURE_NAMES}
        vec["raw_close"] = round(float(latest_row["Close"]), 2)
        vec["raw_vol_ratio_5d"] = round(float(latest_row["raw_vol_ratio_5d"]), 4)
        vec["raw_atr_14_pct"] = round(float(latest_row["raw_atr_14_pct"]), 4)
        return vec, df, meta


if __name__ == "__main__":
    extractor = FinancialFeatureExtractor()
    print("=== Milestone 2 Test: Extracting 15-Dim Financial Features (All 10 Targets) ===")
    for tk, target in SUPPLY_CHAIN_TARGETS.items():
        vec, df_hist, info = extractor.extract_latest_vector(tk)
        print(
            f"[{tk} {target.company_name}] symbol={info['yf_symbol']} rows={info['rows']} "
            f"latest={info['latest_trade_date']} close={vec['raw_close']} "
            f"RSI14={vec['tech_rsi_14']} Bias20MA={vec['tech_bias_20ma_pct']}% "
            f"sources=({info['rev_source']}, {info['chip_source']})"
        )
