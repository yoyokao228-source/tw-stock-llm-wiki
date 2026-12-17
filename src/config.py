"""
src/config.py
台股五大前景供應鏈 (10 檔核心標的) 與關聯美股龍頭對照表、系統路徑與 API 設定
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

# 專案根目錄與子目錄路徑
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = PROJECT_ROOT / "prompts"
WIKI_DIR = PROJECT_ROOT / "wiki_knowledge"
WIKI_ENTITIES_DIR = WIKI_DIR / "entities"
WIKI_CHAINS_DIR = WIKI_DIR / "chains"
WIKI_EVENTS_DIR = WIKI_DIR / "events"
RAW_NEWS_DIR = PROJECT_ROOT / "raw_news"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# 台灣標準時間 (UTC+8) 與每日防洩漏切點 (08:30:00 CST)
TW_TZ = timezone(timedelta(hours=8))
DAILY_CUTOFF_HOUR = 8
DAILY_CUTOFF_MINUTE = 30
DAILY_CUTOFF_SECOND = 0

# 預設預測區間 (N=5 個交易日) 與多週期設定 (1日 / 3日 / 5日 / 兩週10日 / 一個月20日)
PREDICTION_HORIZON_DAYS = 5
MULTI_HORIZON_DAYS: List[int] = [1, 3, 5, 10, 20]
HORIZON_KEYS: List[str] = ["1d", "3d", "5d", "10d", "20d"]
HORIZON_METADATA: Dict[int, Dict[str, Any]] = {
    1: {
        "key": "1d",
        "days": 1,
        "label": "1日 (隔日)",
        "short_label": "1日",
        "dir_threshold": 0.35,
        "clip_scale": 0.45,
        "purge_calendar_days": 3,
    },
    3: {
        "key": "3d",
        "days": 3,
        "label": "3日 (短線)",
        "short_label": "3日",
        "dir_threshold": 0.60,
        "clip_scale": 0.75,
        "purge_calendar_days": 5,
    },
    5: {
        "key": "5d",
        "days": 5,
        "label": "5日 (一週)",
        "short_label": "5日",
        "dir_threshold": 0.80,
        "clip_scale": 1.00,
        "purge_calendar_days": 8,
    },
    10: {
        "key": "10d",
        "days": 10,
        "label": "兩週 (10日)",
        "short_label": "兩週",
        "dir_threshold": 1.20,
        "clip_scale": 1.40,
        "purge_calendar_days": 16,
    },
    20: {
        "key": "20d",
        "days": 20,
        "label": "一個月 (20日)",
        "short_label": "一個月",
        "dir_threshold": 1.80,
        "clip_scale": 1.95,
        "purge_calendar_days": 31,
    },
}

# API 環境變數設定 (皆支援無金鑰優雅降級)
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
FINMIND_TOKEN = os.environ.get("FINMIND_TOKEN", "").strip()
FINNHUB_API_KEY = os.environ.get("FINNHUB_API_KEY", "").strip()


@dataclass(frozen=True)
class StockTarget:
    ticker: str
    company_name: str
    yf_symbol: str
    chain_id: str
    chain_name: str
    legacy_sector_folder: str
    us_leaders: List[str]
    us_tickers: List[str]
    tw_keywords: List[str]
    us_keywords: List[str]
    entity_filename: str = field(init=False)
    chain_filename: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "entity_filename", f"{self.ticker}_{self.company_name}.md")
        object.__setattr__(self, "chain_filename", f"{self.chain_name}.md")


# 嚴格對齊規格 2.1：台股五大前景供應鏈標的（共 10 檔）與關聯美股關鍵字
SUPPLY_CHAIN_TARGETS: Dict[str, StockTarget] = {
    "2330": StockTarget(
        ticker="2330",
        company_name="台積電",
        yf_symbol="2330.TW",
        chain_id="01_cowos",
        chain_name="先進製程與CoWoS封裝",
        legacy_sector_folder="01_先進製程與CoWoS",
        us_leaders=["NVIDIA", "TSMC", "Broadcom"],
        us_tickers=["NVDA", "TSM", "AVGO"],
        tw_keywords=["台積電 CoWoS", "台積電 2奈米 先進封裝", "2330 台積電 營收 法說"],
        us_keywords=["TSMC CoWoS packaging", "NVIDIA TSMC wafer", "Broadcom AI ASIC TSMC"],
    ),
    "3711": StockTarget(
        ticker="3711",
        company_name="日月光投控",
        yf_symbol="3711.TW",
        chain_id="01_cowos",
        chain_name="先進製程與CoWoS封裝",
        legacy_sector_folder="01_先進製程與CoWoS",
        us_leaders=["NVIDIA", "TSMC", "Broadcom"],
        us_tickers=["NVDA", "TSM", "AVGO"],
        tw_keywords=["日月光投控 先進封裝", "日月光 CoWoS FOEB", "3711 日月光 封測"],
        us_keywords=["ASE Technology advanced packaging", "TSMC CoWoS OSAT ASE", "NVIDIA packaging Broadcom"],
    ),
    "2317": StockTarget(
        ticker="2317",
        company_name="鴻海",
        yf_symbol="2317.TW",
        chain_id="02_ai_server",
        chain_name="AI伺服器與散熱",
        legacy_sector_folder="02_AI伺服器與散熱",
        us_leaders=["NVIDIA", "Supermicro", "Dell"],
        us_tickers=["NVDA", "SMCI", "DELL"],
        tw_keywords=["鴻海 GB200 AI伺服器", "鴻海 NVL72 GB300", "2317 鴻海 伺服器 營收"],
        us_keywords=["Foxconn NVIDIA GB200 server", "NVIDIA Supermicro Dell AI rack", "GB200 NVL72 shipment"],
    ),
    "3017": StockTarget(
        ticker="3017",
        company_name="奇鋐",
        yf_symbol="3017.TW",
        chain_id="02_ai_server",
        chain_name="AI伺服器與散熱",
        legacy_sector_folder="02_AI伺服器與散熱",
        us_leaders=["NVIDIA", "Supermicro", "Dell"],
        us_tickers=["NVDA", "SMCI", "DELL"],
        tw_keywords=["奇鋐 水冷散熱 水冷板", "奇鋐 GB200 3D VC", "3017 奇鋐 散熱"],
        us_keywords=["NVIDIA GB200 liquid cooling cold plate", "Asia Vital Components liquid cooling", "Supermicro Dell server liquid cooling"],
    ),
    "3450": StockTarget(
        ticker="3450",
        company_name="聯鈞",
        yf_symbol="3450.TW",
        chain_id="03_cpo",
        chain_name="矽光子與CPO",
        legacy_sector_folder="03_矽光子與CPO",
        us_leaders=["Broadcom", "Marvell", "Coherent"],
        us_tickers=["AVGO", "MRVL", "COHR"],
        tw_keywords=["聯鈞 矽光子 800G", "聯鈞 光收發模組 CPO", "3450 聯鈞 雷射封裝"],
        us_keywords=["Broadcom CPO Silicon Photonics", "Coherent 800G 1.6T optical transceiver", "Marvell optical interconnect"],
    ),
    "3163": StockTarget(
        ticker="3163",
        company_name="波若威",
        yf_symbol="3163.TWO",
        chain_id="03_cpo",
        chain_name="矽光子與CPO",
        legacy_sector_folder="03_矽光子與CPO",
        us_leaders=["Broadcom", "Marvell", "Coherent"],
        us_tickers=["AVGO", "MRVL", "COHR"],
        tw_keywords=["波若威 矽光子 CPO", "波若威 FAU 光纖套件", "3163 波若威 光通訊"],
        us_keywords=["Broadcom Marvell Co-Packaged Optics", "Silicon photonics fiber array CPO", "Coherent optical switch"],
    ),
    "2395": StockTarget(
        ticker="2395",
        company_name="研華",
        yf_symbol="2395.TW",
        chain_id="04_edge_robot",
        chain_name="邊緣AI與機器人",
        legacy_sector_folder="04_邊緣AI與機器人",
        us_leaders=["NVIDIA", "Jetson", "Tesla"],
        us_tickers=["NVDA", "TSLA"],
        tw_keywords=["研華 邊緣AI 工業電腦", "研華 NVIDIA Jetson", "2395 研華 機器人 IPC"],
        us_keywords=["Advantech Edge AI NVIDIA Jetson", "NVIDIA Jetson Thor industrial AI", "Edge AI industrial robotics"],
    ),
    "2359": StockTarget(
        ticker="2359",
        company_name="所羅門",
        yf_symbol="2359.TW",
        chain_id="04_edge_robot",
        chain_name="邊緣AI與機器人",
        legacy_sector_folder="04_邊緣AI與機器人",
        us_leaders=["NVIDIA", "Jetson", "Tesla"],
        us_tickers=["NVDA", "TSLA"],
        tw_keywords=["所羅門 AI視覺 機器人", "所羅門 NVIDIA Isaac", "2359 所羅門 機器人"],
        us_keywords=["NVIDIA Isaac GR00T humanoid robot", "Tesla Optimus robotics vision", "Solomon 3D machine vision NVIDIA"],
    ),
    "1519": StockTarget(
        ticker="1519",
        company_name="華城",
        yf_symbol="1519.TW",
        chain_id="05_heavy_electric",
        chain_name="重電與綠能儲能",
        legacy_sector_folder="05_重電與綠能儲能",
        us_leaders=["GE Vernova", "Eaton"],
        us_tickers=["GEV", "ETN"],
        tw_keywords=["華城 變壓器 美國電力", "華城 重電 外銷 AIDC", "1519 華城 台電強韌電網"],
        us_keywords=["US power grid transformer shortage", "GE Vernova Eaton data center power", "High voltage transformer utility demand"],
    ),
    "1513": StockTarget(
        ticker="1513",
        company_name="中興電",
        yf_symbol="1513.TW",
        chain_id="05_heavy_electric",
        chain_name="重電與綠能儲能",
        legacy_sector_folder="05_重電與綠能儲能",
        us_leaders=["GE Vernova", "Eaton"],
        us_tickers=["GEV", "ETN"],
        tw_keywords=["中興電 GIS 台電強韌電網", "中興電 重電 儲能 氫能", "1513 中興電 在手訂單"],
        us_keywords=["GE Vernova Eaton grid modernization", "Switchgear GIS power grid infrastructure", "AI data center grid capacity"],
    ),
}

# 五大供應鏈名稱列表 (維持固定順序)
CHAIN_NAMES: List[str] = [
    "先進製程與CoWoS封裝",
    "AI伺服器與散熱",
    "矽光子與CPO",
    "邊緣AI與機器人",
    "重電與綠能儲能",
]

# 美股龍頭實體清單與對應美股代號
US_LEADER_MAP: Dict[str, str] = {
    "NVIDIA": "NVDA",
    "TSMC": "TSM",
    "Broadcom": "AVGO",
    "Supermicro": "SMCI",
    "Dell": "DELL",
    "Marvell": "MRVL",
    "Coherent": "COHR",
    "Jetson": "NVDA",
    "Tesla": "TSLA",
    "GE Vernova": "GEV",
    "Eaton": "ETN",
}

# 15 維金融數值特徵標準欄位名稱 (嚴格對齊規格 2.5)
FINANCIAL_FEATURE_NAMES: List[str] = [
    # 基本面 (4維)
    "fund_rev_yoy_pct",               # 1. 月營收 YoY (%)
    "fund_rev_mom_pct",               # 2. 月營收 MoM (%)
    "fund_rev_growth_streak",         # 3. 營收連續成長月數
    "fund_valuation_percentile",      # 4. PE/PB 歷史分位數 (0~1)
    # 三大法人籌碼面 (5維)
    "chip_foreign_net_vol_ratio",     # 5. 外資買賣超佔成交量比
    "chip_trust_net_vol_ratio",       # 6. 投信買賣超佔成交量比
    "chip_dealer_net_vol_ratio",      # 7. 自營商買賣超佔成交量比
    "chip_foreign_streak_days",       # 8. 外資連買/賣天數 (正為連買、負為連賣)
    "chip_institutional_alignment",   # 9. 三大法人同向一致性指標 (-1.0 ~ +1.0)
    # 技術面 (6維)
    "tech_bias_5ma_pct",              # 10. 5MA 乖離率 (%)
    "tech_bias_20ma_pct",             # 11. 20MA 乖離率 (%)
    "tech_bias_60ma_pct",             # 12. 60MA 乖離率 (%)
    "tech_rsi_14",                    # 13. 14日 RSI (0~100)
    "tech_macd_hist_slope",           # 14. MACD 柱狀體斜率
    "tech_vol_ratio_and_atr_pct",     # 15. 量比 (當日量/5日均量) × 14日 ATR 波動率複合指標
]

# 4 維事件量化特徵標準欄位名稱 (嚴格對齊規格 2.4)
EVENT_FEATURE_NAMES: List[str] = [
    "event_impact_score",
    "supply_chain_weight",
    "contradiction_index",
    "decay_horizon_days",
]

ALL_19_FEATURE_NAMES: List[str] = EVENT_FEATURE_NAMES + FINANCIAL_FEATURE_NAMES

# 五大供應鏈產業專屬模型參數與進場門檻對照表
INDUSTRY_MODEL_PROFILES: Dict[str, Dict[str, Any]] = {
    "01_cowos": {
        "name": "先進製程與CoWoS封裝",
        "max_depth": 3,
        "n_estimators": 100,
        "learning_rate": 0.04,
        "reg_lambda": 3.0,
        "xgb_weight": 0.70,
        "lgb_weight": 0.30,
        "target_clip": 12.0,
        "min_entry_score": 0.35,
    },
    "02_ai_server": {
        "name": "AI伺服器與散熱",
        "max_depth": 3,
        "n_estimators": 110,
        "learning_rate": 0.045,
        "reg_lambda": 2.2,
        "xgb_weight": 0.60,
        "lgb_weight": 0.40,
        "target_clip": 15.0,
        "min_entry_score": 0.35,
    },
    "03_cpo": {
        "name": "矽光子與CPO",
        "max_depth": 2,
        "n_estimators": 80,
        "learning_rate": 0.03,
        "reg_lambda": 4.5,
        "xgb_weight": 0.50,
        "lgb_weight": 0.50,
        "target_clip": 12.0,
        "min_entry_score": 0.60,
    },
    "04_edge_robot": {
        "name": "邊緣AI與機器人",
        "max_depth": 3,
        "n_estimators": 95,
        "learning_rate": 0.04,
        "reg_lambda": 2.8,
        "xgb_weight": 0.65,
        "lgb_weight": 0.35,
        "target_clip": 14.0,
        "min_entry_score": 0.40,
    },
    "05_heavy_electric": {
        "name": "重電與綠能儲能",
        "max_depth": 2,
        "n_estimators": 85,
        "learning_rate": 0.035,
        "reg_lambda": 3.5,
        "xgb_weight": 0.70,
        "lgb_weight": 0.30,
        "target_clip": 10.0,
        "min_entry_score": 0.45,
    },
}


def ensure_project_dirs() -> None:
    """確保所有專案所需目錄皆存在"""
    for d in (
        PROMPTS_DIR,
        WIKI_DIR,
        WIKI_ENTITIES_DIR,
        WIKI_CHAINS_DIR,
        WIKI_EVENTS_DIR,
        RAW_NEWS_DIR,
        OUTPUTS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
