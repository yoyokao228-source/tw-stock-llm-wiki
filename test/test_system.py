"""
test/test_system.py
台股跨市場供應鏈 LangGraph + LLM Wiki 系統自動化單元與整合測試
"""
from __future__ import annotations

import json
import math
import unittest
from datetime import datetime
from email.utils import format_datetime
from pathlib import Path
from unittest.mock import patch

from src.config import (
    ALL_19_FEATURE_NAMES,
    CHAIN_NAMES,
    EVENT_FEATURE_NAMES,
    FINANCIAL_FEATURE_NAMES,
    HORIZON_KEYS,
    PROJECT_ROOT,
    SUPPLY_CHAIN_TARGETS,
    TW_TZ,
)
from src.crawler_aligner import (
    deduplicate_articles,
    fetch_google_news_rss,
    is_similar_title,
    parse_cutoff_datetime,
)
from src.hybrid_predictor import apply_time_decay
from src.paper_trader import (
    CHALLENGE_END_DATE,
    CHALLENGE_START_DATE,
    INITIAL_CAPITAL_NTD,
    calc_tw_fee,
    calc_tw_sell_tax,
    update_paper_trading_ledger,
)
from src.wiki_graph import retrieve_2hop_context


class _FakeHttpResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeHttpResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


class TestSystemIntegrity(unittest.TestCase):
    def test_universe_and_feature_dimensions(self) -> None:
        expected_tickers = {
            "2330", "3711",
            "2317", "3017",
            "3450", "3163",
            "2395", "2359",
            "1519", "1513",
        }
        self.assertEqual(set(SUPPLY_CHAIN_TARGETS.keys()), expected_tickers)
        self.assertEqual(SUPPLY_CHAIN_TARGETS["3163"].yf_symbol, "3163.TWO")
        self.assertEqual(len(CHAIN_NAMES), 5)
        self.assertEqual(len(FINANCIAL_FEATURE_NAMES), 15)
        self.assertEqual(len(EVENT_FEATURE_NAMES), 4)
        self.assertEqual(len(ALL_19_FEATURE_NAMES), 19)

    def test_0830_cst_anti_lookahead_filter(self) -> None:
        base_str, cutoff_dt = parse_cutoff_datetime("2026-12-09")
        self.assertEqual(base_str, "2026-12-09")
        self.assertEqual(cutoff_dt.strftime("%Y-%m-%d %H:%M:%S"), "2026-12-09 08:30:00")

        # 建構 mock Google News RSS XML：一則 08:30:00 CST（合格）、一則 08:30:01 CST（未來洩漏，必踢除）、一則美東收盤 GMT（合格）
        dt_exact = format_datetime(datetime(2026, 12, 9, 8, 30, 0, tzinfo=TW_TZ))
        dt_future = format_datetime(datetime(2026, 12, 9, 8, 30, 1, tzinfo=TW_TZ))
        # 美東 12/08 16:00 EST (UTC-5) == UTC+8 12/09 05:00 CST
        dt_us_close_gmt = "Wed, 09 Dec 2026 05:00:00 +0800"

        rss_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0"><channel>
          <item><title>Allowed Exact Cutoff News - Yahoo</title><link>https://ex.com/1</link><pubDate>{dt_exact}</pubDate><source>Yahoo</source><description>ok</description></item>
          <item><title>Leaked Future Post 083001 - cnYES</title><link>https://ex.com/2</link><pubDate>{dt_future}</pubDate><source>cnYES</source><description>leak</description></item>
          <item><title>US Close NVIDIA News - CNBC</title><link>https://ex.com/3</link><pubDate>{dt_us_close_gmt}</pubDate><source>CNBC</source><description>us</description></item>
        </channel></rss>""".encode("utf-8")

        with patch("urllib.request.urlopen", return_value=_FakeHttpResponse(rss_xml)):
            items = fetch_google_news_rss("NVIDIA", "zh-TW", "TW", cutoff_dt=cutoff_dt, lookback_hours=48)

        titles = [it["title"] for it in items]
        self.assertIn("Allowed Exact Cutoff News - Yahoo", titles)
        self.assertIn("US Close NVIDIA News - CNBC", titles)
        self.assertNotIn("Leaked Future Post 083001 - cnYES", titles)

    def test_title_similarity_dedup(self) -> None:
        self.assertTrue(
            is_similar_title(
                "台積電CoWoS產能再爆滿 輝達追單 - 鉅亨網",
                "台積電 CoWoS 產能再爆滿 輝達追單 - Yahoo奇摩股市",
            )
        )
        deduped = deduplicate_articles(
            [
                {"title": "奇鋐水冷板打入GB300供應鏈 - 經濟日報"},
                {"title": "奇鋐水冷板打入 GB300 供應鏈 - 工商時報"},
                {"title": "華城拿下美國電網變壓器百億大單 - 自由財經"},
            ]
        )
        self.assertEqual(len(deduped), 2)

    def test_wiki_2hop_retrieval(self) -> None:
        ctx = retrieve_2hop_context("3017")
        self.assertEqual(ctx["ticker"], "3017")
        hop = ctx["hop_summary"]
        self.assertGreaterEqual(len(hop["hop1_nodes"]), 1)
        self.assertGreaterEqual(len(hop["hop2_nodes"]), 1)
        self.assertGreater(len(hop["edges"]), 0)
        self.assertIn("0-Hop 目標個股節點", ctx["context_text"])
        self.assertIn("1-Hop 關聯節點", ctx["context_text"])

    def test_time_decay_formula(self) -> None:
        ev = {
            "event_impact_score": 4.0,
            "supply_chain_weight": 0.9,
            "contradiction_index": 0.1,
            "decay_horizon_days": 10,
        }
        decayed = apply_time_decay(ev, delta_days=5.0)
        expected = round(4.0 * math.exp(-5.0 / 10.0), 4)
        self.assertAlmostEqual(decayed["event_impact_score"], expected, places=4)
        self.assertEqual(decayed["decay_horizon_days"], 10.0)

    def test_outputs_and_frontend_assets(self) -> None:
        outputs_dir = PROJECT_ROOT / "outputs"
        pred_path = outputs_dir / "latest_predictions.json"
        abl_path = outputs_dir / "ablation_metrics.json"
        manifest_path = PROJECT_ROOT / "wiki_knowledge" / "manifest.json"

        self.assertTrue(pred_path.exists())
        self.assertTrue(abl_path.exists())
        self.assertTrue(manifest_path.exists())

        pred_bundle = json.loads(pred_path.read_text(encoding="utf-8"))
        preds = pred_bundle.get("predictions", [])
        self.assertEqual(len(preds), 10)
        self.assertEqual({p["ticker"] for p in preds}, set(SUPPLY_CHAIN_TARGETS.keys()))

        for p in preds:
            self.assertIn(p["predicted_direction"], {"BULLISH", "BEARISH", "NEUTRAL"})
            self.assertEqual(p["horizon_days"], 5)
            self.assertIsInstance(p["predicted_return_pct"], (int, float))
            self.assertTrue(0.0 <= p["confidence_score"] <= 1.0)
            q = p["llm_quantized_features"]
            self.assertTrue(-5.0 <= q["event_impact_score"] <= 5.0)
            self.assertTrue(0.0 <= q["supply_chain_weight"] <= 1.0)
            self.assertTrue(0.0 <= q["contradiction_index"] <= 1.0)
            self.assertTrue(1 <= q["decay_horizon_days"] <= 30)
            self.assertIsInstance(p["shap_top_features"], list)
            self.assertGreater(len(p["shap_top_features"]), 0)
            self.assertIn("[[", p["reasoning_report_md"])
            hp_map = p.get("horizon_predictions", {})
            self.assertEqual(set(hp_map.keys()), set(HORIZON_KEYS))
            for hk in HORIZON_KEYS:
                hp = hp_map[hk]
                self.assertIn(hp["predicted_direction"], {"BULLISH", "BEARISH", "NEUTRAL"})
                self.assertIsInstance(hp["predicted_return_pct"], (int, float))
                self.assertTrue(0.0 <= hp["confidence_score"] <= 1.0)
                self.assertGreater(len(hp.get("shap_top_features", [])), 0)

        abl = json.loads(abl_path.read_text(encoding="utf-8"))
        mh = abl.get("multi_horizon_summary", [])
        self.assertEqual([m["key"] for m in mh], HORIZON_KEYS)
        for m in mh:
            self.assertGreater(m["samples"], 0)
            self.assertTrue(0.0 <= m["directional_accuracy_pct"] <= 100.0)

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for folder in ("entities", "chains", "events"):
            files = manifest.get(folder, [])
            self.assertGreater(len(files), 0)
            for fname in files:
                fpath = PROJECT_ROOT / "wiki_knowledge" / folder / fname
                self.assertTrue(fpath.exists(), f"Missing wiki file fetched by frontend: {fpath}")
                self.assertGreater(len(fpath.read_text(encoding="utf-8").strip()), 10)

        for rel in (
            "AGENTS.md",
            "index.html",
            "slides.html",
            ".github/workflows/daily_wiki.yml",
            "prompts/planner_sop.md",
            "prompts/wiki_compiler_sop.md",
            "prompts/quantifier_rule.md",
        ):
            p = PROJECT_ROOT / rel
            self.assertTrue(p.exists(), f"Missing required static asset: {p}")
            self.assertGreater(len(p.read_text(encoding="utf-8").strip()), 20)

    def test_paper_trading_costs_and_zero_lookahead_execution(self) -> None:
        import pandas as pd

        # 1) 台股手續費（6 折、最低 NT$20）與 0.3% 證交稅精確檢核
        self.assertEqual(calc_tw_fee(0), 0)
        self.assertEqual(calc_tw_fee(10_000), 20)  # 10000 * 0.001425 * 0.6 = 8.55 -> min 20
        self.assertEqual(calc_tw_fee(200_000), 171)  # 200000 * 0.001425 * 0.6 = 171
        self.assertEqual(calc_tw_sell_tax(0), 0)
        self.assertEqual(calc_tw_sell_tax(200_000), 600)

        # 2) 零未來函數：2026-12-18 收盤後產生委託，必須於 2026-12-21 開盤價 (Open) 成交並以 Close 估值
        idx = pd.to_datetime(["2026-12-18", "2026-12-21"])
        ohlcv = {
            "1519": pd.DataFrame({"Open": [500.0, 505.0], "High": [502.0, 520.0], "Low": [495.0, 500.0], "Close": [500.0, 515.0], "Volume": [1000, 1200]}, index=idx),
            "3017": pd.DataFrame({"Open": [1000.0, 1000.0], "High": [1010.0, 1050.0], "Low": [990.0, 995.0], "Close": [1000.0, 1040.0], "Volume": [1000, 1200]}, index=idx),
        }
        bm_df = pd.DataFrame({"Open": [100.0, 100.0], "High": [101.0, 102.0], "Low": [99.0, 99.0], "Close": [100.0, 101.0], "Volume": [1000, 1000]}, index=idx)
        fake_preds = {
            "base_date": "2026-12-20",
            "predictions": [
                {
                    "ticker": "1519", "company_name": "華城", "latest_close": 500.0, "predicted_return_pct": 3.0, "confidence_score": 0.85,
                    "horizon_predictions": {"5d": {"predicted_return_pct": 3.0, "confidence_score": 0.85}, "10d": {"predicted_return_pct": 4.2}},
                    "llm_quantized_features": {"contradiction_index": 0.2},
                    "financial_snapshot": {"tech_bias_20ma_pct": 2.0},
                },
                {
                    "ticker": "3017", "company_name": "奇鋐", "latest_close": 1000.0, "predicted_return_pct": 2.0, "confidence_score": 0.80,
                    "horizon_predictions": {"5d": {"predicted_return_pct": 2.0, "confidence_score": 0.80}, "10d": {"predicted_return_pct": 3.0}},
                    "llm_quantized_features": {"contradiction_index": 0.25},
                    "financial_snapshot": {"tech_bias_20ma_pct": 1.0},
                },
            ],
        }
        # First pass only sees up to 2026-12-18 -> queues pending orders without filling
        sub1 = {k: v.iloc[:1] for k, v in ohlcv.items()}
        l1 = update_paper_trading_ledger(predictions_bundle=fake_preds, ohlcv_override=sub1, bm_override=("0050.TW", bm_df.iloc[:1]), save_files=False)
        self.assertEqual(len(l1["trade_history"]), 0)
        self.assertIsNotNone(l1["pending_rebalance"])
        self.assertEqual(l1["pending_rebalance"]["signal_market_date"], "2026-12-18")

        # Simulate passing l1 into a temporary ledger file for day 2 (2026-12-21) execution check
        import tempfile
        from src import paper_trader as pt_mod
        with tempfile.TemporaryDirectory() as tmpd:
            tmp_json = Path(tmpd) / "ledger.json"
            tmp_md = Path(tmpd) / "report.md"
            tmp_json.write_text(json.dumps(l1, ensure_ascii=False), encoding="utf-8")
            with patch.object(pt_mod, "LEDGER_JSON_PATH", tmp_json), patch.object(pt_mod, "LEDGER_REPORT_PATH", tmp_md):
                # Re-run logic manually via ledger load (using patch on _new_empty_ledger isn't enough when ohlcv_override is set)
                with patch.object(pt_mod, "_new_empty_ledger", return_value=l1):
                    l2 = pt_mod.update_paper_trading_ledger(predictions_bundle=fake_preds, ohlcv_override=ohlcv, bm_override=("0050.TW", bm_df), save_files=False)
        self.assertGreater(len(l2["trade_history"]), 0)
        self.assertEqual(l2["trade_history"][0]["date"], "2026-12-21")
        self.assertGreaterEqual(l2["cash_ntd"], 0)
        self.assertEqual(l2["total_nav_ntd"], l2["cash_ntd"] + l2["holdings_market_value_ntd"])
        # 1519 bought at Open=505 and marked at Close=515 -> positive unrealized profit!
        self.assertGreater(l2["net_profit_ntd"], 0)
        self.assertGreater(l2["cumulative_fees_ntd"], 0)

    def test_paper_trading_ledger_artifact_schema(self) -> None:
        ledger_path = PROJECT_ROOT / "outputs" / "paper_trading_ledger.json"
        if not ledger_path.exists():
            return
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        self.assertEqual(ledger["start_date"], CHALLENGE_START_DATE)
        self.assertEqual(ledger["end_date"], CHALLENGE_END_DATE)
        self.assertEqual(ledger["initial_capital_ntd"], INITIAL_CAPITAL_NTD)
        self.assertIn(ledger["status"], {"ACTIVE", "COMPLETED"})
        self.assertIn("pending_rebalance", ledger)
        self.assertIn("daily_equity_history", ledger)


if __name__ == "__main__":
    unittest.main()
