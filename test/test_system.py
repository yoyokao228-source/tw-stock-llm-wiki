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


if __name__ == "__main__":
    unittest.main()
