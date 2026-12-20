"""
src/graph_pipeline.py
LangGraph StateGraph 完整 Plan-and-Execute 狀態機工作流主程式
拓撲結構 (對齊規格 2.7)：
  START
    └──► task_planner (讀取 planner_sop.md 與展開 10 檔標的/美股龍頭/08:30 CST 切點)
           ├──► crawl_and_align (平行分支 A: 跨市場爬蟲 + 時差對齊 + 去重)
           └──► extract_financial_features (平行分支 B: FinMind + yfinance 15 維特徵萃取)
                  └──► compile_wiki_knowledge (增量編譯雙層 Markdown 圖譜)
                         └──► quantify_2hop_causal (2-Hop 檢索 + LLM/確定性 4 維事件量化)
                                └──► predict_and_explain_shap (XGBoost/LightGBM + SHAP 歸因)
                                       └──► export_outputs (outputs/latest_predictions.json + 報告 + manifest)
"""
from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Dict, List, Optional, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

from src.causal_quantifier import CausalQuantifier
from src.config import (
    OUTPUTS_DIR,
    PROMPTS_DIR,
    SUPPLY_CHAIN_TARGETS,
    TW_TZ,
    ensure_project_dirs,
)
from src.crawler_aligner import parse_cutoff_datetime, run_cross_market_crawl_and_align
from src.feature_extractor import FinancialFeatureExtractor, fetch_us_leaders_returns
from src.hybrid_predictor import HybridStockPredictor, save_predictions_bundle
from src.paper_trader import update_paper_trading_ledger
from src.wiki_graph import compile_wiki_incrementally, retrieve_2hop_context


class PipelineState(TypedDict, total=False):
    base_date: str
    cutoff_cst: str
    use_live_rss: bool
    use_llm: bool
    target_tickers: List[str]
    planner_sop_loaded: bool
    aligned_news: Dict[str, Any]
    financial_datasets: Dict[str, pd.DataFrame]
    financial_meta: Dict[str, Dict[str, str]]
    us_closes: pd.DataFrame
    wiki_compile_result: Dict[str, Any]
    wiki_contexts: Dict[str, Dict[str, Any]]
    quantized_events: Dict[str, Dict[str, Any]]
    predictions: List[Dict[str, Any]]
    output_paths: Dict[str, str]


def node_task_planner(state: PipelineState) -> PipelineState:
    ensure_project_dirs()
    sop_path = PROMPTS_DIR / "planner_sop.md"
    sop_ok = sop_path.exists() and len(sop_path.read_text(encoding="utf-8")) > 100
    date_str, cutoff_dt = parse_cutoff_datetime(state.get("base_date"))
    tickers = state.get("target_tickers") or list(SUPPLY_CHAIN_TARGETS.keys())
    print(f"[Task Planner] base_date={date_str} | cutoff={cutoff_dt.strftime('%Y-%m-%d %H:%M:%S CST')} | targets={len(tickers)}")
    return {
        "base_date": date_str,
        "cutoff_cst": cutoff_dt.strftime("%Y-%m-%d %H:%M:%S CST"),
        "planner_sop_loaded": sop_ok,
        "target_tickers": tickers,
    }


def node_crawl_and_align(state: PipelineState) -> PipelineState:
    aligned = run_cross_market_crawl_and_align(
        base_date=state["base_date"],
        use_live_rss=state.get("use_live_rss", True),
        save_raw=True,
    )
    print(f"[Branch A: Crawl & Align] aligned={aligned['total_aligned_articles']} articles (cutoff <= {aligned['cutoff_cst']})")
    return {"aligned_news": aligned}


def node_extract_financial_features(state: PipelineState) -> PipelineState:
    extractor = FinancialFeatureExtractor()
    base_date = state["base_date"]
    datasets: Dict[str, pd.DataFrame] = {}
    meta_map: Dict[str, Dict[str, str]] = {}

    all_us = sorted({u for tk in state["target_tickers"] for u in SUPPLY_CHAIN_TARGETS[tk].us_tickers})
    us_closes = fetch_us_leaders_returns(all_us, end_date=base_date)

    for tk in state["target_tickers"]:
        df_hist, meta = extractor.extract_historical_dataset(tk, end_date=base_date)
        datasets[tk] = df_hist
        meta_map[tk] = meta

    print(f"[Branch B: 15D Features] extracted datasets for {len(datasets)} tickers & {len(all_us)} US leaders")
    return {
        "financial_datasets": datasets,
        "financial_meta": meta_map,
        "us_closes": us_closes,
    }


def node_compile_wiki(state: PipelineState) -> PipelineState:
    res = compile_wiki_incrementally(
        aligned_news=state["aligned_news"],
        base_date=state["base_date"],
        use_llm=state.get("use_llm", True),
    )
    print(f"[Wiki Compiler] updated {len(res['updated_files'])} nodes via {res['llm_used']}")
    return {"wiki_compile_result": res}


def node_quantify_2hop_causal(state: PipelineState) -> PipelineState:
    quantifier = CausalQuantifier(use_llm=state.get("use_llm", True))
    base_date = state["base_date"]
    ticker_news = state["aligned_news"].get("ticker_news", {})

    contexts: Dict[str, Dict[str, Any]] = {}
    quantized: Dict[str, Dict[str, Any]] = {}
    for tk in state["target_tickers"]:
        ctx = retrieve_2hop_context(tk)
        contexts[tk] = ctx
        quantized[tk] = quantifier.quantify_ticker(
            ticker=tk,
            base_date=base_date,
            wiki_context=ctx,
            ticker_articles=ticker_news.get(tk, []),
        )
    print(f"[2-Hop Causal Quantifier] quantified {len(quantized)} tickers")
    return {"wiki_contexts": contexts, "quantized_events": quantized}


def node_predict_and_explain_shap(state: PipelineState) -> PipelineState:
    predictor = HybridStockPredictor()
    base_date = state["base_date"]
    predictions: List[Dict[str, Any]] = []
    for tk in state["target_tickers"]:
        pred = predictor.predict_ticker(
            ticker=tk,
            base_date=base_date,
            event_features=state["quantized_events"][tk],
            wiki_context=state["wiki_contexts"][tk],
            fin_dataset=state["financial_datasets"][tk],
            us_closes=state.get("us_closes"),
        )
        predictions.append(pred)
    print(f"[Hybrid Predictor + SHAP] generated {len(predictions)} predictions")
    return {"predictions": predictions}


def node_export_outputs(state: PipelineState) -> PipelineState:
    ensure_project_dirs()
    base_date = state["base_date"]
    predictions = state["predictions"]

    # 若已產出消融實驗與個股歷史準確度指標，則一併寫入供前端展示
    ablation_path = OUTPUTS_DIR / "ablation_metrics.json"
    if ablation_path.exists():
        try:
            abl = json.loads(ablation_path.read_text(encoding="utf-8"))
            acc_map = abl.get("ticker_accuracy", {})
            for p in predictions:
                if p.get("ticker") in acc_map:
                    p["historical_accuracy"] = acc_map[p["ticker"]]
        except Exception:
            pass

    latest_json = save_predictions_bundle(predictions, base_date)

    # 同步更新三個月前瞻實盤模擬帳本（零未來函數：僅收盤/開盤後撮合與結算）
    try:
        pred_bundle = json.loads(latest_json.read_text(encoding="utf-8"))
        ledger = update_paper_trading_ledger(predictions_bundle=pred_bundle)
        print(
            f"[Paper Trader] status={ledger['status']} | NAV=NT${ledger['total_nav_ntd']:,} "
            f"({ledger['net_profit_rate_pct']:+.2f}%)"
        )
    except Exception as exc:
        print(f"[Paper Trader] 警告：更新模擬帳本略過 ({exc})")

    # 彙整綜合 Markdown 日報至 outputs/latest_report.md (含多週期 1日/3日/5日/兩週/一個月 預測對照)
    def _fmt_h(pred_obj: Dict[str, Any], h_key: str) -> str:
        hp = pred_obj.get("horizon_predictions", {}).get(h_key)
        if not hp:
            return f"`{pred_obj.get('predicted_return_pct', 0.0):+.2f}%`" if h_key == "5d" else "-"
        return f"`{hp['predicted_return_pct']:+.2f}%` ({hp['predicted_direction'][:4]})"

    summary_rows = [
        f"| {p['ticker']} {p['company_name']} | {p['chain_name']} | {p['latest_close']:.2f} | "
        f"{_fmt_h(p, '1d')} | {_fmt_h(p, '3d')} | {_fmt_h(p, '5d')} | {_fmt_h(p, '10d')} | {_fmt_h(p, '20d')} | "
        f"{p['confidence_score']:.0%} | {p['llm_quantized_features']['event_impact_score']:+.2f} |"
        for p in sorted(predictions, key=lambda x: x["predicted_return_pct"], reverse=True)
    ]
    report_md = (
        f"# 跨市場供應鏈事件推理與多週期股價預測日報 ({base_date})\n\n"
        f"- **截止對齊時間**：`{state.get('cutoff_cst')}`\n"
        f"- **預測週期**：1日 / 3日 / 5日 / 兩週 (10日) / 一個月 (20日)\n"
        f"- **Wiki 更新節點數**：`{len(state.get('wiki_compile_result', {}).get('updated_files', []))}`\n\n"
        f"| 標的 | 供應鏈 | 收盤價 | 1日 | 3日 | 5日 | 兩週 (10日) | 一個月 (20日) | 信心度 | 事件衝擊 |\n"
        f"| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
        + "\n".join(summary_rows)
        + "\n\n---\n\n"
        + "\n\n---\n\n".join(p["reasoning_report_md"] for p in predictions)
    )
    report_path = OUTPUTS_DIR / "latest_report.md"
    report_path.write_text(report_md, encoding="utf-8")

    # 輸出全 19 維 + 圖譜摘要給前端快速讀取
    graph_snapshot = {
        "updated_at": datetime.now(TW_TZ).strftime("%Y-%m-%d %H:%M:%S CST"),
        "base_date": base_date,
        "tickers": {
            p["ticker"]: p.get("wiki_hop_summary", {}) for p in predictions
        },
    }
    graph_path = OUTPUTS_DIR / "wiki_graph_index.json"
    graph_path.write_text(json.dumps(graph_snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"[Export Outputs] saved {latest_json}, {report_path}, {graph_path}")
    return {
        "output_paths": {
            "latest_predictions": str(latest_json),
            "latest_report": str(report_path),
            "wiki_graph_index": str(graph_path),
        }
    }


def build_langgraph_app():
    """建構完整 LangGraph StateGraph (含 Task Planner 平行分支扇出與扇入)"""
    builder = StateGraph(PipelineState)
    builder.add_node("task_planner", node_task_planner)
    builder.add_node("crawl_and_align", node_crawl_and_align)
    builder.add_node("extract_financial_features", node_extract_financial_features)
    builder.add_node("compile_wiki_knowledge", node_compile_wiki)
    builder.add_node("quantify_2hop_causal", node_quantify_2hop_causal)
    builder.add_node("predict_and_explain_shap", node_predict_and_explain_shap)
    builder.add_node("export_outputs", node_export_outputs)

    builder.add_edge(START, "task_planner")
    # 平行分支扇出
    builder.add_edge("task_planner", "crawl_and_align")
    builder.add_edge("task_planner", "extract_financial_features")
    # 平行分支扇入彙整至 Wiki 知識編譯器
    builder.add_edge(["crawl_and_align", "extract_financial_features"], "compile_wiki_knowledge")
    builder.add_edge("compile_wiki_knowledge", "quantify_2hop_causal")
    builder.add_edge("quantify_2hop_causal", "predict_and_explain_shap")
    builder.add_edge("predict_and_explain_shap", "export_outputs")
    builder.add_edge("export_outputs", END)
    return builder.compile()


def run_pipeline(
    base_date: Optional[str] = None,
    use_live_rss: bool = True,
    use_llm: bool = True,
) -> PipelineState:
    app = build_langgraph_app()
    init_state: PipelineState = {
        "use_live_rss": use_live_rss,
        "use_llm": use_llm,
    }
    if base_date:
        init_state["base_date"] = base_date
    return app.invoke(init_state)


if __name__ == "__main__":
    final_state = run_pipeline(use_live_rss=True, use_llm=True)
    print("\n=== LangGraph Pipeline 執行完畢 ===")
    for p in final_state.get("predictions", []):
        print(
            f"  {p['ticker']} {p['company_name']}: {p['predicted_return_pct']:+.2f}% "
            f"[{p['predicted_direction']}] conf={p['confidence_score']:.2f}"
        )
