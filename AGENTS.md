# AGENTS.md — 《基於 LangGraph 與 LLM Wiki 知識庫之跨市場供應鏈事件推理與多維度股價預測系統》

## 1. 系統定位與架構規範
本專案結合 **Plan-and-Execute LangGraph 工作流**、**跨市場 2-Hop LLM Wiki 知識圖譜** 與 **XGBoost / LightGBM + SHAP 混合多維度股價預測模型**，聚焦台股五大前景供應鏈共 **10 檔核心標的**（`2330, 3711, 2317, 3017, 3450, 3163, 2395, 2359, 1519, 1513`）與對應美股龍頭動態，並維持 **GitHub Pages 純靜態零建置部署**。

---

## 2. 專案目錄架構
- `prompts/`: 靜態 AI 指令說明書（`planner_sop.md`、`wiki_compiler_sop.md`、`quantifier_rule.md`）
- `wiki_knowledge/`: 雙層 / 三類 Markdown 圖譜（`entities/`、`chains/`、`events/`，透過 `[[實體名稱]]` 建立 1-hop / 2-hop 連結）
- `src/`: 核心量化與 AI 推理管線模組
  - `config.py`: 10 檔台股標的 ↔ 美股龍頭對照表與 19 維特徵定義
  - `crawler_aligner.py`: 跨市場新聞爬蟲與嚴格 `<= T 08:30:00 CST` 防未來函數截斷過濾器
  - `wiki_graph.py`: 雙層 Markdown 編譯器與 Regex `retrieve_2hop_context(ticker)` 檢索器
  - `causal_quantifier.py`: 4 維事件量化特徵輸出（含時間衰減 $w(t)=e^{-\Delta t/\tau}$ 與 Groq 429 重試）
  - `feature_extractor.py`: FinMind + yfinance 三維度 15 維金融特徵萃取（含優雅降級備援）
  - `hybrid_predictor.py`: XGBoost/LightGBM 混合預測模型 + `shap.TreeExplainer` 可解釋性報告
  - `graph_pipeline.py`: LangGraph `StateGraph` 主工作流（平行分支扇出／扇入）
  - `backtest_ablation.py`: 過去 6 個月 (120 交易日) Walk-Forward 回測與三組消融實驗
- `outputs/`: 每日輸出 `latest_predictions.json`、`latest_report.md`、`ablation_metrics.json` 供前端讀取
- `index.html` / `slides.html`: Notion 風格戰情室（AI 預測儀表板 + 知識圖譜瀏覽器 + RAG 問答）
