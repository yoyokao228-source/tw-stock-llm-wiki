# 基於 LangGraph 與 LLM Wiki 知識庫之跨市場供應鏈事件推理與多維度股價預測系統

結合 **LangGraph Plan-and-Execute 工作流**、**Groq LLM 2-Hop 供應鏈 Wiki 知識圖譜** 與 **五大產業專屬 × 五週期（1日／3日／5日／兩週／一個月）XGBoost + LightGBM + SHAP 混合預測模型**，並透過 GitHub Actions 每日盤前自動執行與 GitHub Pages 零成本靜態部署。

- **線上 AI 預測戰情室**：https://yoyokao228-source.github.io/tw-stock-llm-wiki/
- **五大供應鏈入門簡報**：https://yoyokao228-source.github.io/tw-stock-llm-wiki/slides.html

---

## 系統架構

```mermaid
flowchart LR
  P["Task Planner<br/>(prompts/planner_sop.md)"] --> A["Branch A: 跨市場新聞爬蟲<br/>嚴格 <= T日 08:30:00 CST"]
  P --> B["Branch B: 15維金融特徵<br/>(FinMind + yfinance)"]
  A --> W["雙層 Markdown Wiki 編譯器<br/>(entities / chains / events)"]
  B --> W
  W --> Q["Groq LLM 2-Hop 因果推理<br/>(4維量化 + 時間衰減)"]
  Q --> M["五大產業專屬模型 × 5週期<br/>(XGBoost + LightGBM + SHAP)"]
  M --> O["GitHub Pages 靜態戰情室<br/>(圖譜瀏覽 + 期限結構 + RAG問答)"]
```

---

## 五大供應鏈與 10 檔核心標的

| 供應鏈 | 台股標的 | 對應 yfinance | 關聯美股龍頭 |
| :--- | :--- | :--- | :--- |
| 先進製程與 CoWoS 封裝 | `2330` 台積電、`3711` 日月光投控 | `2330.TW`, `3711.TW` | NVIDIA, TSMC, Broadcom |
| AI 伺服器與散熱 | `2317` 鴻海、`3017` 奇鋐 | `2317.TW`, `3017.TW` | NVIDIA, Supermicro, Dell |
| 矽光子與 CPO | `3450` 聯鈞、`3163` 波若威 | `3450.TW`, `3163.TWO` | Broadcom, Marvell, Coherent |
| 邊緣 AI 與機器人 | `2395` 研華、`2359` 所羅門 | `2395.TW`, `2359.TW` | NVIDIA, Jetson, Tesla |
| 重電與綠能儲能 | `1519` 華城、`1513` 中興電 | `1519.TW`, `1513.TW` | GE Vernova, Eaton |

---

## 19 維融合特徵與多週期預測設計

- **4 維跨市場因果量化特徵**（讀取 `prompts/quantifier_rule.md` 與 `[[雙向連結]]` 2-Hop 上下文，由 Groq LLM 輸出結構化 JSON；無金鑰或 429 限流時自動降級確定性 2-Hop 引擎）：
  1. `event_impact_score` (`-5.0 ~ +5.0`)：事件實質利多／利空衝擊強度
  2. `supply_chain_weight` (`0.0 ~ 1.0`)：供應鏈直接接單與傳導權重
  3. `contradiction_index` (`0.0 ~ 1.0`)：國內外敘事與籌碼多空分歧度
  4. `decay_horizon_days` (`1 ~ 30`)：事件影響半衰期常數 τ，視窗平均衰減權重 $\frac{1}{H}\sum_{t=0}^{H-1} e^{-t/\tau}$
- **15 維三維度金融數值特徵**（含個股因果 60 日滾動 Z-Score 標準化）：
  - **基本面 (4維)**：月營收 YoY、MoM、連增月數、PE 歷史分位數
  - **三大法人籌碼面 (5維)**：外資／投信／自營商買賣超佔量比、外資連買賣天數、三法人同向一致性
  - **技術面 (6維)**：5MA／20MA／60MA 乖離率、14日 RSI、MACD 柱狀體斜率、量比 × 14日 ATR 複合指標
- **5 種預測週期**：`1日 (隔日)`、`3日 (短線)`、`5日 (一週)`、`兩週 (10日)`、`一個月 (20日)`，各週期皆配置獨立防洩漏 Purge Gap、目標截尾比例與 SHAP 歸因。

---

## Walk-Forward 消融實驗與跨景氣回測成果

> 主消融區間：`2026-06-16 ~ 2026-12-08`（120 交易日，嚴格防未來函數 Purge Gap，含 0.25% 換倉交易成本）

### 1. 三組模型消融對照（5 日基準）

| 實驗組別 | RMSE | MAE | 方向準確率 | Macro F1 | 累積報酬率 | Sharpe | 最大回撤 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline 1: 純 15 維金融數值特徵 + XGBoost | 9.6387 | 7.2807 | 45.44% | 0.2390 | -31.67% | -0.85 | -42.84% |
| Baseline 2: 單篇新聞簡易情緒 + 15 維金融特徵 + XGBoost | 9.5606 | 7.2340 | 45.10% | 0.2439 | -39.70% | -1.13 | -48.73% |
| **Proposed: 五大產業專屬模型 + 2-Hop 因果 + 純做多優化** | **9.2424** | **6.8998** | **52.53%** | **0.3438** | **-18.23%** | -1.21 | **-24.04%** |

### 2. 跨景氣週期 NT$1,000,000 實盤模擬（純做多三重優化引擎）

> 三重優化：市場廣度動態現金降倉 ＋ 換倉保留緩衝（省稅）＋ 14 日 ATR 逆波動加權

| 景氣週期 | 交易日 | 方向準確率 | 買進持有 | 純做多優化報酬 | 100萬期末資產 | 最大回撤 | 多空對沖 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 多頭景氣期 (`2025-12-17 ~ 2026-06-15`) | 116d | 53.08% | +78.11% | **+189.91%** | NT$2,899,100 | -10.49% | +22.59% |
| 空頭修正期 (`2026-06-16 ~ 2026-12-08`) | 120d | 50.76% | -15.15% | **-26.60%** | NT$733,997 | -30.11% | -9.25% |
| **跨景氣全週期 (`2025-12-17 ~ 2026-12-08`)** | **236d** | **51.90%** | **+32.52%** | **+160.60%** | **NT$2,605,995** | **-11.85%** | **+9.29%** |

### 3. 五週期 Walk-Forward 橫向實測（120 交易日）

| 預測週期 | RMSE | MAE | 方向準確率 | 看多命中率 | 純做多優化報酬 | 100萬期末資產 | Sharpe | MaxDD |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1日 (隔日) | 4.2992 | 3.1726 | 49.78% | 45.8% | -8.02% | NT$919,791 | -0.48 | -10.67% |
| 3日 (短線) | 7.3668 | 5.4185 | 48.65% | 40.3% | -20.00% | NT$800,025 | -1.45 | -22.01% |
| 5日 (一週) | 9.2424 | 6.8998 | **52.53%** | **46.7%** | -18.23% | NT$817,653 | -1.21 | -24.04% |
| 兩週 (10日) | 12.4502 | 9.7096 | 49.54% | 44.9% | **+0.96%** | **NT$1,009,610** | **0.19** | **-8.16%** |
| 一個月 (20日) | 19.1808 | 14.9051 | 43.56% | 38.1% | -11.92% | NT$880,785 | -1.23 | -17.27% |

---

## 專案目錄結構

```text
tw-stock-llm-wiki/
├── .github/workflows/daily_wiki.yml  # 每日 08:05 CST 自動執行 LangGraph 並推送更新
├── prompts/                          # AI SOP 與量化尺規（指令層）
├── wiki_knowledge/                   # entities / chains / events 雙向連結圖譜（記憶層）
├── src/                              # 爬蟲對齊、圖譜檢索、因果量化、特徵萃取、預測、回測
├── outputs/                          # latest_predictions.json、ablation_metrics.json、報告
├── test/test_system.py               # 單元與整合測試（6 項）
├── index.html                        # AI 預測戰情室 + Wiki 圖譜瀏覽 + RAG 問答（支援免金鑰）
├── slides.html                       # 五大供應鏈新手科普簡報
└── requirements.txt                  # Python 依賴套件清單
```

---

## 本機執行方式

```bash
pip install -r requirements.txt

# 執行完整 LangGraph 跨市場預測管線
python -m src.graph_pipeline

# 執行多週期 Walk-Forward 回測與消融實驗
python -m src.backtest_ablation

# 執行單元與整合測試
python -m unittest discover -s test -p "test_*.py" -v
```

> 選配環境變數：`GROQ_API_KEY`（啟用雲端 Groq LLM 編譯與量化）、`FINMIND_TOKEN`（提升籌碼與月營收 API 額度）、`FINNHUB_API_KEY`（擴充美股新聞來源）。未設定時皆具備優雅降級備援。
