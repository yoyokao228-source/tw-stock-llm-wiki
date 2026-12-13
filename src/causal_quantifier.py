"""
src/causal_quantifier.py
LLM 因果推理與 4 維事件量化特徵輸出器
- 讀取 prompts/quantifier_rule.md 與 2-Hop Wiki 上下文
- 保留 Groq 可用模型自動偵測 (`get_available_groq_model`) 與 HTTP 429 冷卻重試機制
- 強制輸出結構化 JSON：event_impact_score (-5~+5), supply_chain_weight (0~1), contradiction_index (0~1), decay_horizon_days (1~30)
- 若環境無 GROQ_API_KEY 或速率受限時，自動啟用確定性 2-Hop 因果詞彙＋圖譜評分備援，確保管線穩定執行
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

import numpy as np

from src.config import GROQ_API_KEY, PROMPTS_DIR, SUPPLY_CHAIN_TARGETS
from src.wiki_graph import retrieve_2hop_context


def get_available_groq_model(api_key: str) -> str:
    """自動向 Groq 查詢目前帳號可用的最新對話模型（保留原專案優勢機制）"""
    url = "https://api.groq.com/openai/v1/models"
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    excluded = ("whisper", "guard", "tts", "playai", "orpheus", "compound")
    candidates = [
        m["id"]
        for m in data.get("data", [])
        if m.get("id") and not any(k in m["id"].lower() for k in excluded)
    ]
    if not candidates:
        raise RuntimeError("Groq 帳號下找不到可用的對話模型！")

    preferences = ["llama-4", "70b", "qwen", "gpt-oss", "32b", "llama-3.1-8b-instant"]
    for pref in preferences:
        for mid in candidates:
            if pref in mid.lower():
                return mid
    return candidates[0]


def call_groq_quantifier(api_key: str, model_id: str, prompt: str) -> dict:
    """呼叫 Groq Chat Completions API（含 HTTP 429 30 秒自動冷卻重試）"""
    url = "https://api.groq.com/openai/v1/chat/completions"
    payload = {
        "model": model_id,
        "messages": [
            {
                "role": "system",
                "content": "你是量化金融因果推理專家，請嚴格依據評分尺規只輸出合法 JSON 物件。",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.15,
        "response_format": {"type": "json_object"},
    }

    for attempt in range(3):
        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                result = json.loads(resp.read().decode("utf-8"))
            raw_text = result["choices"][0]["message"]["content"].strip()
            raw_text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text)
            return json.loads(raw_text)
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="ignore")
            if exc.code == 429 and attempt < 2:
                print(f"  -> [causal_quantifier] Groq HTTP 429 限流，等待 30 秒後重試（第 {attempt + 1} 次）...")
                time.sleep(30)
                continue
            raise RuntimeError(f"Groq HTTP {exc.code}: {err_body}")


def _sanitize_quantized_output(raw: Dict[str, Any], target_ticker: str) -> Dict[str, Any]:
    target = SUPPLY_CHAIN_TARGETS[target_ticker]
    impact = float(np.clip(float(raw.get("event_impact_score", 0.0)), -5.0, 5.0))
    weight = float(np.clip(float(raw.get("supply_chain_weight", 0.5)), 0.0, 1.0))
    contra = float(np.clip(float(raw.get("contradiction_index", 0.25)), 0.0, 1.0))
    decay = int(np.clip(int(round(float(raw.get("decay_horizon_days", 7)))), 1, 30))

    summary = str(raw.get("causal_chain_summary") or "").strip()
    if not summary:
        summary = f"[[{target.us_leaders[0]}]] ──► [[{target.chain_name}]] ──► [[{target.ticker}_{target.company_name}]]"
    risk_note = str(raw.get("risk_note") or "").strip() or "需持續觀察美股龍頭資本支出、上游交期瓶頸及短線漲多修正風險。"

    return {
        "event_impact_score": round(impact, 2),
        "supply_chain_weight": round(weight, 2),
        "contradiction_index": round(contra, 2),
        "decay_horizon_days": decay,
        "causal_chain_summary": summary,
        "risk_note": risk_note,
    }


def _deterministic_2hop_quantify(
    ticker: str,
    context_text: str,
    hop_summary: Dict[str, Any],
    ticker_articles: Optional[List[dict]] = None,
) -> Dict[str, Any]:
    """無 Groq 金鑰或遭遇 API 限制時，基於 2-Hop Wiki 圖譜與雙向連結結構之確定性量化推理備援"""
    target = SUPPLY_CHAIN_TARGETS[ticker]
    text_pool = context_text
    if ticker_articles:
        text_pool += "\n" + "\n".join(
            f"{a.get('title', '')} {a.get('summary', '')}" for a in ticker_articles[:8]
        )

    lower = text_pool.lower()
    bull_terms = (
        ("滿載", 1.2), ("歷史新高", 1.3), ("創次高", 0.9), ("年增", 0.8),
        ("擴產", 1.0), ("大單", 1.2), ("訂單滿載", 1.4), ("2030", 1.1),
        ("放量", 1.0), ("送樣", 0.8), ("受惠", 0.7), ("bullish", 1.0),
        ("gb200", 0.8), ("gb300", 0.8), ("6.4t", 0.9), ("record", 0.9), ("demand", 0.6),
    )
    bear_terms = (
        ("跌停", 1.5), ("重挫", 1.3), ("崩跌", 1.4), ("停擺", 1.2),
        ("缺料", 0.9), ("疑慮", 0.8), ("賣壓", 0.9), ("出口管制", 1.0),
        ("風險", 0.5), ("悲觀", 0.6), ("bearish", 1.0), ("shortage", 0.8), ("warning", 0.7),
    )

    bull_score = sum(w for term, w in bull_terms if term in lower)
    bear_score = sum(w for term, w in bear_terms if term in lower)

    # 計算淨事件衝擊強度 [-5.0, +5.0]
    raw_net = (bull_score - bear_score) * 0.52
    impact = float(np.clip(raw_net, -5.0, 5.0))

    # 依據個股直接提及頻率與美股 1-hop/2-hop 關聯決定供應鏈權重 [0.0, 1.0]
    direct_mentions = text_pool.count(target.company_name) + text_pool.count(ticker)
    hop_count = len(hop_summary.get("hop1_nodes", [])) + len(hop_summary.get("hop2_nodes", []))
    if direct_mentions >= 3:
        weight = min(0.95, 0.78 + 0.015 * min(hop_count, 10))
    elif direct_mentions >= 1:
        weight = min(0.82, 0.62 + 0.015 * min(hop_count, 10))
    else:
        weight = 0.52

    # 矛盾度由正向訊號與負向訊號的平衡比率與顯式矛盾標記決定
    denom = bull_score + bear_score + 0.5
    balance = (2.0 * min(bull_score, bear_score)) / denom
    contradiction = balance * 0.72
    if "高分歧" in text_pool:
        contradiction = max(contradiction, 0.68)
    elif "中度分歧" in text_pool:
        contradiction = max(contradiction, 0.32)
    contradiction = float(np.clip(contradiction, 0.08, 0.92))

    # 影響衰減週期：產能擴張、長約與世代升級對應較長 τ
    long_horizon_kws = ("2030", "2029", "擴產", "長約", "n2", "2奈米", "gb200", "cpo", "強韌電網")
    horizon_hits = sum(1 for k in long_horizon_kws if k in lower)
    decay_days = int(np.clip(5 + horizon_hits * 3 + int(abs(impact)), 4, 24))

    us_lead = target.us_leaders[0]
    if impact >= 1.5 and contradiction < 0.45:
        chain_desc = f"[[{us_lead}]] 與終端需求擴張 ──► [[{target.chain_name}]] 產能吃緊與訂單能見度提升 ──► [[{ticker}_{target.company_name}]] 具實質基本面支撐"
        risk_desc = "留意短期技術面漲多乖離與上游零組件交期變化；若美股龍頭資本支出轉向恐使預期修正。"
    elif contradiction >= 0.45:
        chain_desc = f"[[{us_lead}]] 中長期技術趨勢推進 ──► [[{target.chain_name}]] 資本支出與估值劇烈分歧 ──► [[{ticker}_{target.company_name}]] 多空敘事拉鋸"
        risk_desc = f"矛盾度偏高（{contradiction:.2f}）：產業擴產敘事與短期籌碼賣壓／估值修正出現背離，建議控管部位槓桿。"
    else:
        chain_desc = f"[[{us_lead}]] 產業動態平穩 ──► [[{target.chain_name}]] 漸進傳導 ──► [[{ticker}_{target.company_name}]] 維持觀察"
        risk_desc = "目前無極端單邊催化事件，表現將主要受大盤資金流與法人籌碼連續性牽動。"

    return _sanitize_quantized_output(
        {
            "event_impact_score": impact,
            "supply_chain_weight": weight,
            "contradiction_index": contradiction,
            "decay_horizon_days": decay_days,
            "causal_chain_summary": chain_desc,
            "risk_note": risk_desc,
        },
        ticker,
    )


class CausalQuantifier:
    """跨市場 2-Hop Wiki 因果推理與 4 維事件特徵量化器"""

    def __init__(self, use_llm: bool = True) -> None:
        self.use_llm = use_llm
        self.api_key = os.environ.get("GROQ_API_KEY", "").strip() or GROQ_API_KEY
        self._model_id: Optional[str] = None
        if self.use_llm and self.api_key:
            try:
                self._model_id = get_available_groq_model(self.api_key)
            except Exception:
                self._model_id = None
        rule_path = PROMPTS_DIR / "quantifier_rule.md"
        self.rulebook = rule_path.read_text(encoding="utf-8") if rule_path.exists() else ""

    def quantify_ticker(
        self,
        ticker: str,
        base_date: str,
        wiki_context: Optional[Dict[str, Any]] = None,
        ticker_articles: Optional[List[dict]] = None,
    ) -> Dict[str, Any]:
        ctx = wiki_context or retrieve_2hop_context(ticker)
        target = SUPPLY_CHAIN_TARGETS[ticker]

        if self._model_id and self.api_key:
            news_snippet = ""
            if ticker_articles:
                news_snippet = json.dumps(
                    [
                        {
                            "title": a.get("title"),
                            "region": a.get("region"),
                            "published_at": a.get("published_at"),
                            "source": a.get("source"),
                        }
                        for a in ticker_articles[:6]
                    ],
                    ensure_ascii=False,
                )
            prompt = f"""請閱讀《量化評分尺規》與目標個股的「2-Hop Wiki 知識圖譜上下文」，針對基準日 {base_date} 進行因果推理並輸出 4 維量化特徵。

=== quantifier_rule.md ===
{self.rulebook[:2400]}

=== 目標標的 ===
台股：{ticker} {target.company_name}（供應鏈：[[{target.chain_name}]]，關聯美股：{target.us_leaders}）

=== 2-Hop Wiki 圖譜上下文 ===
{ctx.get('context_text', '')[:5000]}

=== 最新時差對齊新聞（<= {base_date} 08:30 CST）===
{news_snippet}

請嚴格回傳 JSON 物件，必須包含欄位：event_impact_score, supply_chain_weight, contradiction_index, decay_horizon_days, causal_chain_summary (含 [[實體]] 雙向連結), risk_note。"""
            try:
                llm_out = call_groq_quantifier(self.api_key, self._model_id, prompt)
                sanitized = _sanitize_quantized_output(llm_out, ticker)
                sanitized["quantifier_engine"] = f"groq:{self._model_id}"
                return sanitized
            except Exception as exc:
                print(f"[causal_quantifier] {ticker} Groq 呼叫降級為確定性 2-Hop 引擎：{exc}")

        out = _deterministic_2hop_quantify(
            ticker=ticker,
            context_text=ctx.get("context_text", ""),
            hop_summary=ctx.get("hop_summary", {}),
            ticker_articles=ticker_articles,
        )
        out["quantifier_engine"] = "deterministic_2hop_fallback"
        return out


if __name__ == "__main__":
    cq = CausalQuantifier(use_llm=True)
    for tk in SUPPLY_CHAIN_TARGETS:
        q = cq.quantify_ticker(tk, base_date="2026-12-12")
        print(
            f"[{tk}] impact={q['event_impact_score']:+.2f} weight={q['supply_chain_weight']:.2f} "
            f"contra={q['contradiction_index']:.2f} tau={q['decay_horizon_days']}d ({q['quantifier_engine']})"
        )
