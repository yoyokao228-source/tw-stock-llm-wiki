r"""
src/wiki_graph.py
雙層 Markdown 編譯器 + Regex 1-Hop / 2-Hop [[雙向連結]] 圖譜檢索器
- 寫入規範：讀取 prompts/wiki_compiler_sop.md，增量寫入 wiki_knowledge/entities/, chains/, events/
- 圖譜檢索：實作 retrieve_2hop_context(ticker)，以 r"\[\[(.*?)\]\]" 進行 1-hop / 2-hop 關聯上下文組裝
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.config import (
    CHAIN_NAMES,
    GROQ_API_KEY,
    PROMPTS_DIR,
    SUPPLY_CHAIN_TARGETS,
    TW_TZ,
    US_LEADER_MAP,
    WIKI_CHAINS_DIR,
    WIKI_DIR,
    WIKI_ENTITIES_DIR,
    WIKI_EVENTS_DIR,
    ensure_project_dirs,
)
from src.migrate_wiki import update_manifest

LINK_PATTERN = re.compile(r"\[\[(.*?)\]\]")


def _extract_links(text: str) -> List[str]:
    seen = set()
    ordered: List[str] = []
    for raw in LINK_PATTERN.findall(text or ""):
        token = raw.strip()
        if token and token not in seen:
            seen.add(token)
            ordered.append(token)
    return ordered


def _build_node_index() -> Dict[str, Path]:
    """建立正規化實體名稱 -> .md 檔案路徑對照索引，供 1-hop/2-hop 解析使用"""
    index: Dict[str, Path] = {}
    for folder in (WIKI_ENTITIES_DIR, WIKI_CHAINS_DIR, WIKI_EVENTS_DIR):
        if not folder.exists():
            continue
        for md_path in sorted(folder.glob("*.md")):
            stem = md_path.stem
            keys = {
                stem,
                stem.lower(),
                stem.replace(" ", "_").lower(),
                stem.replace("_", " ").lower(),
            }
            # 若為 2330_台積電 格式，同步支援 [[台積電]] 與 [[2330]] 別名檢索
            if "_" in stem:
                left, right = stem.split("_", 1)
                keys.add(left.lower())
                keys.add(right.lower())
            for k in keys:
                index.setdefault(k, md_path)

    # 補充 Config 顯式映射
    for tk, target in SUPPLY_CHAIN_TARGETS.items():
        p = WIKI_ENTITIES_DIR / target.entity_filename
        if p.exists():
            index[target.company_name.lower()] = p
            index[tk.lower()] = p
            index[f"{tk}_{target.company_name}".lower()] = p
        cp = WIKI_CHAINS_DIR / target.chain_filename
        if cp.exists():
            index[target.chain_name.lower()] = cp

    for leader, _sym in US_LEADER_MAP.items():
        up = WIKI_ENTITIES_DIR / f"{leader.replace(' ', '_')}.md"
        if up.exists():
            index[leader.lower()] = up
    index["nvidia"] = WIKI_ENTITIES_DIR / "NVIDIA.md"
    return index


def resolve_node_path(link_name: str, node_index: Optional[Dict[str, Path]] = None) -> Optional[Path]:
    idx = node_index if node_index is not None else _build_node_index()
    clean = link_name.strip()
    for candidate in (clean, clean.lower(), clean.replace(" ", "_").lower(), clean.replace("_", " ").lower()):
        if candidate in idx and idx[candidate].exists():
            return idx[candidate]
    return None


def retrieve_2hop_context(ticker: str, max_chars_per_node: int = 1800) -> Dict[str, Any]:
    r"""
    實作規格 2.3：使用 Regex `\[\[(.*?)\]\]` 解析目標個股 .md 內的連結，
    自動讀取 1-hop 與 2-hop 關聯節點內容並組裝為 LLM 推理上下文與圖譜結構。
    """
    ensure_project_dirs()
    target = SUPPLY_CHAIN_TARGETS[ticker]
    node_index = _build_node_index()

    root_path = WIKI_ENTITIES_DIR / target.entity_filename
    if not root_path.exists():
        return {
            "ticker": ticker,
            "context_text": "",
            "hop_summary": {"hop1_nodes": [], "hop2_nodes": [], "edges": []},
        }

    root_text = root_path.read_text(encoding="utf-8")
    visited_paths = {root_path.resolve()}
    edges: List[Dict[str, Any]] = []

    hop1_paths: List[Tuple[str, Path]] = []
    for tok in _extract_links(root_text):
        p = resolve_node_path(tok, node_index)
        if p and p.resolve() not in visited_paths:
            visited_paths.add(p.resolve())
            hop1_paths.append((tok, p))
            edges.append({"source": root_path.stem, "target": p.stem, "hop": 1, "label": tok})

    # 確保至少連結到所屬供應鏈節點與首個美股龍頭
    chain_path = WIKI_CHAINS_DIR / target.chain_filename
    if chain_path.exists() and chain_path.resolve() not in visited_paths:
        visited_paths.add(chain_path.resolve())
        hop1_paths.append((target.chain_name, chain_path))
        edges.append({"source": root_path.stem, "target": chain_path.stem, "hop": 1, "label": target.chain_name})

    hop2_paths: List[Tuple[str, Path]] = []
    hop1_texts: Dict[str, str] = {}
    for _tok, p1 in hop1_paths[:6]:
        txt1 = p1.read_text(encoding="utf-8")
        hop1_texts[p1.stem] = txt1
        for tok2 in _extract_links(txt1):
            p2 = resolve_node_path(tok2, node_index)
            if p2:
                edges.append({"source": p1.stem, "target": p2.stem, "hop": 2, "label": tok2})
                if p2.resolve() not in visited_paths and len(hop2_paths) < 8:
                    visited_paths.add(p2.resolve())
                    hop2_paths.append((tok2, p2))

    # 組裝 0-Hop -> 1-Hop -> 2-Hop 上下文
    sections = [
        f"### [0-Hop 目標個股節點] {root_path.stem}\n{root_text[:max_chars_per_node]}",
    ]
    for _tok, p1 in hop1_paths[:6]:
        sections.append(f"### [1-Hop 關聯節點] {p1.stem} ({p1.parent.name})\n{hop1_texts[p1.stem][:max_chars_per_node]}")
    for _tok2, p2 in hop2_paths[:6]:
        txt2 = p2.read_text(encoding="utf-8")
        sections.append(f"### [2-Hop 擴散事件/同業節點] {p2.stem} ({p2.parent.name})\n{txt2[:1200]}")

    return {
        "ticker": ticker,
        "root_node": root_path.stem,
        "context_text": "\n\n---\n\n".join(sections),
        "hop_summary": {
            "root": root_path.stem,
            "hop1_nodes": [p.stem for _, p in hop1_paths[:6]],
            "hop2_nodes": [p.stem for _, p in hop2_paths[:6]],
            "edges": edges[:24],
        },
    }


def _heuristic_stance(articles: List[dict]) -> Tuple[str, str]:
    pos_words = ("創高", "滿載", "擴產", "大單", "上修", "強勁", "成長", "受惠", "surge", "record", "beats", "boost", "expand", "demand")
    neg_words = ("跌停", "重挫", "缺料", "風險", "砍單", "停擺", "遞延", "質疑", "slump", "shortage", "delay", "drop", "ban", "warning")
    pos_hits = 0
    neg_hits = 0
    for a in articles:
        txt = f"{a.get('title', '')} {a.get('summary', '')}".lower()
        if any(w in txt for w in pos_words):
            pos_hits += 1
        if any(w in txt for w in neg_words):
            neg_hits += 1
    if pos_hits > 0 and neg_hits > 0:
        return "MIXED", f"[中度分歧] — 正向成長題材 ({pos_hits}則) 與估值/風險雜音 ({neg_hits}則) 並存。"
    if pos_hits > neg_hits:
        return "BULLISH", "[低分歧] — 跨市場產業動態與營收擴張敘事大致同向。"
    if neg_hits > pos_hits:
        return "BEARISH", "[中度分歧] — 短期利空或供應鏈風險雜音升溫。"
    return "MIXED", "[低分歧] — 屬例行性產業追蹤動態。"


def _prepend_section_under_title(md_path: Path, header_line: str, date_str: str, new_block: str) -> None:
    if md_path.exists():
        existing = md_path.read_text(encoding="utf-8")
    else:
        existing = f"{header_line}\n\n"
    if f"## {date_str}" in existing:
        # 今日已更新則保持冪等不重複寫入同日頭條區塊
        return
    lines = existing.splitlines()
    title_idx = next((i for i, ln in enumerate(lines) if ln.startswith("# ")), -1)
    insert_at = title_idx + 1
    while insert_at < len(lines) and not lines[insert_at].startswith("## "):
        insert_at += 1
    updated = "\n".join(lines[:insert_at]) + f"\n\n## {date_str}\n\n{new_block.strip()}\n\n" + "\n".join(lines[insert_at:])
    md_path.write_text(updated.strip() + "\n", encoding="utf-8")


def _call_groq_compiler(api_key: str, model_id: str, prompt: str) -> Optional[dict]:
    url = "https://api.groq.com/openai/v1/chat/completions"
    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": "你是台股跨市場供應鏈知識圖譜編譯器，請嚴格只回傳合法 JSON。"},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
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
                    "User-Agent": "Mozilla/5.0",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw = data["choices"][0]["message"]["content"].strip()
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
            return json.loads(raw)
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < 2:
                time.sleep(15)
                continue
            return None
        except Exception:
            return None
    return None


def compile_wiki_incrementally(
    aligned_news: Dict[str, Any],
    base_date: str,
    use_llm: bool = True,
) -> Dict[str, Any]:
    """
    依據 prompts/wiki_compiler_sop.md 增量編譯當日對齊新聞至 entities/, chains/, events/
    並自動更新 manifest.json。
    """
    ensure_project_dirs()
    sop_path = PROMPTS_DIR / "wiki_compiler_sop.md"
    sop_text = sop_path.read_text(encoding="utf-8") if sop_path.exists() else ""

    api_key = os.environ.get("GROQ_API_KEY", "").strip() or GROQ_API_KEY
    model_id = None
    if use_llm and api_key:
        try:
            from src.causal_quantifier import get_available_groq_model

            model_id = get_available_groq_model(api_key)
        except Exception:
            model_id = None

    updated_files: List[str] = []
    sectors = aligned_news.get("sectors", {})
    ticker_news = aligned_news.get("ticker_news", {})

    # 1) 更新 5 大供應鏈節點 (chains/) 與跨公司專題事件 (events/)
    for chain_name in CHAIN_NAMES:
        arts = sectors.get(chain_name, [])[:8]
        if not arts:
            continue
        chain_targets = [t for t in SUPPLY_CHAIN_TARGETS.values() if t.chain_name == chain_name]
        tw_tags = " / ".join(f"[[{t.ticker}_{t.company_name}]]" for t in chain_targets)
        us_tags = " / ".join(f"[[{u}]]" for t in chain_targets[:1] for u in t.us_leaders)
        stance, contra_note = _heuristic_stance(arts)

        compiled_block = ""
        if model_id and api_key:
            slim = [{"title": a.get("title"), "region": a.get("region"), "at": a.get("published_at"), "src": a.get("source")} for a in arts]
            prompt = (
                f"依據以下編譯規範（摘要）：\n{sop_text[:1200]}\n\n"
                f"請針對供應鏈「{chain_name}」（台股：{tw_tags}、美股：{us_tags}）在 {base_date} <= 08:30 CST 的跨市場新聞：\n"
                f"{json.dumps(slim, ensure_ascii=False)}\n\n"
                f"回傳合法 JSON：{{\"event_title\": \"精簡事件標題\", \"markdown_block\": \"含時間戳記(CST)、多空立場標記、供應鏈傳導方向([[實體]]箭頭)、矛盾資訊標記與事件概述的繁中 Markdown 段落\"}}"
            )
            ai_res = _call_groq_compiler(api_key, model_id, prompt)
            if ai_res and ai_res.get("markdown_block"):
                ev_title = ai_res.get("event_title", f"{chain_name} 跨市場動態")
                compiled_block = f"### {ev_title}\n\n{ai_res['markdown_block']}"

        if not compiled_block:
            bullets = "\n".join(
                f"  - [{a.get('region', 'TW')}] **{a.get('title', '')}**（{a.get('source', '')}, `{a.get('published_at', '')}`）"
                for a in arts[:5]
            )
            compiled_block = (
                f"### 跨市場供應鏈增量動態追蹤 ({base_date})\n"
                f"- **時間戳記 (CST)**：{base_date} 08:30 (<= 08:30 CST 已驗證)\n"
                f"- **多空立場標記**：[{stance}]\n"
                f"- **供應鏈傳導方向**：{us_tags} ──► [[{chain_name}]] ──► {tw_tags}\n"
                f"- **矛盾資訊標記**：{contra_note}\n"
                f"- **關鍵跨市場新聞摘要**：\n{bullets}\n"
            )

        chain_md = WIKI_CHAINS_DIR / f"{chain_name}.md"
        _prepend_section_under_title(chain_md, f"# {chain_name}", base_date, compiled_block)
        updated_files.append(f"chains/{chain_md.name}")

        # 同步寫入/更新當日跨公司事件專題檔
        safe_chain = re.sub(r'[\\/*?:"<>|\s]+', "", chain_name)
        event_md = WIKI_EVENTS_DIR / f"{base_date}_{safe_chain}跨市場事件.md"
        if not event_md.exists():
            event_md.write_text(
                f"# {base_date} {chain_name} 跨市場事件追蹤\n\n{compiled_block.strip()}\n",
                encoding="utf-8",
            )
            updated_files.append(f"events/{event_md.name}")

    # 2) 增量更新 10 檔台股個股節點 (entities/)
    for tk, target in SUPPLY_CHAIN_TARGETS.items():
        arts = ticker_news.get(tk, [])[:5]
        if not arts:
            continue
        stance, contra_note = _heuristic_stance(arts)
        us_tags = " / ".join(f"[[{u}]]" for u in target.us_leaders)
        bullets = "\n".join(
            f"  - [{a.get('region', 'TW')}] {a.get('title', '')} (`{a.get('published_at', '')}`)"
            for a in arts[:4]
        )
        block = (
            f"### {target.company_name} 跨市場因果追蹤\n"
            f"- **時間戳記 (CST)**：{base_date} 08:30 (<= 08:30 CST 已驗證)\n"
            f"- **多空立場標記**：[{stance}]\n"
            f"- **供應鏈傳導方向**：{us_tags} ──► [[{target.chain_name}]] ──► [[{tk}_{target.company_name}]]\n"
            f"- **矛盾資訊標記**：{contra_note}\n"
            f"- **納入分析新聞**：\n{bullets}\n"
        )
        ent_md = WIKI_ENTITIES_DIR / target.entity_filename
        _prepend_section_under_title(ent_md, f"# {tk} {target.company_name}", base_date, block)
        updated_files.append(f"entities/{ent_md.name}")

    manifest = update_manifest()
    return {
        "updated_files": updated_files,
        "manifest_updated_at": manifest.get("updated_at"),
        "llm_used": model_id or "deterministic_compiler",
    }


if __name__ == "__main__":
    print("=== Milestone 3 Test: 2-Hop Wiki Graph Retrieval ===")
    for tk in ("2330", "3017", "3450", "2359", "1519"):
        ctx = retrieve_2hop_context(tk)
        hs = ctx["hop_summary"]
        print(
            f"[{tk}] 1-hop={hs['hop1_nodes']} | 2-hop={hs['hop2_nodes'][:4]} | context_len={len(ctx['context_text'])}"
        )
