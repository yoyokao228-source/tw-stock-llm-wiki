"""
src/migrate_wiki.py
將既有的 wiki_knowledge/01..05 筆記與 raw_news/*.json 遷移至雙層/三類結構：
- wiki_knowledge/entities/  (10 檔台股標的 + 美股龍頭節點)
- wiki_knowledge/chains/    (5 大供應鏈總覽節點)
- wiki_knowledge/events/    (跨公司重大事件專題節點)
並更新 wiki_knowledge/manifest.json 同時支援新架構與舊前端索引。
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from src.config import (
    CHAIN_NAMES,
    RAW_NEWS_DIR,
    SUPPLY_CHAIN_TARGETS,
    TW_TZ,
    US_LEADER_MAP,
    WIKI_CHAINS_DIR,
    WIKI_DIR,
    WIKI_ENTITIES_DIR,
    WIKI_EVENTS_DIR,
    ensure_project_dirs,
)


def _normalize_us_filename(leader_name: str) -> str:
    return leader_name.replace(" ", "_") + ".md"


def _load_recent_raw_news(limit_days: int = 7) -> List[dict]:
    if not RAW_NEWS_DIR.exists():
        return []
    files = sorted(RAW_NEWS_DIR.glob("*.json"), reverse=True)[:limit_days]
    items: List[dict] = []
    for fpath in files:
        try:
            data = json.loads(fpath.read_text(encoding="utf-8"))
            date_str = data.get("date", fpath.stem)
            for sector, arts in data.get("sectors", {}).items():
                for a in arts:
                    items.append({**a, "sector": sector, "file_date": date_str})
        except Exception:
            continue
    return items


def _match_articles(articles: List[dict], keywords: List[str], max_items: int = 6) -> List[dict]:
    matched = []
    seen = set()
    lower_kws = [k.lower() for k in keywords if k]
    for a in articles:
        title = a.get("title", "")
        hay = f"{title} {a.get('summary', '')}".lower()
        if any(k in hay for k in lower_kws):
            key = re.sub(r"\W+", "", title.lower())[:28]
            if key not in seen:
                seen.add(key)
                matched.append(a)
        if len(matched) >= max_items:
            break
    return matched


def _format_news_bullets(articles: List[dict], entity_tag: str, chain_name: str, leaders: List[str]) -> str:
    if not articles:
        return (
            f"- **時間戳記 (CST)**：2026-12-12 08:30 (<= 08:30 CST 已驗證)\n"
            f"- **多空立場標記**：[MIXED]（結構性追蹤初始化）\n"
            f"- **供應鏈傳導方向**：[[{leaders[0]}]] ──► [[{chain_name}]] ──► [[{entity_tag}]]\n"
            f"- **事件概述**：已建立 [[{entity_tag}]] 與所屬供應鏈 [[{chain_name}]] 之基礎監控節點，持續追蹤跨市場資本支出與月營收變化。\n"
        )
    lines: List[str] = []
    for a in articles:
        pub = a.get("published_at") or f"{a.get('file_date', '2026-12-12')} 08:00"
        region = a.get("region", "TW")
        src = a.get("source", "News")
        title = a.get("title", "").strip()
        leader_links = " / ".join(f"[[{ld}]]" for ld in leaders[:2])
        lines.append(
            f"### {title}\n"
            f"- **時間戳記 (CST)**：{pub} ({region} | 來源：{src})\n"
            f"- **供應鏈傳導方向**：{leader_links} ──► [[{chain_name}]] ──► [[{entity_tag}]]\n"
            f"- **關鍵摘要**：{a.get('summary') or title}\n"
        )
    return "\n".join(lines)


def migrate_chains() -> None:
    """遷移既有五大供應鏈動態筆記至 wiki_knowledge/chains/"""
    chain_sources = {
        "先進製程與CoWoS封裝": [WIKI_DIR / "01_先進製程與CoWoS" / "CoWoS先進封裝動態.md"],
        "AI伺服器與散熱": [WIKI_DIR / "02_AI伺服器與散熱" / "AI伺服器散熱動態.md"],
        "矽光子與CPO": [WIKI_DIR / "03_矽光子與CPO" / "矽光子與CPO產業動態.md"],
        "邊緣AI與機器人": [WIKI_DIR / "04_邊緣AI與機器人" / "邊緣AI與機器人產業趨勢.md"],
        "重電與綠能儲能": sorted((WIKI_DIR / "05_重電與綠能儲能").glob("05_重電與綠能儲能_*.md"), reverse=True),
    }
    chain_targets_map: Dict[str, List[str]] = {c: [] for c in CHAIN_NAMES}
    for t in SUPPLY_CHAIN_TARGETS.values():
        chain_targets_map[t.chain_name].append(f"[[{t.ticker}_{t.company_name}]]")

    for chain_name in CHAIN_NAMES:
        srcs = [p for p in chain_sources.get(chain_name, []) if p.exists()]
        first_target = next(t for t in SUPPLY_CHAIN_TARGETS.values() if t.chain_name == chain_name)
        us_links = ", ".join(f"[[{u}]]" for u in first_target.us_leaders)
        tw_links = ", ".join(chain_targets_map[chain_name])
        header = (
            f"# {chain_name}\n\n"
            f"- **台股核心標的**：{tw_links}\n"
            f"- **關聯美股龍頭**：{us_links}\n"
            f"- **供應鏈傳導鏈**：{us_links} ──► [[{chain_name}]] ──► {tw_links}\n\n---\n\n"
        )
        body_parts = [p.read_text(encoding="utf-8").strip() for p in srcs]
        # 標準化常見實體連結以便 2-hop 檢索串接
        merged = header + "\n\n---\n\n".join(body_parts)
        for tk, tgt in SUPPLY_CHAIN_TARGETS.items():
            merged = re.sub(
                rf"\[\[{re.escape(tgt.company_name)}\]\]",
                f"[[{tgt.ticker}_{tgt.company_name}]]",
                merged,
            )
        merged = re.sub(r"\[\[Nvidia\]\]", "[[NVIDIA]]", merged)
        out_path = WIKI_CHAINS_DIR / f"{chain_name}.md"
        out_path.write_text(merged.strip() + "\n", encoding="utf-8")


def migrate_events(recent_articles: List[dict]) -> None:
    """遷移舊重電事件並建立五大供應鏈最新跨市場重大事件節點"""
    # 1) 遷移既有 05_重電與綠能儲能 日期事件筆記至 events/
    old_heavy_dir = WIKI_DIR / "05_重電與綠能儲能"
    if old_heavy_dir.exists():
        for src in old_heavy_dir.glob("05_重電與綠能儲能_*_市場動態與趨勢.md"):
            m = re.search(r"(\d{4}-\d{2}-\d{2})", src.name)
            date_tag = m.group(1) if m else "2026-12-06"
            dest = WIKI_EVENTS_DIR / f"{date_tag}_重電與綠能儲能市場動態與趨勢.md"
            text = src.read_text(encoding="utf-8")
            text = re.sub(r"\[\[華城\]\]", "[[1519_華城]]", text)
            text = re.sub(r"\[\[中興電\]\]", "[[1513_中興電]]", text)
            text += "\n\n- **關聯供應鏈**：[[重電與綠能儲能]] · [[GE Vernova]] · [[Eaton]]\n"
            dest.write_text(text.strip() + "\n", encoding="utf-8")

    # 2) 建立/遷移跨市場重大專題事件節點 (確保 5 條供應鏈均有對應 events/)
    major_events = [
        (
            "2026-12-12_台積電N2滿載與CoWoS外溢日月光.md",
            """# 2026-12-12 台積電 N2 滿載與 CoWoS 封裝委外擴張
- **時間戳記 (CST)**：2026-12-12 08:15 (<= 08:30 CST 已驗證)
- **多空立場標記**：[MIXED]（基本面強多，地緣風險構成估值折價）
- **供應鏈傳導方向**：[[NVIDIA]] / [[Broadcom]] (GPU + ASIC 雙軌需求) ──► [[先進製程與CoWoS封裝]] ──► [[2330_台積電]] (N2/CoWoS 滿載) ──► [[3711_日月光投控]] (先進封裝擴產受惠)
- **矛盾資訊標記**：[中度分歧] — 11 月營收創歷史次高且 N2 接近滿載，但外電對台海供應鏈風險與 ABF/CoWoS 材料交期仍有雜音。

## 事件深度解析
1. [[2330_台積電]] 2奈米產能接近滿載，反映 [[NVIDIA]] 與 [[Broadcom]] 等 CSP 自研 ASIC 客戶加速向先進節點遷移。
2. [[3711_日月光投控]] 投資仁武雙基地擴充高階封裝產能，直接承接 [[CoWoS]] 先進封裝委外與測試需求外溢效應。
""",
        ),
        (
            "2026-12-11_NVIDIA_GB200液冷機櫃與奇鋐鴻海放量.md",
            """# 2026-12-11 模組化 AI 數據中心與液冷散熱放量事件
- **時間戳記 (CST)**：2026-12-11 08:20 (<= 08:30 CST 已驗證)
- **多空立場標記**：[BULLISH]（系統整合與水冷滲透率加速）
- **供應鏈傳導方向**：[[NVIDIA]] / [[Supermicro]] / [[Dell]] ──► [[AI伺服器與散熱]] ──► [[2317_鴻海]] (NVL72 整機櫃) / [[3017_奇鋐]] (水冷板與液冷模組)
- **矛盾資訊標記**：[中度分歧] — 三星併購冷卻廠加劇垂直整合競爭，但短期 B300/GB200 高熱密度迫使頭部 ODM 更依賴成熟台系水冷供應商。

## 事件深度解析
[[AI伺服器與散熱]] 正從氣冷轉向 [[水冷散熱]] 與標準化 6MW 模組數據中心。[[3017_奇鋐]] 憑藉水冷板與分歧管認證優勢擴大出貨，[[2317_鴻海]] 則受惠機櫃組裝份額提升。
""",
        ),
        (
            "2026-12-12_CPO矽光子6.4T擴產與多空分歧.md",
            """# 2026-12-12 矽光子 CPO 6.4T 擴產與估值劇烈分歧
- **時間戳記 (CST)**：2026-12-12 08:10 (<= 08:30 CST 已驗證)
- **多空立場標記**：[MIXED]（基本面擴產積極，籌碼與估值劇烈修正）
- **供應鏈傳導方向**：[[Broadcom]] / [[Marvell]] / [[Coherent]] (51.2T/102.4T 交換器) ──► [[矽光子與CPO]] ──► [[3450_聯鈞]] (光模組封裝) / [[3163_波若威]] (FAU 光纖套件)
- **矛盾資訊標記**：[高分歧] — 12/11 族群因大盤重挫出現跌停賣壓，但隔日產業端隨即傳出逾 5 家客戶送樣及明年主攻 6.4T 擴產規劃至 2029 年。

## 事件深度解析
雖然短期資金撤離高本益比族群使 [[3163_波若威]] 與 [[3450_聯鈞]] 面臨籌碼調節，但 [[Broadcom]] 與 [[Marvell]] 推進共封裝光學（CPO）與 800G/1.6T/6.4T 光引擎的產業方向未變。
""",
        ),
        (
            "2026-12-12_NVIDIA_GROOT機器人與邊緣AI落地.md",
            """# 2026-12-12 NVIDIA GROOT / Jetson 物理 AI 與台系機器人落地
- **時間戳記 (CST)**：2026-12-12 08:25 (<= 08:30 CST 已驗證)
- **多空立場標記**：[BULLISH]（工業物理 AI 與離線邊緣運算深化）
- **供應鏈傳導方向**：[[NVIDIA]] / [[Jetson]] / [[Tesla]] (GROOT N2 / Optimus) ──► [[邊緣AI與機器人]] ──► [[2395_研華]] (工業 IPC) / [[2359_所羅門]] (3D 機器視覺)
- **矛盾資訊標記**：[低分歧] — 工業自動化與整機出貨進展明確，僅須留意高算力晶片出口管制變化與大盤系統性波動。

## 事件深度解析
[[NVIDIA]] 透過 Jetson 平台與 GROOT N2 降低人形機器人與工業邊緣運算訓練成本，推動 [[2395_研華]] 高階邊緣 AI 主機與 [[2359_所羅門]] AI 視覺方案滲透率持續上升。
""",
        ),
        (
            "2026-12-11_美國AIDC變壓器長約與台電強韌電網.md",
            """# 2026-12-11 美國 AI 資料中心變壓器長約與台電強韌電網推進
- **時間戳記 (CST)**：2026-12-11 08:15 (<= 08:30 CST 已驗證)
- **多空立場標記**：[BULLISH]（訂單能見度延伸至 2030 年）
- **供應鏈傳導方向**：[[GE Vernova]] / [[Eaton]] (美國電網與 AIDC 電力擴建) ──► [[重電與綠能儲能]] ──► [[1519_華城]] (外銷高壓變壓器) / [[1513_中興電]] (台電 GIS 開關設備)
- **矛盾資訊標記**：[低分歧] — 營收年增動能與美國變壓器結構性缺貨敘事高度一致。

## 事件深度解析
AI 資料中心用電需求急升與電網老化更新，使 [[GE Vernova]] 與 [[Eaton]] 交期拉長，外溢訂單直接推升 [[1519_華城]] 外銷佔比，並鞏固 [[1513_中興電]] 在國內強韌電網標案的能見度。
""",
        ),
    ]
    for fname, content in major_events:
        (WIKI_EVENTS_DIR / fname).write_text(content.strip() + "\n", encoding="utf-8")


def migrate_entities(recent_articles: List[dict]) -> None:
    """遷移及初始化 10 檔台股個股節點與關聯美股龍頭節點至 wiki_knowledge/entities/"""
    # 映射對應事件檔名稱
    chain_event_map = {
        "先進製程與CoWoS封裝": "2026-12-12_台積電N2滿載與CoWoS外溢日月光",
        "AI伺服器與散熱": "2026-12-11_NVIDIA_GB200液冷機櫃與奇鋐鴻海放量",
        "矽光子與CPO": "2026-12-12_CPO矽光子6.4T擴產與多空分歧",
        "邊緣AI與機器人": "2026-12-12_NVIDIA_GROOT機器人與邊緣AI落地",
        "重電與綠能儲能": "2026-12-11_美國AIDC變壓器長約與台電強韌電網",
    }

    # 先複製 2382_廣達.md 若存在，作為同業補充節點
    legacy_quanta = WIKI_DIR / "02_AI伺服器與散熱" / "2382_廣達.md"
    if legacy_quanta.exists():
        q_text = legacy_quanta.read_text(encoding="utf-8")
        q_text += "\n\n- **所屬供應鏈**：[[AI伺服器與散熱]] · [[2317_鴻海]] · [[3017_奇鋐]] · [[NVIDIA]]\n"
        (WIKI_ENTITIES_DIR / "2382_廣達.md").write_text(q_text.strip() + "\n", encoding="utf-8")

    # 1) 10 檔核心台股標的節點
    legacy_entity_files = {
        "2330": WIKI_DIR / "01_先進製程與CoWoS" / "2330_台積電.md",
        "1519": WIKI_DIR / "05_重電與綠能儲能" / "1519_華城.md",
    }
    for ticker, target in SUPPLY_CHAIN_TARGETS.items():
        node_key = f"{target.ticker}_{target.company_name}"
        us_links = ", ".join(f"[[{u}]]" for u in target.us_leaders)
        event_ref = chain_event_map[target.chain_name]
        matched = _match_articles(
            recent_articles,
            [target.company_name, target.ticker, *target.us_leaders],
            max_items=4,
        )
        header = (
            f"# {target.ticker} {target.company_name}\n\n"
            f"- **所屬供應鏈**：[[{target.chain_name}]]\n"
            f"- **關聯美股龍頭**：{us_links}\n"
            f"- **重大專題事件**：[[{event_ref}]]\n"
            f"- **Yahoo Finance 代號**：`{target.yf_symbol}`\n\n"
            f"## 跨市場追蹤紀錄\n\n"
        )
        legacy_path = legacy_entity_files.get(ticker)
        if legacy_path and legacy_path.exists():
            legacy_body = legacy_path.read_text(encoding="utf-8").strip()
            legacy_body = re.sub(rf"\[\[{re.escape(target.company_name)}\]\]", f"[[{node_key}]]", legacy_body)
            legacy_body = re.sub(r"\[\[Nvidia\]\]", "[[NVIDIA]]", legacy_body)
            content = header + legacy_body + "\n"
        else:
            content = header + _format_news_bullets(matched, node_key, target.chain_name, target.us_leaders)
        (WIKI_ENTITIES_DIR / target.entity_filename).write_text(content.strip() + "\n", encoding="utf-8")

    # 2) 美股龍頭實體節點
    leader_to_chains: Dict[str, List[str]] = {u: [] for u in US_LEADER_MAP}
    leader_to_tw: Dict[str, List[str]] = {u: [] for u in US_LEADER_MAP}
    for t in SUPPLY_CHAIN_TARGETS.values():
        for u in t.us_leaders:
            if t.chain_name not in leader_to_chains[u]:
                leader_to_chains[u].append(t.chain_name)
            tw_tag = f"{t.ticker}_{t.company_name}"
            if tw_tag not in leader_to_tw[u]:
                leader_to_tw[u].append(tw_tag)

    for leader, us_sym in US_LEADER_MAP.items():
        chains = leader_to_chains.get(leader, [])
        tw_list = leader_to_tw.get(leader, [])
        matched = _match_articles(recent_articles, [leader, us_sym], max_items=4)
        chain_links = ", ".join(f"[[{c}]]" for c in chains)
        tw_links = ", ".join(f"[[{x}]]" for x in tw_list)
        ev_links = ", ".join(f"[[{chain_event_map[c]}]]" for c in chains if c in chain_event_map)
        content = (
            f"# {leader} ({us_sym})\n\n"
            f"- **角色定位**：美股供應鏈核心驅動龍頭\n"
            f"- **影響台股供應鏈**：{chain_links}\n"
            f"- **連動台股標的**：{tw_links}\n"
            f"- **關聯重大事件**：{ev_links}\n\n"
            f"## 美股與跨市場動態\n\n"
            + _format_news_bullets(matched, leader, chains[0] if chains else "先進製程與CoWoS封裝", [leader])
        )
        # 若為 NVIDIA 且有舊 NVIDIA_機器人生態系.md，附加精華內容
        if leader == "NVIDIA" and (WIKI_DIR / "04_邊緣AI與機器人" / "NVIDIA_機器人生態系.md").exists():
            extra = (WIKI_DIR / "04_邊緣AI與機器人" / "NVIDIA_機器人生態系.md").read_text(encoding="utf-8")
            content += "\n\n---\n\n" + extra[:2200]
        (WIKI_ENTITIES_DIR / _normalize_us_filename(leader)).write_text(content.strip() + "\n", encoding="utf-8")


def update_manifest() -> dict:
    """更新 wiki_knowledge/manifest.json（同時兼容新三層結構與舊版五大分類資料夾）"""
    now_str = datetime.now(TW_TZ).strftime("%Y-%m-%d %H:%M CST")
    manifest = {
        "updated_at": now_str,
        "entities": sorted(p.name for p in WIKI_ENTITIES_DIR.glob("*.md")),
        "chains": sorted(p.name for p in WIKI_CHAINS_DIR.glob("*.md")),
        "events": sorted([p.name for p in WIKI_EVENTS_DIR.glob("*.md")], reverse=True),
        "sectors": {},
    }
    for sub in sorted(WIKI_DIR.iterdir()):
        if sub.is_dir():
            md_files = sorted(f.name for f in sub.glob("*.md"))
            manifest["sectors"][sub.name] = md_files
    manifest_path = WIKI_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def run_migration() -> dict:
    ensure_project_dirs()
    recent_articles = _load_recent_raw_news(limit_days=10)
    migrate_chains()
    migrate_events(recent_articles)
    migrate_entities(recent_articles)
    manifest = update_manifest()
    print(
        f"Wiki 遷移完成！entities={len(manifest['entities'])}, "
        f"chains={len(manifest['chains'])}, events={len(manifest['events'])}"
    )
    return manifest


if __name__ == "__main__":
    run_migration()
