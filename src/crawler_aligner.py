"""
src/crawler_aligner.py
跨市場新聞爬蟲 (台灣 + 美國龍頭) 與嚴格 08:30 CST 時差對齊防洩漏過濾器
- 國內：Google News RSS (zh-TW / Yahoo奇摩 / cnYES)
- 國外：Google News RSS (en-US / Yahoo Finance / CNBC) + 選配 Finnhub API
- 防未來函數硬性規定：published_at (UTC+8) 必須 <= base_date 08:30:00 CST
- 標題相似度去重：normalized SequenceMatcher >= 0.72
"""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from difflib import SequenceMatcher
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Dict, List, Optional

from src.config import (
    DAILY_CUTOFF_HOUR,
    DAILY_CUTOFF_MINUTE,
    DAILY_CUTOFF_SECOND,
    FINNHUB_API_KEY,
    RAW_NEWS_DIR,
    SUPPLY_CHAIN_TARGETS,
    TW_TZ,
    ensure_project_dirs,
)


def parse_cutoff_datetime(base_date: Optional[str] = None) -> tuple[str, datetime]:
    """回傳 (YYYY-MM-DD, YYYY-MM-DD 08:30:00+08:00)"""
    if base_date:
        dt = datetime.strptime(base_date, "%Y-%m-%d").replace(
            hour=DAILY_CUTOFF_HOUR,
            minute=DAILY_CUTOFF_MINUTE,
            second=DAILY_CUTOFF_SECOND,
            tzinfo=TW_TZ,
        )
        return base_date, dt

    now_tw = datetime.now(TW_TZ)
    d_str = now_tw.strftime("%Y-%m-%d")
    cutoff = now_tw.replace(
        hour=DAILY_CUTOFF_HOUR,
        minute=DAILY_CUTOFF_MINUTE,
        second=DAILY_CUTOFF_SECOND,
        microsecond=0,
    )
    return d_str, cutoff


def _clean_html(raw_html: str) -> str:
    text = re.sub(r"<[^>]+>", " ", raw_html or "")
    return re.sub(r"\s+", " ", text).strip()


def _normalize_title(title: str) -> str:
    cleaned = re.sub(r"\s*[-|–|—]\s*[^-|–—]+$", "", title or "")
    return re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff]+", "", cleaned.lower())


def is_similar_title(title_a: str, title_b: str, threshold: float = 0.72) -> bool:
    na = _normalize_title(title_a)
    nb = _normalize_title(title_b)
    if not na or not nb:
        return False
    if na == nb or (len(na) >= 12 and (na in nb or nb in na)):
        return True
    return SequenceMatcher(None, na, nb).ratio() >= threshold


def deduplicate_articles(articles: List[dict], threshold: float = 0.72) -> List[dict]:
    deduped: List[dict] = []
    for art in articles:
        title = art.get("title", "").strip()
        if not title:
            continue
        if any(is_similar_title(title, existing.get("title", ""), threshold) for existing in deduped):
            continue
        deduped.append(art)
    return deduped


def _parse_pub_dt_tw(pub_str: str) -> Optional[datetime]:
    if not pub_str:
        return None
    try:
        dt = parsedate_to_datetime(pub_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=TW_TZ)
        return dt.astimezone(TW_TZ)
    except Exception:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(pub_str[:19], fmt).replace(tzinfo=TW_TZ)
        except Exception:
            continue
    return None


def fetch_google_news_rss(
    query: str,
    lang: str,
    gl: str,
    cutoff_dt: datetime,
    lookback_hours: int = 48,
) -> List[dict]:
    """抓取 Google News RSS 並嚴格執行 published_at <= cutoff_dt (08:30:00 CST) 截斷"""
    encoded_q = urllib.parse.quote(query)
    ceid = f"{gl}:{lang.split('-')[0]}"
    url = f"https://news.google.com/rss/search?q={encoded_q}&hl={lang}&gl={gl}&ceid={ceid}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
    )
    earliest_dt = cutoff_dt - timedelta(hours=lookback_hours)
    articles: List[dict] = []

    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            xml_data = resp.read()
        root = ET.fromstring(xml_data)
        for item in root.findall(".//item"):
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub_raw = item.findtext("pubDate") or ""
            source = (item.findtext("source") or ("Yahoo/Google TW" if gl == "TW" else "US Finance RSS")).strip()
            desc = _clean_html(item.findtext("description") or "")

            pub_dt = _parse_pub_dt_tw(pub_raw)
            if pub_dt is None:
                continue
            # 核心防未來函數過濾：僅保留 <= T日 08:30:00 CST 的新聞
            if pub_dt > cutoff_dt or pub_dt < earliest_dt:
                continue

            articles.append(
                {
                    "title": title,
                    "source": source,
                    "published_at": pub_dt.strftime("%Y-%m-%d %H:%M"),
                    "published_at_iso": pub_dt.isoformat(),
                    "summary": desc,
                    "link": link,
                    "region": "TW" if gl == "TW" else "US",
                }
            )
    except Exception as exc:
        print(f"[crawler_aligner] RSS 警告 ({query}): {exc}")
    return articles


def fetch_finnhub_us_news(us_symbol: str, cutoff_dt: datetime) -> List[dict]:
    """若設定 FINNHUB_API_KEY，額外抓取美股個股精準新聞並轉換為 UTC+8 且 <= cutoff_dt"""
    if not FINNHUB_API_KEY:
        return []
    start_d = (cutoff_dt - timedelta(days=3)).strftime("%Y-%m-%d")
    end_d = cutoff_dt.strftime("%Y-%m-%d")
    url = (
        f"https://finnhub.io/api/v1/company-news?symbol={urllib.parse.quote(us_symbol)}"
        f"&from={start_d}&to={end_d}&token={urllib.parse.quote(FINNHUB_API_KEY)}"
    )
    out: List[dict] = []
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=10) as resp:
            items = json.loads(resp.read().decode("utf-8"))
        for it in (items or [])[:12]:
            ts = it.get("datetime")
            if not ts:
                continue
            pub_dt = datetime.fromtimestamp(int(ts), tz=TW_TZ)
            if pub_dt > cutoff_dt:
                continue
            out.append(
                {
                    "title": (it.get("headline") or "").strip(),
                    "source": (it.get("source") or "Finnhub US").strip(),
                    "published_at": pub_dt.strftime("%Y-%m-%d %H:%M"),
                    "published_at_iso": pub_dt.isoformat(),
                    "summary": (it.get("summary") or "").strip(),
                    "link": it.get("url") or "",
                    "region": "US",
                }
            )
    except Exception:
        pass
    return out


def _load_archived_news_before_cutoff(cutoff_dt: datetime, max_files: int = 5) -> Dict[str, List[dict]]:
    """從 raw_news/ 歷史檔案讀取並嚴格以 cutoff_dt (08:30 CST) 截斷"""
    if not RAW_NEWS_DIR.exists():
        return {}
    cutoff_date_str = cutoff_dt.strftime("%Y-%m-%d")
    earliest_dt = cutoff_dt - timedelta(hours=72)
    by_sector: Dict[str, List[dict]] = {}

    candidate_files = [
        p
        for p in sorted(RAW_NEWS_DIR.glob("*.json"), reverse=True)
        if not p.name.startswith("aligned_") and p.stem <= cutoff_date_str
    ][:max_files]

    for fpath in candidate_files:
        try:
            payload = json.loads(fpath.read_text(encoding="utf-8"))
            for sector, arts in payload.get("sectors", {}).items():
                bucket = by_sector.setdefault(sector, [])
                for art in arts:
                    pdt = _parse_pub_dt_tw(art.get("published_at") or "")
                    if pdt is None:
                        continue
                    if pdt <= cutoff_dt and pdt >= earliest_dt:
                        bucket.append({**art, "published_at_iso": pdt.isoformat()})
        except Exception:
            continue
    return by_sector


def run_cross_market_crawl_and_align(
    base_date: Optional[str] = None,
    use_live_rss: bool = True,
    save_raw: bool = True,
) -> Dict[str, object]:
    """
    針對 10 檔台股標的與對應美股龍頭進行跨市場擷取，並嚴格執行 <= T 08:30:00 CST 時差對齊與去重。
    """
    ensure_project_dirs()
    date_str, cutoff_dt = parse_cutoff_datetime(base_date)

    # 先讀取本地歷史新聞作為備援與補充上下文
    archived_by_sector = _load_archived_news_before_cutoff(cutoff_dt)

    # 依五大供應鏈與 10 檔個股整併查詢清單
    chain_queries: Dict[str, List[dict]] = {}
    seen_q = set()
    for target in SUPPLY_CHAIN_TARGETS.values():
        bucket = chain_queries.setdefault(target.chain_name, [])
        for kw in target.tw_keywords:
            q = f"{kw} when:2d"
            if q not in seen_q:
                seen_q.add(q)
                bucket.append({"q": q, "lang": "zh-TW", "gl": "TW"})
        for kw in target.us_keywords:
            q = f"{kw} when:2d"
            if q not in seen_q:
                seen_q.add(q)
                bucket.append({"q": q, "lang": "en-US", "gl": "US"})

    sectors_out: Dict[str, List[dict]] = {}
    us_seen = set()
    all_aligned: List[dict] = []

    for target in SUPPLY_CHAIN_TARGETS.values():
        c_name = target.chain_name
        if c_name in sectors_out:
            continue

        raw_bucket: List[dict] = []
        if use_live_rss:
            for q_item in chain_queries.get(c_name, []):
                raw_bucket.extend(
                    fetch_google_news_rss(q_item["q"], q_item["lang"], q_item["gl"], cutoff_dt)
                )
            for sym in target.us_tickers:
                if sym not in us_seen:
                    us_seen.add(sym)
                    raw_bucket.extend(fetch_finnhub_us_news(sym, cutoff_dt))

        # 若即時爬取因離線或日期為過去回測而為空，自動併入歷史存檔 <= cutoff_dt
        for leg_sector, leg_arts in archived_by_sector.items():
            if (
                c_name[:4] in leg_sector
                or target.legacy_sector_folder == leg_sector
            ):
                raw_bucket.extend(leg_arts)

        deduped = deduplicate_articles(raw_bucket, threshold=0.72)
        deduped.sort(key=lambda x: x.get("published_at", ""), reverse=True)
        deduped = deduped[:20]

        sectors_out[c_name] = deduped
        all_aligned.extend(deduped)

    # 按標的進行關鍵字比對歸類
    ticker_news: Dict[str, List[dict]] = {}
    for tk, target in SUPPLY_CHAIN_TARGETS.items():
        pool = sectors_out.get(target.chain_name, [])
        kws = [k.lower() for k in [target.ticker, target.company_name, *target.us_leaders, *target.us_tickers]]
        matched = [
            a
            for a in pool
            if any(k in f"{a.get('title', '')} {a.get('summary', '')}".lower() for k in kws)
        ]
        ticker_news[tk] = matched[:10] if matched else pool[:6]

    result = {
        "base_date": date_str,
        "cutoff_cst": cutoff_dt.strftime("%Y-%m-%d %H:%M:%S CST"),
        "total_aligned_articles": len(all_aligned),
        "sectors": sectors_out,
        "ticker_news": ticker_news,
    }

    if save_raw:
        out_path = RAW_NEWS_DIR / f"aligned_{date_str}.json"
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return result


if __name__ == "__main__":
    res = run_cross_market_crawl_and_align(use_live_rss=True)
    print(f"時差對齊完成 (cutoff={res['cutoff_cst']})，總收錄去重新聞：{res['total_aligned_articles']} 則")
    for ch, arts in res["sectors"].items():
        tw_n = sum(1 for a in arts if a.get("region") == "TW")
        us_n = sum(1 for a in arts if a.get("region") == "US")
        print(f"  - {ch}: 合計 {len(arts)} 則 (TW={tw_n}, US={us_n})")
