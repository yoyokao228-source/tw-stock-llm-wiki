import json
import os
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

# 台灣時區 (UTC+8)
TW_TZ = timezone(timedelta(hours=8))


def get_available_groq_model(api_key: str) -> str:
    """自動向 Groq 查詢目前帳號可用的最新對話模型"""
    url = "https://api.groq.com/openai/v1/models"
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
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


def call_groq(api_key: str, model_id: str, prompt: str) -> dict:
    """呼叫 Groq API（遇到每分鐘速率限制時自動等待重試）"""
    url = "https://api.groq.com/openai/v1/chat/completions"

    payload = {
        "model": model_id,
        "messages": [
            {
                "role": "system",
                "content": "你是專業台股供應鏈研究員，請只輸出合法的 JSON 格式資料。",
            },
            {
                "role": "user",
                "content": prompt,
            },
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
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                result = json.loads(resp.read().decode("utf-8"))

            raw_text = result["choices"][0]["message"]["content"].strip()
            raw_text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text)
            return json.loads(raw_text)

        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="ignore")
            if e.code == 429 and attempt < 2:
                print(f"  -> 觸發 Groq 速率限制，等待 30 秒後自動重試（第 {attempt + 1} 次）...")
                time.sleep(30)
                continue
            raise RuntimeError(f"HTTP {e.code}: {err_body}")


def sanitize_filename(name: str) -> str:
    """確保檔名安全且以 .md 結尾"""
    base = os.path.basename(name.strip())
    base = re.sub(r'[\\/*?:"<>|]', "_", base)
    if not base.endswith(".md"):
        base += ".md"
    return base


def build_manifest(wiki_root: str, now_tw: datetime):
    """掃描 wiki_knowledge 資料夾，生成目錄索引 manifest.json 供網頁讀取"""
    manifest = {
        "updated_at": now_tw.strftime("%Y-%m-%d %H:%M CST"),
        "sectors": {},
    }

    if os.path.exists(wiki_root):
        for sector in sorted(os.listdir(wiki_root)):
            sector_path = os.path.join(wiki_root, sector)
            if os.path.isdir(sector_path):
                md_files = sorted(
                    [f for f in os.listdir(sector_path) if f.endswith(".md")]
                )
                manifest["sectors"][sector] = md_files

    manifest_path = os.path.join(wiki_root, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"已更新知識庫目錄索引：{manifest_path}")


def run_builder():
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        raise ValueError("找不到 GROQ_API_KEY 環境變數！")

    model_id = get_available_groq_model(api_key)
    print(f"自動選用 Groq 可用模型：{model_id}")

    now_tw = datetime.now(TW_TZ)
    today_str = now_tw.strftime("%Y-%m-%d")

    news_path = os.path.join("raw_news", f"{today_str}.json")
    if not os.path.exists(news_path):
        print(f"今日尚無新聞檔案 ({news_path})，結束編譯。")
        return

    with open(news_path, "r", encoding="utf-8") as f:
        news_data = json.load(f)

    wiki_root = "wiki_knowledge"
    os.makedirs(wiki_root, exist_ok=True)

    sectors_items = list(news_data.get("sectors", {}).items())

    for idx, (sector, articles) in enumerate(sectors_items):
        sector_dir = os.path.join(wiki_root, sector)
        os.makedirs(sector_dir, exist_ok=True)

        if not articles:
            print(f"[{sector}] 今日無新聞，跳過。")
            continue

        # 只保留標題與媒體來源，大幅減少 Token 消耗
        slim_articles = [
            {
                "title": a.get("title", ""),
                "source": a.get("source", ""),
            }
            for a in articles[:8]
            if a.get("title")
        ]

        existing_notes = {}
        for fname in os.listdir(sector_dir):
            if fname.endswith(".md"):
                with open(os.path.join(sector_dir, fname), "r", encoding="utf-8") as f:
                    # 僅取前 1500 字作為上下文參考，避免舊筆記過長導致超出上限
                    existing_notes[fname] = f.read()[:1500]

        empty_hint = (
            "【重要】目前此資料夾為空，請務必從今日新聞中挑選 1～2 則最具代表性的公司或產業趨勢，建立 1～2 篇基礎供應鏈筆記，不可回傳空陣列！"
            if not existing_notes
            else "請將今日有價值的供應鏈新事件累加進現有筆記（或新增相關個股筆記），保留原有舊內容。"
        )

        prompt = f"""
請擔任台股供應鏈研究員，將「{sector}」類股的今日新聞整理為 LLM Wiki 筆記（日期：{today_str}）。

【現有筆記內容】：
{json.dumps(existing_notes, ensure_ascii=False) if existing_notes else "（目前尚無筆記）"}

【今日新聞標題清單】：
{json.dumps(slim_articles, ensure_ascii=False)}

【撰寫規範】：
1. {empty_hint}
2. 檔名請以代表個股或主題命名，例如 `2382_廣達.md`、`AI伺服器散熱動態.md`、`1519_華城.md`。
3. 筆記內文請使用繁體中文 Markdown，包含標題（`# 標題`）、日期（`## {today_str}`）、事件小節（`### 事件名稱`），並包含「事件概述」、「產業解讀（1. 2. 3.）」、「關鍵實體（條列）」與「參考來源」。
4. 文中提到的關鍵公司、技術與產品名稱，請務必加上雙向連結括號，例如 `[[台積電]]`、`[[水冷散熱]]`、`[[重電設備]]`。
5. 請嚴格回傳以下 JSON 格式：
{{
  "updates": [
    {{
      "filename": "檔案名稱.md",
      "markdown_content": "完整的 Markdown 筆記內容"
    }}
  ]
}}
"""

        print(f"正在呼叫 Groq 編譯：{sector} ...")
        try:
            response_json = call_groq(api_key, model_id, prompt)
            updates = response_json.get("updates", [])

            if not updates:
                print(f"  -> AI 判斷無需更新。")
            for item in updates:
                safe_name = sanitize_filename(item.get("filename", "產業動態.md"))
                content = item.get("markdown_content", "").strip()
                if content:
                    target_file = os.path.join(sector_dir, safe_name)
                    with open(target_file, "w", encoding="utf-8") as f:
                        f.write(content + "\n")
                    print(f"  -> 已更新筆記：{target_file}")

        except Exception as e:
            print(f"[警告] {sector} 編譯失敗: {e}")

        if idx < len(sectors_items) - 1:
            time.sleep(15)

    build_manifest(wiki_root, now_tw)
    print("\nLLM Wiki 編譯完成！")


if __name__ == "__main__":
    run_builder()
