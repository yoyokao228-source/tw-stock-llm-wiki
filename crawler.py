"""
crawler.py — 向後相容入口，委派執行 src/crawler_aligner.py 跨市場爬蟲與 08:30 CST 時差對齊
"""
from src.crawler_aligner import run_cross_market_crawl_and_align

if __name__ == "__main__":
    res = run_cross_market_crawl_and_align(use_live_rss=True, save_raw=True)
    print(f"完成跨市場新聞對齊 ({res['cutoff_cst']})，共 {res['total_aligned_articles']} 則。")
