"""
wiki_builder.py — 向後相容入口，委派執行 src/graph_pipeline.py 完整 LangGraph 狀態機管線
"""
from src.graph_pipeline import run_pipeline

if __name__ == "__main__":
    run_pipeline(use_live_rss=True, use_llm=True)
