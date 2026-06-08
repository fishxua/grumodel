# -*- coding: utf-8 -*-
"""补跑缺失的 2021-2024 新闻数据 (按季度, 单季超时不影响其他季)。

现有新闻 parquet 覆盖 2018-2020 + 2025-2026, 缺 2021-2024 四年。本脚本调用
pipelines/build_news_docs.py 补齐这四年, 每季一个文件输出到 data/news_quarters/。
已存在的季度自动跳过(断点续跑)。

凭证: 读 RDS_PASSWORD 环境变量(build_news_docs 内部), 运行前须设置。
用法: python pipelines/run_news_quarters.py
"""
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipelines"))
from build_news_docs import BuildConfig, build_raw_docs

sys.stdout.reconfigure(encoding="utf-8")
OUT_DIR = ROOT / "data" / "news_quarters"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 只补缺失的 2021-2024 (2018-2020/2025-2026 已有)
JOBS = []
for yr in (2021, 2022, 2023, 2024):
    JOBS += [
        (f"{yr}-Q1", f"{yr}-01-01", f"{yr}-03-31"),
        (f"{yr}-Q2", f"{yr}-04-01", f"{yr}-06-30"),
        (f"{yr}-Q3", f"{yr}-07-01", f"{yr}-09-30"),
        (f"{yr}-Q4", f"{yr}-10-01", f"{yr}-12-31"),
    ]

for label, start, end in JOBS:
    out_path = OUT_DIR / f"raw_docs_news_{label}.parquet"
    if out_path.exists():
        df = pd.read_parquet(out_path)
        print(f"[{label}] 跳过（已有 {len(df):,} 条）", flush=True)
        continue

    print(f"\n{'='*40}\n处理 {label} ({start} ~ {end}) ...", flush=True)
    t0 = time.time()
    try:
        cfg = BuildConfig(
            start_date=start, end_date=end,
            output_dir=str(OUT_DIR),
            output_file=f"raw_docs_news_{label}.parquet",
            batch_size=10000, verbose=True,
        )
        df = build_raw_docs(cfg)
        print(f"[{label}] OK! {len(df):,} 条 | {(time.time()-t0)/60:.1f} 分钟", flush=True)
    except Exception as e:
        print(f"[{label}] FAIL! {e}", flush=True)
        traceback.print_exc()

print("\n[run_news_quarters] 全部完成。下一步: 合并入 data/raw_docs_news.parquet")
