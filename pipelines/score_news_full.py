# -*- coding: utf-8 -*-
"""全量新闻 DeepSeek 打分 (生产) —— 为日频新闻策略准备全样本因子。

前置已验证(diag_news_daily.py): LLM 新闻情感日频 oos fwd_1~2 IC≈0.14 (t=5.0),
衰减曲线最优持仓 1-2 天, 全量打分值得。本脚本把 6000 条稀疏抽样扩到全量
(2019-2025.8, 去重后~254k 唯一文本), 分季度断点续跑, 哈希缓存可中断恢复。

复用 diag_news_llm 的 PROMPT / 解析 / 缓存目录 (cache/news_llm/<hash>.json),
所以已打分的 14k 条直接命中、不重复花钱。

用法:
  python pipelines/score_news_full.py                 # dry-run: 只统计待打分数+成本
  python pipelines/score_news_full.py --go            # 全量真打 (后台跑)
  python pipelines/score_news_full.py --go --quarter 2024-Q4   # 只打一个季度
输出: data/news_llm_scores_full.parquet  (date, stkcd, llm_sent, llm_strength, event_type)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipelines"))

import diag_news_llm as N  # 复用 PROMPT/_hash/_parse/_client/CACHE_DIR/MODEL

NEWS = ROOT / "data" / "raw_docs_news.parquet"
OUT = ROOT / "data" / "news_llm_scores_full.parquet"
START, END = "2019-01-01", "2025-08-01"


def load_full():
    df = pd.read_parquet(NEWS)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df[(df["date"] >= pd.Timestamp(START)) & (df["date"] <= pd.Timestamp(END))].copy()
    df["news_text"] = (df["title"].fillna("") + " " + df["text"].fillna("")).str.slice(0, 1000)
    df["h"] = df["news_text"].map(N._hash)
    return df


def dedup_todo(df):
    """按文本哈希去重, 排除已缓存的, 返回待打分的唯一文本。"""
    uniq = df.drop_duplicates("h")[["h", "news_text"]].reset_index(drop=True)
    cached = {p.stem for p in N.CACHE_DIR.glob("*.json")} if N.CACHE_DIR.exists() else set()
    todo = uniq[~uniq["h"].isin(cached)]
    return uniq, cached, todo


def score(todo, workers=8):
    N.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    client = N._client()

    def _work(h, text):
        prompt = N.PROMPT.replace("__NEWS__", text)
        for a in range(3):
            try:
                r = client.chat.completions.create(
                    model=N.MODEL, max_tokens=120,
                    messages=[{"role": "user", "content": prompt}])
                d = N._parse(r.choices[0].message.content)
                (N.CACHE_DIR / ("%s.json" % h)).write_text(
                    json.dumps(d, ensure_ascii=False), encoding="utf-8")
                return True
            except Exception:
                if a == 2:
                    return False
                time.sleep(2 ** a)
    t0 = time.time()
    done = ok = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_work, r["h"], r["news_text"]) for _, r in todo.iterrows()]
        for f in as_completed(futs):
            ok += 1 if f.result() else 0
            done += 1
            if done % 1000 == 0:
                el = time.time() - t0
                print("  %d/%d  ok=%d  (%.0fs, eta %.0f分)"
                      % (done, len(todo), ok, el, el / done * (len(todo) - done) / 60), flush=True)
    print("[score] 完成 %d/%d, 耗时 %.0f分" % (ok, len(todo), (time.time() - t0) / 60))


def assemble(df):
    """读全部缓存, 拼成 (date,stkcd) 因子表。"""
    def _g(d, k):
        v = d.get(k)
        try:
            return float(v) if v is not None else np.nan
        except Exception:
            return np.nan
    cache = {}
    rows = []
    for _, r in df.iterrows():
        h = r["h"]
        if h not in cache:
            p = N.CACHE_DIR / ("%s.json" % h)
            cache[h] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        d = cache[h]
        rows.append((r["date"], r["stkcd"], _g(d, "sentiment"),
                     _g(d, "strength"), d.get("event_type", "")))
    out = pd.DataFrame(rows, columns=["date", "stkcd", "llm_sent", "llm_strength", "event_type"])
    out = out.dropna(subset=["llm_sent"])
    out.to_parquet(OUT, index=False)
    print("[score] wrote %s  (%d 条有效, 覆盖 %s~%s, %d股)"
          % (OUT, len(out), out["date"].min().date(), out["date"].max().date(),
             out["stkcd"].nunique()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--quarter", default=None, help="只处理某季度, e.g. 2024-Q4")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    df = load_full()
    if args.quarter:
        q = pd.Period(args.quarter, freq="Q")
        df = df[pd.to_datetime(df["date"]).dt.to_period("Q") == q].copy()
    print("[score] 新闻条数=%d  覆盖 %s~%s"
          % (len(df), df["date"].min().date(), df["date"].max().date()))

    uniq, cached, todo = dedup_todo(df)
    est_in = len(todo) * 750
    print("[score] 唯一文本=%d  已缓存命中=%d  待打分=%d"
          % (len(uniq), len(uniq) - len(todo), len(todo)))
    print("[score] 预计 input ≈ %.1fM token ≈ RMB %.0f 元(input) + 输出(约+30%%)"
          % (est_in / 1e6, est_in / 1e6))
    print("[score] 8并发预计耗时 ≈ %.1f 小时" % (len(todo) / 8 / 3600 * 1.2))

    if not args.go:
        print("\n[score] DRY-RUN: 未加 --go, 不调用 LLM。确认成本后加 --go (建议后台)。")
        return

    if len(todo):
        print("\n[score] 开始全量打分 (workers=%d) ..." % args.workers)
        score(todo, workers=args.workers)
    assemble(df)


if __name__ == "__main__":
    main()
