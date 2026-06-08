# -*- coding: utf-8 -*-
"""新闻文本 DeepSeek 打分 —— 小样本判路: LLM 情感 vs 关键词情感, 哪个有 alpha。

背景: 关键词版新闻情感(diag_news_sentiment.py)样本内 t=3.9 但样本外只有2025半年
(t=1.53), 信号扎实但需更强抽取。新闻原文噪声多(导语/套话/数据库标记), DeepSeek
情感+事件+重要性打分大概率优于数词典。但全量20万条≈RMB500+, 故小样本先判路。

DeepSeek 对每条新闻抽 JSON:
  sentiment   : 对该股利好/利空方向, -1.0 ~ 1.0
  event_type  : 事件类型 (业绩/重组并购/监管处罚/合同订单/增减持/技术突破/其他)
  strength    : 该消息对股价影响的强度与确定性, 0.0 ~ 1.0

构造因子并与关键词版同框架对比:
  llm_sent      : DeepSeek 情感均值 (核心, 对比 news_sent)
  llm_sent_wt   : 情感 × 重要性 (strength 加权, 过滤噪声新闻)
  llm_strength  : 重要性均值 (消息显著度因子)

分层抽样: 2019-2020(样本内) + 2025(样本外), 控制调用量。
标签: 未来5日收益, 市值中性化残差。

输入: data/raw_docs_news.parquet + data/platform/px_daily.pqt + DEEPSEEK_API_KEY
缓存: cache/news_llm/<hash>.json
用法: python pipelines/diag_news_llm.py [--max-docs N] [--go]
      不带 --go 只抽样+成本估算(dry-run); 带 --go 才真正调 LLM。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PLATFORM = ROOT / "data" / "platform" / "px_daily.pqt"
NEWS = ROOT / "data" / "raw_docs_news.parquet"
CACHE_DIR = ROOT / "cache" / "news_llm"
SCORES_CACHE = ROOT / "data" / "news_llm_scores.parquet"

MODEL = "deepseek-chat"
FWD = 5
# 只在与价格重叠且已抽好的年份取样
WINDOWS = [("2019-01-01", "2020-12-31"), ("2025-01-01", "2025-08-01")]
SEG = {
    "in_2019_20": ("2019-01-01", "2020-12-31"),
    "oos_2025":   ("2025-01-01", "2025-08-01"),
}
EVENT_TYPES = ["业绩", "重组并购", "监管处罚", "合同订单", "增减持", "技术突破", "其他"]

PROMPT = u"""你是A股新闻分析助手。下面是一条关于某只股票的新闻(可能含数据库标记/导语)。
只依据文本, 输出一个JSON(不要多余文字), 字段:
- sentiment: 该新闻对这只股票是利好还是利空, 小数 -1.0(强利空)~1.0(强利好), 中性填0
- event_type: 事件类型, 从[业绩,重组并购,监管处罚,合同订单,增减持,技术突破,其他]里选一个
- strength: 该消息对股价影响的强度与确定性, 0.0(无关紧要)~1.0(重大确定)
新闻如下:
---
__NEWS__
---
只输出JSON。"""


def _hash(t):
    return hashlib.sha1(t.encode("utf-8")).hexdigest()


def nw_t(x, lag):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    n = len(x)
    if n < 3:
        return float("nan")
    e = x - x.mean(); var = (e @ e) / n
    for k in range(1, min(lag, n - 1) + 1):
        var += 2 * (1 - k / (lag + 1.0)) * (e[k:] @ e[:-k]) / n
    return x.mean() / math.sqrt(max(var, 1e-18) / n)


def neutralize_xs(df, ycol, fcols, date_col="date"):
    out = pd.Series(np.nan, index=df.index)
    for _, g in df.groupby(date_col):
        sub = g[[ycol] + fcols].dropna()
        if len(sub) < len(fcols) + 5:
            continue
        X = sub[fcols].to_numpy(float)
        X = (X - X.mean(0)) / (X.std(0) + 1e-9)
        X = np.column_stack([np.ones(len(X)), X])
        y = sub[ycol].to_numpy(float)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        out.loc[sub.index] = y - X @ beta
    return out


def cs_ic(df, sig, ycol):
    s = df[["date", sig, ycol]].dropna()
    if s.empty:
        return pd.Series(dtype=float)
    return s.groupby("date").apply(lambda g: g[sig].corr(g[ycol], method="spearman"),
                                   include_groups=False).dropna()


def _stratified(df, max_docs):
    if not max_docs or len(df) <= max_docs:
        return df
    df = df.copy()
    df["_m"] = pd.to_datetime(df["date"]).dt.to_period("M")
    frac = max_docs / len(df)
    out = df.groupby("_m", group_keys=False).apply(
        lambda g: g.sample(max(1, int(round(len(g) * frac))), random_state=42),
        include_groups=True)
    return out.drop(columns="_m").reset_index(drop=True)


def load_sample(max_docs):
    df = pd.read_parquet(NEWS)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    masks = [(df["date"] >= pd.Timestamp(s)) & (df["date"] <= pd.Timestamp(e)) for s, e in WINDOWS]
    df = df[np.logical_or.reduce(masks)].copy()
    df["news_text"] = (df["title"].fillna("") + " " + df["text"].fillna("")).str.slice(0, 1000)
    return _stratified(df[["date", "stkcd", "news_text"]], max_docs)


def _client():
    from openai import OpenAI
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY not set")
    return OpenAI(api_key=key, base_url="https://api.deepseek.com/v1", timeout=60)


def _parse(s):
    s = s.strip()
    i, j = s.find("{"), s.rfind("}")
    if i >= 0 and j > i:
        try:
            return json.loads(s[i:j + 1])
        except Exception:
            return {}
    return {}


def extract(df, go):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df = df.reset_index(drop=True)
    df["h"] = df["news_text"].map(_hash)
    results, todo = {}, []
    for i, r in df.iterrows():
        p = CACHE_DIR / ("%s.json" % r["h"])
        if p.exists():
            results[i] = json.loads(p.read_text(encoding="utf-8"))
        else:
            todo.append(i)
    print("[news-llm] docs=%d cached=%d todo_api=%d" % (len(df), len(results), len(todo)))
    est = len(todo) * 750
    print("[news-llm] 预计 input token ≈ %.1f万 (约 RMB %.2f 元 + 输出)" % (est / 1e4, est / 1e6))
    if not go:
        print("[news-llm] DRY-RUN: 未加 --go, 不调用 LLM。确认成本后加 --go。")
        return pd.DataFrame()

    if todo:
        client = _client()

        def _work(i):
            prompt = PROMPT.replace("__NEWS__", df.at[i, "news_text"])
            for a in range(3):
                try:
                    r = client.chat.completions.create(
                        model=MODEL, max_tokens=120,
                        messages=[{"role": "user", "content": prompt}])
                    d = _parse(r.choices[0].message.content)
                    (CACHE_DIR / ("%s.json" % df.at[i, "h"])).write_text(
                        json.dumps(d, ensure_ascii=False), encoding="utf-8")
                    return i, d
                except Exception as e:
                    if a == 2:
                        return i, {"_err": repr(e)}
                    time.sleep(2 ** a)
        print("[news-llm] calling DeepSeek (workers=8) ...")
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_work, i) for i in todo]
            done = 0
            for f in as_completed(futs):
                i, d = f.result()
                results[i] = d
                done += 1
                if done % 500 == 0:
                    print("  %d/%d (%.0fs)" % (done, len(todo), time.time() - t0), flush=True)

    def _g(d, k):
        v = d.get(k)
        try:
            return float(v) if v is not None else np.nan
        except Exception:
            return np.nan
    df["op"] = df.index.map(lambda i: results.get(i, {}))
    out = pd.DataFrame({
        "date": df["date"], "stkcd": df["stkcd"],
        "llm_sent": df["op"].map(lambda d: _g(d, "sentiment")),
        "llm_strength": df["op"].map(lambda d: _g(d, "strength")),
        "event_type": df["op"].map(lambda d: d.get("event_type", "")),
    })
    out.to_parquet(SCORES_CACHE, index=False)
    print("[news-llm] wrote %s (valid sentiment=%d)" % (SCORES_CACHE, out["llm_sent"].notna().sum()))
    return out


def evaluate(op):
    px = pd.read_parquet(PLATFORM, columns=["date", "stkcd", "adj_close", "float_mktcap"])
    px["date"] = pd.to_datetime(px["date"].astype(str), format="%Y%m%d")
    px = px.dropna(subset=["adj_close"]).sort_values(["stkcd", "date"])
    g = px.groupby("stkcd", group_keys=False)
    px["fwd"] = g["adj_close"].shift(-FWD) / px["adj_close"] - 1.0
    px["lnmktcap"] = np.log(px["float_mktcap"].astype(float) + 1.0)

    # 事件类型分布
    print("\n事件类型分布:")
    print(op["event_type"].value_counts().head(8).to_string())

    op = op.copy()
    op["llm_sent_wt"] = op["llm_sent"] * op["llm_strength"]
    tds = pd.Series(np.sort(px["date"].unique()))
    op["date"] = op["date"].map(
        lambda d: tds.iloc[tds.searchsorted(d, "left")] if tds.searchsorted(d, "left") < len(tds) else pd.NaT)
    op = op.dropna(subset=["date"])
    agg = op.groupby(["date", "stkcd"], as_index=False).agg(
        llm_sent=("llm_sent", "mean"), llm_sent_wt=("llm_sent_wt", "mean"),
        llm_strength=("llm_strength", "mean"))

    df = px.merge(agg, on=["date", "stkcd"], how="inner")
    df["week"] = df["date"].dt.to_period("W")
    last = df.groupby(["stkcd", "week"])["date"].transform("max")
    wk = df[df["date"] == last].copy()
    wk["fwd_resid"] = neutralize_xs(wk, "fwd", ["lnmktcap"])

    print("\n[news-llm] 周频: 有LLM分(周,股)=%d 周均覆盖股=%.0f"
          % (len(wk), wk.groupby("date").size().mean()))
    print("\nDeepSeek 新闻因子 -> 未来5日收益 RankIC (市值中性化, NW lag=4)")
    print("%-14s %16s %8s %16s %8s"
          % ("factor", "in_2019_20 IC", "t", "oos_2025 IC", "t"))
    print("-" * 68)
    for f in ["llm_sent", "llm_sent_wt", "llm_strength"]:
        ic_all = cs_ic(wk, f, "fwd_resid")
        cells = {}
        for name, (s, e) in SEG.items():
            m = (ic_all.index >= pd.Timestamp(s)) & (ic_all.index <= pd.Timestamp(e))
            ic = ic_all[m]
            cells[name] = (ic.mean(), nw_t(ic.to_numpy(), 4)) if len(ic) else (np.nan, np.nan)
        print("%-14s %+16.4f %8.2f %+16.4f %8.2f"
              % (f, cells["in_2019_20"][0], cells["in_2019_20"][1],
                 cells["oos_2025"][0], cells["oos_2025"][1]))

    # 多空 (oos_2025, llm_sent_wt)
    ts, te = pd.Timestamp(SEG["oos_2025"][0]), pd.Timestamp(SEG["oos_2025"][1])
    sub = wk[(wk["date"] >= ts) & (wk["date"] <= te)].dropna(subset=["llm_sent_wt"])

    def _ls(gg):
        if gg["llm_sent_wt"].nunique() < 2 or len(gg) < 6:
            return np.nan
        q = gg["llm_sent_wt"].rank(method="first"); n = len(gg)
        return gg.loc[q > n * 2 / 3, "fwd"].mean() - gg.loc[q <= n / 3, "fwd"].mean()
    ls = sub.groupby("date").apply(_ls, include_groups=False).dropna()
    if len(ls):
        print("\n多空 (oos_2025, llm_sent_wt): 周均=%+.4f 胜率=%.0f%% Sharpe(52)=%.2f 期数=%d"
              % (ls.mean(), 100 * (ls > 0).mean(),
                 ls.mean() / (ls.std() + 1e-12) * math.sqrt(52), len(ls)))
    print("\n--- 对比关键词版(参考): in t=3.90, oos t=1.53, oos Sharpe=2.92 ---")
    wk.to_csv(ROOT / "artifacts" / "diag_news_llm.csv", index=False)
    print("[news-llm] wrote artifacts/diag_news_llm.csv")
    print("判读: 若 llm_sent_wt 的 oos t 明显高于关键词版(1.53) -> DeepSeek 值得全量。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-docs", type=int, default=6000)
    ap.add_argument("--go", action="store_true")
    args = ap.parse_args()
    df = load_sample(args.max_docs)
    print("[news-llm] 样本: %d 条新闻, %s~%s, 覆盖股=%d"
          % (len(df), df["date"].min().date(), df["date"].max().date(), df["stkcd"].nunique()))
    op = extract(df, go=args.go)
    if op.empty:
        return
    evaluate(op)


if __name__ == "__main__":
    main()
