# -*- coding: utf-8 -*-
"""聚焦验证: 2025 高密度样本上, DeepSeek 情感 vs 关键词情感 谁更强(公平对比)。

上一轮 diag_news_llm.py 把 6000 条摊到 2019-2025 全市场, 周均仅 11 股 -> 落入
密度陷阱, DeepSeek vs 关键词无法干净对比。本脚本聚焦 2025-01~08(31周), 抽
~12000 条提升密度(周均~300股), 关键: 在【同一批样本、同一组截面】上同时算两个
因子的 IC, 公平对比。31 周全做 walk-forward(不分内外, 给单一汇总 t)。

两个因子(同一批新闻):
  kw_sent  : 关键词词典情感 (复用 diag_news_sentiment 词表)
  llm_sent : DeepSeek 情感 × 重要性 (llm_sent_wt)

判读: 同密度同截面下, llm 的 wf_t 明显高于 kw -> DeepSeek 增量真实, 值得全量;
      若相当或更低 -> 关键词已够, 省下全量 LLM 成本。

输入: data/raw_docs_news.parquet + data/platform/px_daily.pqt + DEEPSEEK_API_KEY
缓存: cache/news_llm/<hash>.json (复用上一轮)
用法: python pipelines/diag_news_focus.py [--max-docs N] [--go]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PLATFORM = ROOT / "data" / "platform" / "px_daily.pqt"
NEWS = ROOT / "data" / "raw_docs_news.parquet"
CACHE_DIR = ROOT / "cache" / "news_llm"
MODEL = "deepseek-chat"
FWD = 5
WIN = ("2025-01-01", "2025-08-01")

POS = ["大涨", "涨停", "上涨", "增长", "高增", "强劲", "复苏", "改善", "回暖",
       "向好", "突破", "新高", "中标", "签约", "受益", "扩产", "增持", "回购",
       "超预期", "利好", "盈利", "扭亏", "提升", "稳健", "看好", "推荐", "买入"]
NEG = ["大跌", "跌停", "下跌", "下滑", "亏损", "下降", "承压", "减持", "下修",
       "风险", "警示", "处罚", "诉讼", "违规", "退市", "停牌", "爆雷", "商誉减值",
       "低于预期", "利空", "下行", "裁员", "债务", "质押", "冻结", "立案"]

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


def _kw_score(text):
    if not text:
        return 0
    return sum(1 for w in POS if w in text) - sum(1 for w in NEG if w in text)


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


def load_sample(max_docs):
    df = pd.read_parquet(NEWS)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df[(df["date"] >= pd.Timestamp(WIN[0])) & (df["date"] <= pd.Timestamp(WIN[1]))].copy()
    df["news_text"] = (df["title"].fillna("") + " " + df["text"].fillna("")).str.slice(0, 1000)
    df["kw_sent"] = df["news_text"].map(_kw_score)
    if max_docs and len(df) > max_docs:
        df["_m"] = df["date"].dt.to_period("W")
        frac = max_docs / len(df)
        df = df.groupby("_m", group_keys=False).apply(
            lambda g: g.sample(max(1, int(round(len(g) * frac))), random_state=42),
            include_groups=True).drop(columns="_m")
    return df.reset_index(drop=True)


def get_llm(df, go):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    df["h"] = df["news_text"].map(_hash)
    results, todo = {}, []
    for i, r in df.iterrows():
        p = CACHE_DIR / ("%s.json" % r["h"])
        if p.exists():
            results[i] = json.loads(p.read_text(encoding="utf-8"))
        else:
            todo.append(i)
    print("[focus] docs=%d cached=%d todo_api=%d" % (len(df), len(results), len(todo)))
    print("[focus] 预计补抽 input ≈ %.1f万 token (约 RMB %.2f)" % (len(todo) * 750 / 1e4, len(todo) * 750 / 1e6))
    if todo and not go:
        print("[focus] DRY-RUN: 未加 --go, 不调用 LLM。")
        return None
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
        print("[focus] calling DeepSeek (workers=8) ...")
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
    df["llm_sent_raw"] = df["op"].map(lambda d: _g(d, "sentiment"))
    df["llm_strength"] = df["op"].map(lambda d: _g(d, "strength"))
    df["llm_sent"] = df["llm_sent_raw"] * df["llm_strength"]
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-docs", type=int, default=12000)
    ap.add_argument("--go", action="store_true")
    args = ap.parse_args()

    df = load_sample(args.max_docs)
    print("[focus] 2025样本: %d 条, %s~%s, 股票=%d"
          % (len(df), df["date"].min().date(), df["date"].max().date(), df["stkcd"].nunique()))
    df = get_llm(df, args.go)
    if df is None:
        return

    px = pd.read_parquet(PLATFORM, columns=["date", "stkcd", "adj_close", "float_mktcap"])
    px["date"] = pd.to_datetime(px["date"].astype(str), format="%Y%m%d")
    px = px.dropna(subset=["adj_close"]).sort_values(["stkcd", "date"])
    g = px.groupby("stkcd", group_keys=False)
    px["fwd"] = g["adj_close"].shift(-FWD) / px["adj_close"] - 1.0
    px["lnmktcap"] = np.log(px["float_mktcap"].astype(float) + 1.0)

    tds = pd.Series(np.sort(px["date"].unique()))
    df["date"] = df["date"].map(
        lambda d: tds.iloc[tds.searchsorted(d, "left")] if tds.searchsorted(d, "left") < len(tds) else pd.NaT)
    df = df.dropna(subset=["date"])
    # 同一批新闻聚合两个因子 (公平: 同截面同股票)
    agg = df.groupby(["date", "stkcd"], as_index=False).agg(
        kw_sent=("kw_sent", "mean"), llm_sent=("llm_sent", "mean"))

    m = px.merge(agg, on=["date", "stkcd"], how="inner")
    m["week"] = m["date"].dt.to_period("W")
    last = m.groupby(["stkcd", "week"])["date"].transform("max")
    wk = m[m["date"] == last].copy()
    wk["fwd_resid"] = neutralize_xs(wk, "fwd", ["lnmktcap"])

    print("[focus] 周频: (周,股)=%d  周均覆盖股=%.0f  两因子相关=%.2f"
          % (len(wk), wk.groupby("date").size().mean(),
             wk[["kw_sent", "llm_sent"]].corr().iloc[0, 1]))

    print("\n同密度同截面 公平对比 -> 未来5日收益 RankIC (市值中性化, 31周全做样本外)")
    print("%-10s %12s %8s %8s %8s" % ("factor", "IC_mean", "wf_t", "frac>0", "Sharpe"))
    print("-" * 52)
    for f in ["kw_sent", "llm_sent"]:
        ic = cs_ic(wk, f, "fwd_resid")
        sub = wk.dropna(subset=[f])

        def _ls(gg):
            if gg[f].nunique() < 2 or len(gg) < 6:
                return np.nan
            q = gg[f].rank(method="first"); n = len(gg)
            return gg.loc[q > n * 2 / 3, "fwd"].mean() - gg.loc[q <= n / 3, "fwd"].mean()
        ls = sub.groupby("date").apply(_ls, include_groups=False).dropna()
        sharpe = ls.mean() / (ls.std() + 1e-12) * math.sqrt(52) if len(ls) else float("nan")
        print("%-10s %+12.4f %8.2f %7.0f%% %8.2f"
              % (f, ic.mean(), nw_t(ic.to_numpy(), 4), 100 * (ic > 0).mean(), sharpe))

    wk.to_csv(ROOT / "artifacts" / "diag_news_focus.csv", index=False)
    print("\n[focus] wrote artifacts/diag_news_focus.csv")
    print("判读: llm_sent 的 wf_t 明显 > kw_sent -> DeepSeek 增量真实, 值得全量;")
    print("      若相当/更低 -> 关键词已够, 不必烧全量 LLM。")


if __name__ == "__main__":
    main()
