# -*- coding: utf-8 -*-
"""零成本前置: 用已有 6000 条 LLM 打分, 把新闻情感因子评估改成【日频】。

目的: 全量打分(254k条≈RMB300, 8-10h)前, 先确认 LLM 新闻情感在日频截面上
信号还在不在、衰减多快。现有打分(news_llm_scores.parquet)是 2019-20+2025 稀疏
抽样, 日频下每天股票数少、统计偏弱, 故只看"信号方向/衰减形态", 不下最终结论。

对每个【交易日】横截面, 测 llm_sent / llm_sent_wt 对未来 1/2/3/5/10 日收益的
RankIC(市值中性化残差, NW校正)。看:
  - IC 是否随持仓期衰减(像反转那样 fwd_1 强 fwd_5 弱?)
  - 哪个持仓周期最优 -> 定全量日频策略的调仓频率

输入: data/news_llm_scores.parquet + data/platform/px_daily.pqt
用法: python pipelines/diag_news_daily.py
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PLATFORM = ROOT / "data" / "platform" / "px_daily.pqt"
SCORES = ROOT / "data" / "news_llm_scores.parquet"

HORIZONS = [1, 2, 3, 5, 10]
SEG = {
    "in_2019_20": ("2019-01-01", "2020-12-31"),
    "oos_2025":   ("2025-01-01", "2025-08-01"),
}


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


def main():
    op = pd.read_parquet(SCORES)
    op["date"] = pd.to_datetime(op["date"]).dt.normalize()
    op["llm_sent_wt"] = op["llm_sent"] * op["llm_strength"]
    print("[daily] LLM打分: %d 条, 有效情感=%d" % (len(op), op["llm_sent"].notna().sum()))

    px = pd.read_parquet(PLATFORM, columns=["date", "stkcd", "adj_close", "float_mktcap"])
    px["date"] = pd.to_datetime(px["date"].astype(str), format="%Y%m%d")
    px = px.dropna(subset=["adj_close"]).sort_values(["stkcd", "date"])
    g = px.groupby("stkcd", group_keys=False)
    for h in HORIZONS:
        px["fwd_%d" % h] = g["adj_close"].shift(-h) / px["adj_close"] - 1.0
    px["lnmktcap"] = np.log(px["float_mktcap"].astype(float) + 1.0)

    # 新闻发布日 snap 到当日或之后首个交易日
    tds = pd.Series(np.sort(px["date"].unique()))
    op["date"] = op["date"].map(
        lambda d: tds.iloc[tds.searchsorted(d, "left")] if tds.searchsorted(d, "left") < len(tds) else pd.NaT)
    op = op.dropna(subset=["date"])
    # 同(日,股)多条新闻 -> 均值聚合 (这就是日频截面)
    agg = op.groupby(["date", "stkcd"], as_index=False).agg(
        llm_sent=("llm_sent", "mean"), llm_sent_wt=("llm_sent_wt", "mean"))

    df = px.merge(agg, on=["date", "stkcd"], how="inner")
    # 日频残差收益 (每个 horizon 各自中性化)
    for h in HORIZONS:
        df["resid_%d" % h] = neutralize_xs(df, "fwd_%d" % h, ["lnmktcap"])

    daily_cov = df.groupby("date").size()
    print("[daily] 日频截面: (日,股)=%d  日度截面数=%d  日均覆盖股=%.1f (中位%d)"
          % (len(df), df["date"].nunique(), daily_cov.mean(), int(daily_cov.median())))
    print("  注: 现有打分稀疏, 日均覆盖低; 全量打分后日均~158股(已估)。\n")

    for seg_name, (s, e) in SEG.items():
        sub = df[(df["date"] >= pd.Timestamp(s)) & (df["date"] <= pd.Timestamp(e))]
        print("=" * 70)
        print("[%s] 日均覆盖股=%.1f  截面数=%d"
              % (seg_name, sub.groupby("date").size().mean(), sub["date"].nunique()))
        print("%-14s" % "factor" + "".join("  fwd_%-2d(t)  " % h for h in HORIZONS))
        print("-" * 70)
        for f in ["llm_sent", "llm_sent_wt"]:
            cells = []
            for h in HORIZONS:
                ic = cs_ic(sub, f, "resid_%d" % h)
                tv = nw_t(ic.to_numpy(), max(h - 1, 0))
                cells.append("%+.3f(%4.1f)" % (ic.mean(), tv))
            print("%-14s" % f + "".join("  %s" % c for c in cells))
        print()

    print("判读: 看 oos_2025 行。若 fwd_1~3 的 t 显著且 > fwd_5/10 -> 日频信号在、")
    print("      短持仓最优, 全量打分值得; 若 fwd_1~3 已 ≈0 -> 日频下信号弱, 慎烧全量。")


if __name__ == "__main__":
    main()
