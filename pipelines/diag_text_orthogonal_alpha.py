# -*- coding: utf-8 -*-
"""元问题: 文本能否挖出"不可计算的 alpha"? —— 正交残差检验。

研究命题(用户原话): 做研报/新闻文本因子, 是想看模型能否从文本里挖出量价等
"可计算"因子捕捉不到的独立 alpha。

判据: 把文本因子【对全部量价因子横截面回归取残差】(剥掉所有可计算成分),
看残差是否仍有显著 alpha:
  - 残差仍显著 -> 文本有不可计算的 alpha (信息是新的);
  - 残差归零   -> 文本只是量价的另一种表达 (无新信息)。

对【新闻 LLM 情感】(日频, 已验证 oos fwd_1~2 t=5.0)做此检验。量价控制变量:
  rev_1d(反转) / mom(动量) / liq(流动性) / size(小市值) / lowvol(低波) / turn(换手)

输出每个 horizon:
  raw_IC   : 新闻情感原始 IC
  resid_IC : 对量价正交后残差 IC (= 不可计算的 alpha)
  retain   : resid_IC / raw_IC (信息保留比例)

零成本: 用现有 6000 条 LLM 打分(日均~10股, 样本偏小, 结论为方向性)。
输入: data/news_llm_scores.parquet + data/platform/px_daily.pqt
用法: python pipelines/diag_text_orthogonal_alpha.py
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PLATFORM = ROOT / "data" / "platform" / "px_daily.pqt"
SCORES = ROOT / "data" / "news_llm_scores.parquet"

HORIZONS = [1, 2, 3, 5]
QV_FACTORS = ["rev_1d", "mom", "liq", "size", "lowvol", "turn"]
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


def resid_xs(df, ycol, xcols, date_col="date"):
    """逐截面把 ycol 对 xcols 回归取残差 (xcols 先 z-score)。"""
    out = pd.Series(np.nan, index=df.index)
    for _, g in df.groupby(date_col):
        sub = g[[ycol] + xcols].dropna()
        if len(sub) < len(xcols) + 5:
            continue
        X = sub[xcols].to_numpy(float)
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


def build():
    px = pd.read_parquet(PLATFORM, columns=["date", "stkcd", "adj_close", "amount",
                                            "turnover", "float_mktcap"])
    px["date"] = pd.to_datetime(px["date"].astype(str), format="%Y%m%d")
    px = px.dropna(subset=["adj_close"]).sort_values(["stkcd", "date"])
    g = px.groupby("stkcd", group_keys=False)
    px["ret1"] = g["adj_close"].pct_change(fill_method=None)
    for h in HORIZONS:
        px["fwd_%d" % h] = g["adj_close"].shift(-h) / px["adj_close"] - 1.0
    px["c_21"] = g["adj_close"].shift(21)
    px["c_252"] = g["adj_close"].shift(252)
    px["mom"] = px["c_21"] / px["c_252"] - 1.0
    px["rev_1d"] = -px["ret1"]
    px["vol60"] = g["ret1"].rolling(60, min_periods=30).std().reset_index(level=0, drop=True)
    px["lowvol"] = -px["vol60"]
    px["liq"] = -np.log(g["amount"].rolling(20, min_periods=10).mean()
                        .reset_index(level=0, drop=True) + 1.0)
    px["turn"] = g["turnover"].rolling(20, min_periods=10).mean().reset_index(level=0, drop=True)
    px["size"] = -np.log(px["float_mktcap"].astype(float) + 1.0)
    px["lnmktcap"] = np.log(px["float_mktcap"].astype(float) + 1.0)

    op = pd.read_parquet(SCORES)
    op["date"] = pd.to_datetime(op["date"]).dt.normalize()
    op["news"] = op["llm_sent"] * op["llm_strength"].fillna(1.0)
    tds = pd.Series(np.sort(px["date"].unique()))
    op["date"] = op["date"].map(
        lambda d: tds.iloc[tds.searchsorted(d, "left")] if tds.searchsorted(d, "left") < len(tds) else pd.NaT)
    op = op.dropna(subset=["date"])
    agg = op.groupby(["date", "stkcd"], as_index=False).agg(news=("news", "mean"))

    df = px.merge(agg, on=["date", "stkcd"], how="inner")
    return df


def main():
    df = build()
    print("[ortho] 日频面板: (日,股)=%d  日均覆盖股=%.1f  (现有打分稀疏, 方向性结论)"
          % (len(df), df.groupby("date").size().mean()))

    # 先看 news 与各量价因子的截面相关 (是不是独立信息)
    print("\n【新闻情感 vs 量价因子 截面相关 (全样本)】")
    cors = {}
    for f in QV_FACTORS:
        s = df[["news", f]].dropna()
        cors[f] = s["news"].corr(s[f]) if len(s) > 10 else np.nan
    print("  " + "  ".join("%s=%+.2f" % (f, cors[f]) for f in QV_FACTORS))

    for seg_name, (s, e) in SEG.items():
        sub = df[(df["date"] >= pd.Timestamp(s)) & (df["date"] <= pd.Timestamp(e))].copy()
        # 对每个 horizon: 收益先市值中性化, 再 (a)原始IC (b)news对量价正交后残差的IC
        print("\n" + "=" * 74)
        print("[%s] 截面=%d 日均股=%.1f" % (seg_name, sub["date"].nunique(),
                                          sub.groupby("date").size().mean()))
        print("%-8s %14s %16s %10s" % ("horizon", "raw news IC(t)",
                                       "正交残差 IC(t)", "信息保留"))
        print("-" * 74)
        rows = []
        for h in HORIZONS:
            yc = "fwd_%d" % h
            sub["y_resid"] = resid_xs(sub, yc, ["lnmktcap"])           # 收益剥市值
            # news 对全部量价因子正交 -> 纯文本残差
            sub["news_ortho"] = resid_xs(sub, "news", QV_FACTORS)
            ic_raw = cs_ic(sub, "news", "y_resid")
            ic_res = cs_ic(sub, "news_ortho", "y_resid")
            t_raw = nw_t(ic_raw.to_numpy(), max(h - 1, 0))
            t_res = nw_t(ic_res.to_numpy(), max(h - 1, 0))
            retain = ic_res.mean() / ic_raw.mean() if abs(ic_raw.mean()) > 1e-9 else np.nan
            print("%-8s %+.4f(%5.1f) %+.4f(%5.1f) %9.0f%%"
                  % ("fwd_%d" % h, ic_raw.mean(), t_raw, ic_res.mean(), t_res, 100 * retain))
            rows.append((seg_name, h, ic_raw.mean(), t_raw, ic_res.mean(), t_res, retain))

    print("\n判读: 看 oos_2025。若正交残差 IC 的 t 仍显著(>2)且信息保留>50% ->")
    print("      文本含【不可计算的 alpha】(量价无法解释的新信息); ")
    print("      若残差 t 大幅缩水/归零 -> 文本信号只是量价的重新表达。")


if __name__ == "__main__":
    main()
