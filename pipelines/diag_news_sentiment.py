# -*- coding: utf-8 -*-
"""新闻文本因子快速验证: 新闻情感/覆盖 有无 alpha (对比研报结论)。

背景: 研报文本路径已穷尽, alpha 极弱(标题情感 Sharpe~1, 对量价无增量)。转向
新闻文本(clsnews.news_info, 经 build_news_docs.py 抽成 raw_docs_news.parquet)。
新闻覆盖远广(周均~693股 vs 研报116股), 但已抽数据只覆盖 2018-2020 + 2025-2026,
与平台量价(2019-06~2025-08)重叠的有效年份是 2019/2020/2025。

复用研报诊断框架(同词典/市值中性化/NW校正), 测三个新闻因子:
  news_sent : 新闻标题/正文情感方向 (利好词-利空词, 按周聚合均值)
  news_cnt  : 新闻覆盖数 log(1+条数) —— 对比研报"覆盖=规模代理"是否同样成立
  news_chg  : 情感相对上期变化

切分(按新闻实际覆盖年份, 非原研报切分):
  in_2019_20 : 2019-01 ~ 2020-12  (样本内)
  oos_2025   : 2025-01 ~ 2025-08  (样本外)

标签: 未来5日收益, 市值中性化残差。

输入: data/raw_docs_news.parquet + data/platform/px_daily.pqt
用法: python pipelines/diag_news_sentiment.py
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PLATFORM = ROOT / "data" / "platform" / "px_daily.pqt"
NEWS = ROOT / "data" / "raw_docs_news.parquet"
FWD = 5
SEG = {
    "in_2019_20": ("2019-01-01", "2020-12-31"),
    "oos_2025":   ("2025-01-01", "2025-08-01"),
}

# 复用研报情感词典 (A股常见措辞)
POS = ["大涨", "涨停", "上涨", "增长", "高增", "强劲", "复苏", "改善", "回暖",
       "向好", "突破", "新高", "中标", "签约", "受益", "扩产", "增持", "回购",
       "超预期", "利好", "盈利", "扭亏", "提升", "稳健", "看好", "推荐", "买入"]
NEG = ["大跌", "跌停", "下跌", "下滑", "亏损", "下降", "承压", "减持", "下修",
       "风险", "警示", "处罚", "诉讼", "违规", "退市", "停牌", "爆雷", "商誉减值",
       "低于预期", "利空", "下行", "裁员", "债务", "质押", "冻结", "立案"]


def _score(text: str) -> int:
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


def main():
    # 新闻 -> 情感分
    news = pd.read_parquet(NEWS)
    news["date"] = pd.to_datetime(news["date"]).dt.normalize()
    news["sent"] = (news["title"].fillna("") + news["text"].fillna("")).map(_score)

    # 价格 + 未来5日收益 + 市值
    px = pd.read_parquet(PLATFORM, columns=["date", "stkcd", "adj_close", "float_mktcap"])
    px["date"] = pd.to_datetime(px["date"].astype(str), format="%Y%m%d")
    px = px.dropna(subset=["adj_close"]).sort_values(["stkcd", "date"])
    g = px.groupby("stkcd", group_keys=False)
    px["fwd"] = g["adj_close"].shift(-FWD) / px["adj_close"] - 1.0
    px["lnmktcap"] = np.log(px["float_mktcap"].astype(float) + 1.0)

    # 新闻发布日 snap 到交易日, 按(交易日,股)聚合
    tds = pd.Series(np.sort(px["date"].unique()))
    news["date"] = news["date"].map(
        lambda d: tds.iloc[tds.searchsorted(d, "left")] if tds.searchsorted(d, "left") < len(tds) else pd.NaT)
    news = news.dropna(subset=["date"])
    agg = news.groupby(["date", "stkcd"], as_index=False).agg(
        sent_sum=("sent", "sum"), n_news=("sent", "size"))

    df = px.merge(agg, on=["date", "stkcd"], how="left")
    df["n_news"] = df["n_news"].fillna(0.0)
    df["news_sent"] = np.where(df["n_news"] > 0, df["sent_sum"] / df["n_news"], np.nan)
    df["news_cnt"] = np.log1p(df["n_news"])

    # 周频采样
    df["week"] = df["date"].dt.to_period("W")
    last = df.groupby(["stkcd", "week"])["date"].transform("max")
    wk = df[df["date"] == last].copy()
    wk["fwd_resid"] = neutralize_xs(wk, "fwd", ["lnmktcap"])

    # 情感相对上期变化 (按股的有新闻序列)
    wk = wk.sort_values(["stkcd", "date"])
    has = wk["news_sent"].notna()
    wk["news_chg"] = wk.groupby("stkcd")["news_sent"].diff()

    cov = wk.dropna(subset=["news_sent"])
    print("[news] 周频面板: 截面=%d  有新闻情感(周,股)=%d  周均覆盖股=%.0f"
          % (wk["date"].nunique(), len(cov), cov.groupby("date").size().mean()))

    print("\n新闻文本因子 -> 未来5日收益 RankIC (市值中性化, NW lag=4)")
    print("%-12s %16s %8s %16s %8s"
          % ("factor", "in_2019_20 IC", "t", "oos_2025 IC", "t"))
    print("-" * 66)
    for f in ["news_sent", "news_cnt", "news_chg"]:
        ic_all = cs_ic(wk, f, "fwd_resid")
        cells = {}
        for name, (s, e) in SEG.items():
            m = (ic_all.index >= pd.Timestamp(s)) & (ic_all.index <= pd.Timestamp(e))
            ic = ic_all[m]
            cells[name] = (ic.mean(), nw_t(ic.to_numpy(), 4)) if len(ic) else (np.nan, np.nan)
        print("%-12s %+16.4f %8.2f %+16.4f %8.2f"
              % (f, cells["in_2019_20"][0], cells["in_2019_20"][1],
                 cells["oos_2025"][0], cells["oos_2025"][1]))

    # 多空回测 (oos_2025, news_sent)
    ts, te = pd.Timestamp(SEG["oos_2025"][0]), pd.Timestamp(SEG["oos_2025"][1])
    sub = cov[(cov["date"] >= ts) & (cov["date"] <= te)].copy()

    def _ls(gg):
        if gg["news_sent"].nunique() < 2 or len(gg) < 6:
            return np.nan
        q = gg["news_sent"].rank(method="first"); n = len(gg)
        return gg.loc[q > n * 2 / 3, "fwd"].mean() - gg.loc[q <= n / 3, "fwd"].mean()
    ls = sub.groupby("date").apply(_ls, include_groups=False).dropna()
    if len(ls):
        sharpe = ls.mean() / (ls.std() + 1e-12) * math.sqrt(52)
        print("\n多空回测 (oos_2025, news_sent 3组 top-bottom, 周度):")
        print("  L/S周均=%+.4f 胜率=%.0f%% 年化Sharpe(52)=%.2f 期数=%d"
              % (ls.mean(), 100 * (ls > 0).mean(), sharpe, len(ls)))

    cov[["date", "stkcd", "news_sent", "news_cnt", "fwd", "fwd_resid"]].to_csv(
        ROOT / "artifacts" / "diag_news_sentiment.csv", index=False)
    print("\n[news] wrote artifacts/diag_news_sentiment.csv")
    print("判读: 新闻覆盖周均~693股 >> 研报116股。若 news_sent 的 oos t>2 且 Sharpe>1,")
    print("      且优于研报情感 -> 新闻路线值得投入(补跑2021-2024+完整pipeline)。")


if __name__ == "__main__":
    main()
