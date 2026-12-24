"""
因子評估 Factor evaluation
-------------------------
回答三個問題：
1. 有沒有預測力？   → IC / Rank IC / ICIR / t 統計量（Newey-West）
2. 預測力能撐多久？ → IC 衰減 (decay)
3. 能不能賺錢？     → 分位數組合報酬、單調性、多空價差、換手率
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def forward_returns(close: pd.DataFrame, horizon: int = 5, delay: int = 1) -> pd.DataFrame:
    """
    t 日因子對應的未來報酬：從 t+delay 收盤 到 t+delay+horizon 收盤。
    delay=1 表示「今天收盤算出訊號，明天收盤才成交」，避免用到當天收盤價交易的偏差。
    """
    return close.shift(-(delay + horizon)) / close.shift(-delay) - 1


def daily_ic(
    factor: pd.DataFrame, fwd: pd.DataFrame, method: str = "spearman", min_obs: int = 20
) -> pd.Series:
    """逐日橫斷面相關係數。spearman = Rank IC（較穩健，業界主流）"""
    f, r = factor.align(fwd, join="inner")
    if method == "spearman":
        f, r = f.rank(axis=1), r.rank(axis=1)
    valid = f.notna() & r.notna()
    f, r = f.where(valid), r.where(valid)
    fc = f.sub(f.mean(axis=1), axis=0)
    rc = r.sub(r.mean(axis=1), axis=0)
    ic = (fc * rc).sum(axis=1) / np.sqrt((fc**2).sum(axis=1) * (rc**2).sum(axis=1))
    return ic.where(valid.sum(axis=1) >= min_obs).dropna()


def newey_west_t(x: pd.Series, lags: int | None = None) -> float:
    """
    Newey-West t 統計量。重疊的未來報酬（例如 5 日報酬每天算一次）會讓 IC 序列自相關，
    普通 t 檢定會高估顯著性 → 必須用 HAC 標準誤修正。
    """
    x = x.dropna().values
    n = len(x)
    if n < 10:
        return np.nan
    lags = lags if lags is not None else int(4 * (n / 100) ** (2 / 9))
    e = x - x.mean()
    s = e @ e / n
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        s += 2 * w * (e[L:] @ e[:-L]) / n
    return x.mean() / np.sqrt(s / n)


def ic_summary(ic: pd.Series, horizon: int = 5) -> dict:
    return {
        "IC_mean": ic.mean(),
        "IC_std": ic.std(),
        "ICIR": ic.mean() / ic.std(),
        "ICIR_annual": ic.mean() / ic.std() * np.sqrt(252 / horizon),
        "t_naive": ic.mean() / ic.std() * np.sqrt(len(ic)),
        "t_NW": newey_west_t(ic, lags=horizon),
        "IC>0_ratio": (ic > 0).mean(),
        "n_days": len(ic),
    }


def ic_decay(
    factor: pd.DataFrame, close: pd.DataFrame, horizons=(1, 2, 5, 10, 21, 42, 63)
) -> pd.Series:
    """不同持有期的平均 Rank IC → 決定換倉頻率"""
    return pd.Series(
        {h: daily_ic(factor, forward_returns(close, h)).mean() for h in horizons}, name="RankIC"
    )


def quantile_returns(
    factor: pd.DataFrame, close: pd.DataFrame, n_q: int = 5, horizon: int = 5
) -> pd.DataFrame:
    """
    每 horizon 天依因子分成 n_q 組，計算各組下一期的等權報酬（非重疊）。
    好因子應呈現 Q1 < Q2 < … < Q5 的「單調性」。
    """
    fwd = forward_returns(close, horizon)
    dates = factor.index[::horizon]
    rows = {}
    for dt in dates:
        f, r = factor.loc[dt], fwd.loc[dt]
        ok = f.notna() & r.notna()
        if ok.sum() < n_q * 5:
            continue
        q = pd.qcut(f[ok].rank(method="first"), n_q, labels=False) + 1
        rows[dt] = r[ok].groupby(q).mean()
    out = pd.DataFrame(rows).T
    out.columns = [f"Q{c}" for c in out.columns]
    quantile_cols = [f"Q{q}" for q in range(1, n_q + 1)]
    out = out.reindex(columns=quantile_cols)
    out["LS"] = out[quantile_cols[-1]].sub(out[quantile_cols[0]])
    return out


def monotonicity(qret: pd.DataFrame) -> float:
    """各分位平均報酬與組別序號的 Spearman 相關（1 = 完美單調）"""
    m = qret.drop(columns="LS").mean()
    return stats.spearmanr(np.arange(len(m)), m.values).correlation


def meets_threshold_with_float_tolerance(values: pd.Series, threshold: float) -> pd.Series:
    """Include the immediately adjacent float below a threshold."""
    return values.ge(np.nextafter(threshold, -np.inf))


def select_factors(
    ev_is: pd.DataFrame, corr: pd.DataFrame, max_corr: float = 0.7, k_explore: int = 3
) -> tuple[list[str], list[str], str]:
    """
    只用樣本內結果篩選因子，回傳 (入選, 需反向, 模式)。

    前提（所有模式）：Rank IC 與多空報酬 LS_ann_ret 方向一致，否則排序有效卻賺不到錢。
    strict      : 另需 |t|>2、方向調整後單調性≥0.8
    exploratory : 沒有因子通過 strict 時，取 |ICIR| 最高的 k_explore 個
    none        : 沒有任何因子方向一致
    """
    sign = np.sign(ev_is["IC_mean"])
    consistent = sign * np.sign(ev_is["LS_ann_ret"]) > 0
    ranked = ev_is[consistent].sort_values("ICIR", key=abs, ascending=False)

    def dedupe(names, k_max=None):
        kept = []
        for name in names:
            if all(abs(corr.loc[name, k]) < max_corr for k in kept):
                kept.append(name)
            if k_max and len(kept) >= k_max:
                break
        return kept

    mono = ranked["monotonicity"] * sign.reindex(ranked.index)
    strict = ranked[(ranked["t_NW"].abs() > 2) & meets_threshold_with_float_tolerance(mono, 0.8)]
    selected, mode = dedupe(strict.index), "strict"
    if not selected:
        selected, mode = dedupe(ranked.index, k_explore), "exploratory"
    if not selected:
        mode = "none"
    return selected, [k for k in selected if sign[k] < 0], mode


def factor_turnover(factor: pd.DataFrame, n_q: int = 5, horizon: int = 5) -> float:
    """頂端分位成分的平均換手（每期有多少比例的股票被換掉）"""
    dates = factor.index[::horizon]
    tops, prev = [], None
    for dt in dates:
        f = factor.loc[dt].dropna()
        if len(f) < n_q * 5:
            continue
        top = set(f[f >= f.quantile(1 - 1 / n_q)].index)
        if prev:
            tops.append(1 - len(top & prev) / len(prev))
        prev = top
    return float(np.mean(tops)) if tops else np.nan


def factor_autocorr(factor: pd.DataFrame, lag: int = 5) -> float:
    """因子排名自相關：越高 → 越穩定、交易成本越低"""
    r = factor.rank(axis=1)
    return daily_ic(r, r.shift(-lag), method="pearson").mean()


def evaluate_factor(name: str, factor: pd.DataFrame, close: pd.DataFrame, horizon: int = 5) -> dict:
    fwd = forward_returns(close, horizon)
    ic = daily_ic(factor, fwd)
    q = quantile_returns(factor, close, horizon=horizon)
    periods = 252 / horizon
    ls = q["LS"].dropna()
    res = {"factor": name, **ic_summary(ic, horizon)}
    res.update(
        {
            "LS_ann_ret": ls.mean() * periods,
            "LS_sharpe": ls.mean() / ls.std() * np.sqrt(periods),
            "monotonicity": monotonicity(q),
            "top_turnover": factor_turnover(factor, horizon=horizon),
            "autocorr": factor_autocorr(factor, horizon),
        }
    )
    return res
