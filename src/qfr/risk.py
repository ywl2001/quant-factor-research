"""
風險分析 Risk analysis
---------------------
績效指標、尾部風險、市場曝險、因子相關性、滾動穩定度。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ANN = 252


def max_drawdown(r: pd.Series) -> float:
    eq = (1 + r).cumprod()
    return float((eq / eq.cummax() - 1).min())


def drawdown_series(r: pd.Series) -> pd.Series:
    eq = (1 + r).cumprod()
    return eq / eq.cummax() - 1


def perf_stats(r: pd.Series, benchmark: pd.Series | None = None) -> dict:
    r = r.dropna()
    ann_ret = (1 + r).prod() ** (ANN / len(r)) - 1
    vol = r.std() * np.sqrt(ANN)
    down = r[r < 0].std() * np.sqrt(ANN)
    mdd = max_drawdown(r)
    var95 = r.quantile(0.05)
    out = {
        "ann_return": ann_ret,
        "ann_vol": vol,
        "sharpe": r.mean() / r.std() * np.sqrt(ANN),
        "sortino": r.mean() * ANN / down if down > 0 else np.nan,
        "max_drawdown": mdd,
        "calmar": ann_ret / abs(mdd) if mdd < 0 else np.nan,
        "VaR95_daily": var95,
        "CVaR95_daily": r[r <= var95].mean(),
        "skew": r.skew(),
        "kurtosis": r.kurt(),
        "hit_rate": (r > 0).mean(),
    }
    if benchmark is not None:
        b = benchmark.reindex(r.index).fillna(0)
        beta = np.cov(r, b)[0, 1] / b.var()
        out["beta_to_mkt"] = beta
        out["corr_to_mkt"] = r.corr(b)
    return out


def rolling_sharpe(r: pd.Series, window: int = 252) -> pd.Series:
    return r.rolling(window).mean() / r.rolling(window).std() * np.sqrt(ANN)


def yearly_returns(r: pd.Series) -> pd.Series:
    return r.groupby(r.index.year).apply(lambda x: (1 + x).prod() - 1)


def factor_correlation(factors: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """因子間平均橫斷面 Rank 相關 → 判斷是否只是同一個訊號換個包裝"""
    from .evaluation import daily_ic

    names = list(factors)
    m = pd.DataFrame(np.eye(len(names)), names, names)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            c = daily_ic(factors[a], factors[b]).mean()
            m.loc[a, b] = m.loc[b, a] = c
    return m


def return_correlation(series: dict[str, pd.Series]) -> pd.DataFrame:
    return pd.DataFrame(series).corr()


def size_exposure(dollar_volume: pd.DataFrame, window: int = 60) -> pd.DataFrame:
    """規模代理：平均成交金額取對數。成交金額為 0 視為缺值，避免 log(0) 讓整天的曝險失效。"""
    traded = dollar_volume.where(dollar_volume > 0)
    return np.log(traded.rolling(window, min_periods=window // 2).mean())


def exposure_report(weights: pd.DataFrame, exposures: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """投組對各風格（beta、規模、波動）的平均曝險，接近 0 表示中性"""
    rows = {}
    for k, e in exposures.items():
        z = e.sub(e.mean(axis=1), axis=0).div(e.std(axis=1), axis=0)
        rows[k] = (weights * z.reindex_like(weights)).sum(axis=1)
    return pd.DataFrame(rows).describe().T[["mean", "std", "min", "max"]]
