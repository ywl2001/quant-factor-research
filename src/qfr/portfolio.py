"""
組合建構 Portfolio construction
------------------------------
兩個層次：
A. 訊號層：把多個因子合成一個綜合分數（等權 / 滾動 IC 加權 / ICIR 加權）
B. 資產配置層：把多個因子策略的報酬流配置成一個組合（等權 / 反波動 / 最小變異數）
所有權重都只用「過去」資料估計（expanding / rolling），確保樣本外有效。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluation import daily_ic, forward_returns


# ------------------------------------------------------------- A. 訊號合成
def combine_equal(factors: dict[str, pd.DataFrame]) -> pd.DataFrame:
    if not factors:
        return pd.DataFrame()
    stack = sum(f.fillna(0) for f in factors.values())
    count = sum(f.notna().astype(int) for f in factors.values())
    return (stack / count.replace(0, np.nan))


def combine_ic_weighted(factors: dict[str, pd.DataFrame], close: pd.DataFrame,
                        horizon: int = 5, window: int = 252, use_icir: bool = True,
                        long_only_weights: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    依過去 window 天的 IC（或 ICIR）決定各因子權重。
    注意：t 日能用的 IC 只到 t-horizon-1（未來報酬要等 horizon+1 天才實現）→ 額外 shift。
    """
    if not factors:
        combo = pd.DataFrame(0.0, index=close.index, columns=close.columns)
        weights = pd.DataFrame(index=close.index)
        return combo, weights
    fwd = forward_returns(close, horizon)
    ics = pd.DataFrame({k: daily_ic(f, fwd) for k, f in factors.items()})
    ics = ics.reindex(close.index)
    m = ics.rolling(window, min_periods=window // 2).mean()
    if use_icir:
        m = m / ics.rolling(window, min_periods=window // 2).std()
    w = m.shift(horizon + 1)
    if long_only_weights:
        w = w.clip(lower=0)
    w = w.div(w.abs().sum(axis=1), axis=0)

    combo = None
    for k, f in factors.items():
        part = f.fillna(0).mul(w[k], axis=0)
        combo = part if combo is None else combo + part
    combo = combo.where(sum(f.notna().astype(int) for f in factors.values()) > 0)
    return combo, w


# ------------------------------------------------------------- B. 配置
def ledoit_wolf_cov(X: np.ndarray) -> np.ndarray:
    """Ledoit-Wolf 收縮共變異數：樣本少、資產多時比樣本共變異數穩定很多"""
    X = X - X.mean(0)
    n, p = X.shape
    S = X.T @ X / n
    mu = np.trace(S) / p
    F = mu * np.eye(p)
    d2 = np.sum((S - F) ** 2)
    b2 = sum(np.sum((np.outer(x, x) - S) ** 2) for x in X) / n ** 2
    shrink = min(b2, d2) / d2 if d2 > 0 else 1.0
    return shrink * F + (1 - shrink) * S


def min_variance_weights(cov: np.ndarray, long_only: bool = True) -> np.ndarray:
    inv = np.linalg.pinv(cov)
    w = inv @ np.ones(len(cov))
    w = w / w.sum()
    if long_only:
        w = np.clip(w, 0, None)
        w = w / w.sum()
    return w


def allocate(strategy_returns: pd.DataFrame, method: str = "min_var",
             window: int = 252, rebalance: int = 21) -> tuple[pd.Series, pd.DataFrame]:
    """用過去 window 天的報酬估計權重，每 rebalance 天更新一次（樣本外）"""
    R = strategy_returns.fillna(0)
    weights = pd.DataFrame(np.nan, R.index, R.columns)
    for t in range(window, len(R), rebalance):
        hist = R.iloc[t - window:t].values
        if method == "equal":
            w = np.ones(R.shape[1]) / R.shape[1]
        elif method == "inv_vol":
            v = hist.std(0)
            w = (1 / v) / (1 / v).sum()
        elif method == "min_var":
            w = min_variance_weights(ledoit_wolf_cov(hist))
        else:
            raise ValueError(method)
        weights.iloc[t] = w
    weights = weights.ffill().shift(1)                 # 次日生效
    port = (weights * R).sum(axis=1).where(weights.notna().any(axis=1)).dropna()
    return port, weights


def vol_target(r: pd.Series, target: float = 0.10, window: int = 63, cap: float = 3.0) -> pd.Series:
    """波動目標化：把組合縮放到年化 10% 波動，方便不同策略公平比較"""
    realized = r.rolling(window).std().shift(1) * np.sqrt(252)
    lev = (target / realized).clip(upper=cap)
    return (r * lev).dropna()
