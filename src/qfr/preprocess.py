"""
因子前處理 Preprocessing
-----------------------
標準三步驟：去極值 → 中性化 → 標準化（皆為「橫斷面」逐日操作）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def winsorize_mad(f: pd.DataFrame, k: float = 5.0) -> pd.DataFrame:
    """MAD 去極值：中位數 ± k × 1.4826 × MAD，比 3σ 更不受極端值本身影響"""
    med = f.median(axis=1)
    mad = f.sub(med, axis=0).abs().median(axis=1) * 1.4826
    lo, hi = med - k * mad, med + k * mad
    return f.clip(lo, hi, axis=0)


def zscore(f: pd.DataFrame) -> pd.DataFrame:
    return f.sub(f.mean(axis=1), axis=0).div(f.std(axis=1), axis=0)


def rank_normalize(f: pd.DataFrame) -> pd.DataFrame:
    """轉成 [-0.5, 0.5] 的百分位排名，對離群值最穩健"""
    return f.rank(axis=1, pct=True) - 0.5


def neutralize(f: pd.DataFrame, exposures: dict[str, pd.DataFrame] | None = None,
               sector: pd.Series | None = None) -> pd.DataFrame:
    """
    逐日橫斷面迴歸：f = X·b + ε，取殘差 ε 作為中性化後因子。
    X 可包含產業虛擬變數、規模、beta 等 → 去除「其實只是在押產業/大小型股」的部分。
    """
    if not exposures and sector is not None:
        # 快速路徑：只做產業中性 = 產業內去平均（與虛擬變數迴歸等價）
        g = sector.reindex(f.columns)
        return f - f.T.groupby(g).transform("mean").T
    out = pd.DataFrame(np.nan, index=f.index, columns=f.columns)
    dummies = pd.get_dummies(sector).astype(float) if sector is not None else None
    for dt in f.index:
        y = f.loc[dt]
        cols = [pd.Series(1.0, index=f.columns, name="const")]
        if exposures:
            cols += [e.loc[dt].rename(k) for k, e in exposures.items()]
        X = pd.concat(cols, axis=1)
        if dummies is not None:
            X = pd.concat([X.drop(columns="const"), dummies.reindex(f.columns)], axis=1)
        ok = y.notna() & X.notna().all(axis=1)
        if ok.sum() < X.shape[1] + 10:
            continue
        Xv, yv = X[ok].values, y[ok].values
        b, *_ = np.linalg.lstsq(Xv, yv, rcond=None)
        out.loc[dt, ok[ok].index] = yv - Xv @ b
    return out


def standard_pipeline(f: pd.DataFrame, mask: pd.DataFrame | None = None,
                      sector: pd.Series | None = None,
                      exposures: dict | None = None) -> pd.DataFrame:
    if mask is not None:
        f = f.where(mask)
    f = winsorize_mad(f)
    if sector is not None or exposures:
        f = neutralize(f, exposures, sector)
    return zscore(f)
