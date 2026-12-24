"""
構想網格 Idea grid
-----------------
用「因子家族 × 參數」系統化產生 100+ 個研究構想，並以同一套標準評估。
重點不在找到最好的那一個，而在示範：大量測試後如何用多重檢定避免被運氣騙。
"""

from __future__ import annotations

import itertools

import numpy as np

from .data import Panel


def _mom(p, L, skip):
    return p.close.shift(skip) / p.close.shift(L) - 1


def _rev(p, L):
    return -(p.close / p.close.shift(L) - 1)


def _vol(p, L):
    return -p.returns.rolling(L, min_periods=int(L * 0.7)).std()


def _max(p, L):
    return -p.returns.rolling(L, min_periods=int(L * 0.7)).max()


def _vpc(p, L):
    return -p.returns.rolling(L, min_periods=int(L * 0.7)).corr(
        p.volume.pct_change(fill_method=None)
    )


def _illiq(p, L):
    x = p.returns.abs() / p.dollar_volume.replace(0, np.nan)
    return np.log(x.rolling(L, min_periods=int(L * 0.7)).mean() + 1e-12)


def _tshock(p, short_window, long_window):
    v = np.log(p.volume.replace(0, np.nan))
    return (
        v.rolling(short_window).mean()
        - v.rolling(long_window, min_periods=int(long_window * 0.7)).mean()
    )


def _ma_gap(p, L):
    return p.close / p.close.rolling(L, min_periods=int(L * 0.7)).mean() - 1


def _high52(p, L):
    """接近 L 日高點的程度 (George & Hwang 2004)"""
    return p.close / p.close.rolling(L, min_periods=int(L * 0.7)).max()


def _low_beta(p, L):
    """Betting against beta (Frazzini & Pedersen 2014)"""
    r = p.returns
    mkt = r.mean(axis=1)
    cov = r.rolling(L, min_periods=int(L * 0.7)).cov(mkt)
    return -cov.div(mkt.rolling(L, min_periods=int(L * 0.7)).var(), axis=0)


def _skew(p, L):
    return -p.returns.rolling(L, min_periods=int(L * 0.7)).skew()


def _range(p, L):
    hl = np.log(p.high / p.low)
    return -hl.rolling(L, min_periods=int(L * 0.7)).mean()


def generate_ideas(p: Panel):
    """產生 (idea_id, family, params, factor_df) 的 generator"""
    for L, skip in itertools.product([63, 126, 189, 252], [0, 5, 21, 42]):
        yield f"mom_L{L}_s{skip}", "動能", {"L": L, "skip": skip}, _mom(p, L, skip)
    for L in [1, 2, 3, 5, 10, 15, 21, 42, 63, 126]:
        yield f"rev_L{L}", "反轉", {"L": L}, _rev(p, L)
    for L in [5, 10, 20, 40, 60, 120, 250]:
        yield f"lowvol_L{L}", "風險", {"L": L}, _vol(p, L)
    for L in [5, 10, 21, 42, 63]:
        yield f"max_L{L}", "行為", {"L": L}, _max(p, L)
    for L in [10, 20, 40, 60]:
        yield f"skew_L{L}", "行為", {"L": L}, _skew(p, L)
    for L in [5, 10, 20, 40, 60]:
        yield f"vpc_L{L}", "量價", {"L": L}, _vpc(p, L)
    for L in [5, 10, 21, 63, 126]:
        yield f"illiq_L{L}", "流動性", {"L": L}, _illiq(p, L)
    for short_window, long_window in itertools.product([1, 2, 3, 5, 10, 21], [42, 63, 126, 252]):
        yield (
            f"tshock_s{short_window}_l{long_window}",
            "量價",
            {"s": short_window, "l": long_window},
            _tshock(p, short_window, long_window),
        )
    if p.high is not None:
        for L in [5, 10, 21, 42, 63]:
            yield f"range_L{L}", "風險", {"L": L}, _range(p, L)
    for L in [5, 10, 20, 50, 100, 150, 200, 250]:
        yield f"magap_L{L}", "趨勢", {"L": L}, _ma_gap(p, L)
    for L in [63, 126, 189, 252]:
        yield f"high52_L{L}", "趨勢", {"L": L}, _high52(p, L)
    for L in [60, 120, 250]:
        yield f"lowbeta_L{L}", "風險", {"L": L}, _low_beta(p, L)
    # 交乘：動能 × 低波動（條件式構想）
    for L in [126, 252]:
        for V in [20, 60]:
            m = _mom(p, L, 21).rank(axis=1, pct=True)
            v = _vol(p, V).rank(axis=1, pct=True)
            yield f"mom{L}_x_lowvol{V}", "複合", {"L": L, "V": V}, m + v
    # 反向構想（刻意加入：理論上應無效 / 方向相反，用來檢驗流程不會「什麼都說有效」）
    for L in [63, 252]:
        yield f"anti_mom_L{L}", "對照組", {"L": L}, -_mom(p, L, 21)
