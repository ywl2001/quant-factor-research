"""
因子庫 Factor library
--------------------
全部是學術文獻中公開的經典因子（非 WorldQuant 平台上的任何 Alpha）。
慣例：因子值越大 → 預期未來報酬越高。每個因子在 t 日只使用 t 日（含）以前的資料，
回測時再延遲一天進場，避免前視偏差 (look-ahead bias)。

參考文獻：
- Jegadeesh & Titman (1993) 動能
- Jegadeesh (1990), Lehmann (1990) 短期反轉
- Ang, Hodrick, Xing & Zhang (2006) 特質波動 / 低波動
- Amihud (2002) 非流動性
- Bali, Cakici & Whitelaw (2011) MAX 彩券效應
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Panel

FACTOR_REGISTRY: dict[str, callable] = {}


def register(name: str, family: str, hypothesis: str):
    """把因子登記進研究目錄，附上「經濟假說」——面試時最常被問的就是這個"""

    def deco(fn):
        fn.family, fn.hypothesis = family, hypothesis
        FACTOR_REGISTRY[name] = fn
        return fn

    return deco


@register("mom_12_1", "動能", "投資人對資訊反應不足，過去12個月贏家（跳過最近1個月）持續贏")
def mom_12_1(p: Panel) -> pd.DataFrame:
    return p.close.shift(21) / p.close.shift(252) - 1


@register("mom_6_1", "動能", "較短視窗的動能，反應較快、換手較高")
def mom_6_1(p: Panel) -> pd.DataFrame:
    return p.close.shift(21) / p.close.shift(126) - 1


@register("rev_5d", "反轉", "短期流動性衝擊與過度反應，一週輸家短期反彈")
def rev_5d(p: Panel) -> pd.DataFrame:
    return -(p.close / p.close.shift(5) - 1)


@register("rev_21d", "反轉", "一個月反轉效應")
def rev_21d(p: Panel) -> pd.DataFrame:
    return -(p.close / p.close.shift(21) - 1)


@register("low_vol_60d", "風險", "低波動異象：槓桿限制使投資人高估高波動股")
def low_vol_60d(p: Panel) -> pd.DataFrame:
    return -p.returns.rolling(60, min_periods=40).std()


@register("idio_vol_60d", "風險", "特質波動越低，未來報酬越高 (AHXZ 2006)")
def idio_vol_60d(p: Panel) -> pd.DataFrame:
    r = p.returns
    mkt = r.mean(axis=1)
    # 滾動 beta 後取殘差波動
    cov = r.rolling(60, min_periods=40).cov(mkt)
    var = mkt.rolling(60, min_periods=40).var()
    beta = cov.div(var, axis=0)
    resid = r - beta.mul(mkt, axis=0)
    return -resid.rolling(60, min_periods=40).std()


@register("max_21d", "行為", "彩券偏好：投資人追逐近期單日暴漲股，使其被高估")
def max_21d(p: Panel) -> pd.DataFrame:
    return -p.returns.rolling(21, min_periods=15).max()


@register("amihud_illiq", "流動性", "非流動性溢酬：流動性差的股票需要更高報酬補償")
def amihud_illiq(p: Panel) -> pd.DataFrame:
    illiq = p.returns.abs() / p.dollar_volume.replace(0, np.nan)
    return np.log(illiq.rolling(21, min_periods=15).mean() + 1e-12)


@register("vol_price_corr", "量價", "價量背離：量增價跌的股票資訊含量較低，量價相關越低越好")
def vol_price_corr(p: Panel) -> pd.DataFrame:
    return -p.returns.rolling(20, min_periods=15).corr(p.volume.pct_change(fill_method=None))


@register("turnover_shock", "量價", "異常成交量（相對自身歷史）帶有關注度溢酬")
def turnover_shock(p: Panel) -> pd.DataFrame:
    v = np.log(p.volume.replace(0, np.nan))
    return v.rolling(5).mean() - v.rolling(60, min_periods=40).mean()


def compute_all(p: Panel, names=None) -> dict[str, pd.DataFrame]:
    names = names or list(FACTOR_REGISTRY)
    return {n: FACTOR_REGISTRY[n](p).replace([np.inf, -np.inf], np.nan) for n in names}


def catalog() -> pd.DataFrame:
    """研究目錄：因子名稱、家族、經濟假說"""
    return pd.DataFrame(
        [(n, f.family, f.hypothesis) for n, f in FACTOR_REGISTRY.items()],
        columns=["factor", "family", "hypothesis"],
    )
