"""
穩健性驗證 Robustness & validation
---------------------------------
量化研究最大的敵人是「過度擬合」。測試了 100 個構想，純靠運氣也會有 5 個 p<0.05。
本模組提供：
- 樣本內 / 樣本外切分
- 多重檢定修正（Bonferroni、Holm、Benjamini-Hochberg）
- Harvey, Liu & Zhu (2016) 建議的 t > 3 門檻
- Deflated Sharpe Ratio（Bailey & López de Prado 2014）
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def split_is_oos(index: pd.DatetimeIndex, oos_frac: float = 0.3):
    cut = index[int(len(index) * (1 - oos_frac))]
    return index[index < cut], index[index >= cut], cut


def multiple_testing(pvals: pd.Series, alpha: float = 0.05) -> pd.DataFrame:
    p = pvals.sort_values()
    m = len(p)
    ranks = np.arange(1, m + 1)
    holm = p.values * (m - ranks + 1)
    holm = np.maximum.accumulate(holm)  # Holm 調整後 p 值需單調不減
    bh = p.values * m / ranks
    bh = np.minimum.accumulate(bh[::-1])[::-1]
    out = pd.DataFrame(
        {
            "p_raw": p.values,
            "p_bonferroni": np.minimum(p.values * m, 1),
            "p_holm": np.minimum(holm, 1),
            "p_BH_fdr": np.minimum(bh, 1),
        },
        index=p.index,
    )
    for c in ["p_raw", "p_bonferroni", "p_holm", "p_BH_fdr"]:
        out[c.replace("p_", "sig_")] = out[c] < alpha
    return out


def trial_sharpe_std(icir_annual: pd.Series) -> float:
    """
    各構想日 Sharpe 的分散程度（以年化 ICIR / √252 近似）。
    保留正負號：先取絕對值會把兩側疊在一起，低估分散程度、高估 Deflated Sharpe。
    """
    return float((icir_annual / np.sqrt(252)).std())


def deflated_sharpe(
    sr_obs: float,
    n_trials: int,
    n_obs: int,
    sr_trials_std: float,
    skew: float = 0.0,
    kurt: float = 3.0,
) -> float:
    """
    考慮「試了 n_trials 次才挑到最好的」之後，觀察到的 Sharpe 仍顯著大於 0 的機率。
    sr 皆為「每期」Sharpe（非年化）。kurt 為一般峰度（常態 = 3）。
    """
    emc = 0.5772156649
    sr0 = sr_trials_std * (
        (1 - emc) * stats.norm.ppf(1 - 1 / n_trials)
        + emc * stats.norm.ppf(1 - 1 / (n_trials * np.e))
    )
    denom = np.sqrt(1 - skew * sr_obs + (kurt - 1) / 4 * sr_obs**2)
    z = (sr_obs - sr0) * np.sqrt(n_obs - 1) / denom
    return float(stats.norm.cdf(z))


def parameter_stability(results: pd.DataFrame, param: str, metric: str) -> pd.Series:
    """參數高原檢查：好的因子在鄰近參數上表現應該相近，而不是單一尖峰"""
    return results.groupby(param)[metric].mean()
