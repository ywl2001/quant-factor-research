"""
回測引擎 Backtest engine
-----------------------
向量化日頻回測，重點在「誠實」：
- 訊號延遲 1 天才交易（t 日收盤算訊號 → t+1 日收盤成交 → t+2 日起賺報酬）
- 計入交易成本（台股：手續費 0.1425% × 折扣 + 賣出證交稅 0.3%，以單邊 bps 近似）
- 固定頻率再平衡，權重在持有期間隨價格漂移
- 股票池逐日變動（避免倖存者偏差）
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def weights_from_signal(
    signal: pd.DataFrame, mode: str = "long_short", top_q: float = 0.2
) -> pd.DataFrame:
    """
    把訊號轉成目標權重。
    long_short : 做多前 20%、做空後 20%，多空各 50% 曝險（金額中性）
    long_only  : 只做多前 20%，等權，總曝險 100%
    rank       : 依排名線性加權的多空組合（使用全部訊號資訊）
    """
    r = signal.rank(axis=1, pct=True)
    if mode == "long_short":
        long = (r >= 1 - top_q).astype(float)
        short = (r <= top_q).astype(float)
        w = long.div(long.sum(axis=1), axis=0) * 0.5 - short.div(short.sum(axis=1), axis=0) * 0.5
    elif mode == "long_only":
        long = (r >= 1 - top_q).astype(float)
        w = long.div(long.sum(axis=1), axis=0)
    elif mode == "rank":
        c = r.sub(r.mean(axis=1), axis=0)
        w = c.div(c.abs().sum(axis=1), axis=0)
    else:
        raise ValueError(mode)
    return w.fillna(0.0)


@dataclass
class BacktestResult:
    returns: pd.Series  # 扣成本後日報酬
    gross: pd.Series  # 扣成本前
    turnover: pd.Series  # 每日單邊換手
    weights: pd.DataFrame
    cost_bps: float
    meta: dict = field(default_factory=dict)

    @property
    def equity(self) -> pd.Series:
        return (1 + self.returns).cumprod()


def run_backtest(
    signal: pd.DataFrame,
    close: pd.DataFrame,
    rebalance: int = 5,
    mode: str = "long_short",
    cost_bps: float = 20.0,
    delay: int = 1,
    top_q: float = 0.2,
) -> BacktestResult:
    rets = close.pct_change(fill_method=None).fillna(0.0)
    target = weights_from_signal(signal, mode, top_q)

    # 時間慣例：t 日收盤算出訊號 → 於 t+delay 日收盤成交 → 從 t+delay+1 日起賺報酬。
    # delay=0：以算訊號的同一個收盤價成交（偏樂觀）；delay=1：隔日收盤成交（本專案預設，較保守）。
    # 與 evaluation.forward_returns(delay=1) 的定義一致。
    lag = delay + 1
    rb_days = target.index[::rebalance]
    target = target.loc[rb_days].reindex(target.index).ffill().shift(lag).fillna(0.0)

    w = np.zeros(close.shape[1])
    held, gross, tov = [], [], []
    tgt_vals, ret_vals = target.values, rets.values
    is_rb = np.zeros(len(target), dtype=bool)
    is_rb[lag::rebalance] = True  # 目標權重在這些日子開始生效
    for t in range(len(target)):
        if is_rb[t]:
            new_w = tgt_vals[t]
            tov.append(np.abs(new_w - w).sum() / 2)
            w = new_w
        else:
            tov.append(0.0)
        held.append(w.copy())
        pr = float(w @ ret_vals[t])
        gross.append(pr)
        # 權重隨價格漂移（以淨值為分母）
        w = w * (1 + ret_vals[t]) / (1 + pr)

    idx = target.index
    gross = pd.Series(gross, idx)
    tov = pd.Series(tov, idx)
    net = gross - tov * 2 * cost_bps / 1e4  # 單邊換手 × 2（買+賣）× 成本
    return BacktestResult(
        net,
        gross,
        tov,
        pd.DataFrame(held, idx, close.columns),
        cost_bps,
        {"rebalance": rebalance, "mode": mode, "delay": delay},
    )


def cost_sensitivity(signal, close, costs=(0, 10, 20, 30, 50), start=None, **kw) -> pd.DataFrame:
    """
    成本敏感度：策略在多高的成本下還能存活？
    以完整期間回測，再取 start 之後計算績效，換倉日與持倉才會和主策略一致。
    """
    from .risk import perf_stats

    rows = {
        c: perf_stats(run_backtest(signal, close, cost_bps=c, **kw).returns.loc[start:])
        for c in costs
    }
    return pd.DataFrame(rows).T.rename_axis("cost_bps")
