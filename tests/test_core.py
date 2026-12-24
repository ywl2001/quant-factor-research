"""
單元測試：確保研究流程「誠實」
python -m pytest -q
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qfr import backtest as bt
from qfr import data, factors, preprocess
from qfr import evaluation as ev
from qfr import validation as val


def small_panel():
    return data.make_synthetic(n_stocks=60, n_days=600, seed=1)


def test_no_lookahead_in_factors():
    """把 t 日之後的價格改掉，t 日（含）以前的因子值不應改變"""
    p = small_panel()
    t = 400
    base = factors.compute_all(p)
    p2 = data.Panel(p.close.copy(), p.volume.copy(), p.high, p.low, p.sector)
    p2.close.iloc[t + 1 :] *= 1.5
    p2.volume.iloc[t + 1 :] *= 3
    after = factors.compute_all(p2)
    for k in base:
        a, b = base[k].iloc[: t + 1], after[k].iloc[: t + 1]
        assert np.allclose(a.fillna(0).values, b.fillna(0).values), k


def test_random_signal_has_no_edge():
    """隨機訊號的 IC 應接近 0、t 值不顯著 → 流程不會無中生有"""
    p = small_panel()
    rng = np.random.default_rng(0)
    noise = pd.DataFrame(rng.normal(size=p.close.shape), p.close.index, p.close.columns)
    ic = ev.daily_ic(noise, ev.forward_returns(p.close, 5))
    assert abs(ev.newey_west_t(ic, 5)) < 3


def test_perfect_foresight_is_caught_by_delay():
    """用『未來報酬』當訊號：延遲 0 天會暴利，延遲 1 天後（真實可交易）優勢大幅縮小"""
    p = small_panel()
    cheat = p.close.shift(-1) / p.close - 1  # t→t+1 報酬
    r0 = bt.run_backtest(cheat, p.close, rebalance=1, delay=0, cost_bps=0).returns
    r1 = bt.run_backtest(cheat, p.close, rebalance=1, delay=1, cost_bps=0).returns
    assert r0.mean() > 10 * abs(r1.mean())


def test_costs_reduce_returns():
    p = small_panel()
    s = factors.rev_5d(p)
    g = bt.run_backtest(s, p.close, cost_bps=0).returns.sum()
    n = bt.run_backtest(s, p.close, cost_bps=30).returns.sum()
    assert n < g


def test_long_short_is_dollar_neutral():
    p = small_panel()
    w = bt.weights_from_signal(factors.mom_6_1(p).iloc[300:], "long_short")
    assert np.allclose(w.sum(axis=1), 0, atol=1e-9)
    assert np.allclose(w.abs().sum(axis=1)[w.abs().sum(axis=1) > 0], 1.0)


def test_sector_neutral():
    p = small_panel()
    f = preprocess.neutralize(factors.mom_6_1(p), sector=p.sector)
    means = f.iloc[-1].groupby(p.sector).mean()
    assert np.allclose(means.dropna(), 0, atol=1e-10)


def test_multiple_testing_monotone():
    pv = pd.Series(np.random.default_rng(3).uniform(size=50))
    mt = val.multiple_testing(pv)
    assert (mt["p_holm"] >= mt["p_raw"] - 1e-12).all()
    assert (mt["p_bonferroni"] >= mt["p_holm"] - 1e-12).all()


def test_monotonicity_threshold_tolerates_only_float_roundoff():
    values = pd.Series([0.7999999999999999, 0.8 - 1e-8, 0.8, np.nan])

    assert ev.meets_threshold_with_float_tolerance(values, 0.8).tolist() == [
        True,
        False,
        True,
        False,
    ]
