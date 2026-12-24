"""研究流程修正的回歸測試：成本、配置說明、因子篩選、樣本切分、Deflated Sharpe、規模曝險"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_research as rr  # noqa: E402

COST = 20


def run(out, mp, evaluate=None):
    """用小型模擬市場與少量構想跑完整流程"""
    ideas = rr.ideas.generate_ideas
    mp.setattr(rr.ideas, "generate_ideas", lambda p: itertools.islice(ideas(p), 8))
    if evaluate:
        mp.setattr(rr.ev, "evaluate_factor", evaluate)
    rr.main(
        argparse.Namespace(
            source="synthetic",
            start=None,
            seed=42,
            tickers_file=None,
            top_n=None,
            n_synth=60,
            out=out,
        )
    )
    summary = json.loads(Path(out, "summary.json").read_text(encoding="utf-8"))
    return summary, Path(out, "REPORT.md").read_text(encoding="utf-8")


def section7(report):
    return report.split("## 7.")[1].split("## 8.")[0]


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    """正常執行一次，並記錄每個統計函式收到的日期範圍"""
    out = str(tmp_path_factory.mktemp("run"))
    spans = []

    def spy(mp, module, name):
        original = getattr(module, name)

        def wrapper(*args, **kw):
            for a in [*args, *kw.values()]:
                for x in a.values() if isinstance(a, dict) else [a]:
                    if isinstance(x, (pd.DataFrame, pd.Series)):
                        spans.append((name, x.index[0], x.index[-1]))
            return original(*args, **kw)

        mp.setattr(module, name, wrapper)

    with pytest.MonkeyPatch.context() as mp:
        for module, name in [
            (rr.ev, "evaluate_factor"),
            (rr.ev, "ic_decay"),
            (rr.risk, "factor_correlation"),
            (rr.risk, "perf_stats"),
        ]:
            spy(mp, module, name)
        summary, report = run(out, mp)
    return out, summary, report, spans


def read(out, name, **kw):
    return pd.read_csv(Path(out, "tables", name), encoding="utf-8-sig", **kw)


def test_cost_sensitivity_matches_main_strategy(pipeline):
    """修正 1：20 bps 那列要等於主策略的樣本外績效"""
    out = pipeline[0]
    cost = read(out, "cost_sensitivity.csv", index_col=0).loc[COST]
    main = read(out, "strategy_perf.csv", index_col=[0, 1]).loc[("combo_ICIR", "OOS")]
    for k in ["ann_return", "ann_vol", "sharpe", "max_drawdown"]:
        assert cost[k] == pytest.approx(main[k], rel=1e-12), k


def test_single_factor_report_explains_missing_allocation(tmp_path, monkeypatch):
    """修正 2：只有 1 個因子時，第 7 節是說明文字，也不留下舊的配置圖"""
    (tmp_path / "figures").mkdir()
    (tmp_path / "figures/fig_alloc.png").write_bytes(b"old")
    monkeypatch.setattr(rr.ev, "select_factors", lambda *a: (["mom_12_1"], [], "strict"))
    _, report = run(str(tmp_path), monkeypatch)
    text = section7(report)
    assert "只選出 1 個因子" in text and "`mom_12_1`" in text
    assert "|" not in text and "![" not in text
    assert not (tmp_path / "figures/fig_alloc.png").exists()


def ev_table(**rows):
    cols = ["IC_mean", "ICIR", "t_NW", "monotonicity", "LS_ann_ret"]
    return pd.DataFrame.from_dict(rows, orient="index", columns=cols)


def test_selection_requires_ic_and_long_short_to_agree():
    """修正 3：strict 與 exploratory 都要求方向一致，反向因子兩者同為負也算一致"""
    corr = pd.DataFrame(np.eye(3), list("abc"), list("abc"))
    strict = ev_table(
        a=(0.05, 0.9, 5, 1.0, -0.02), b=(0.03, 0.5, 3, 0.9, 0.04), c=(-0.03, -0.4, -3, -0.9, -0.03)
    )
    assert rr.ev.select_factors(strict, corr) == (["b", "c"], ["c"], "strict")
    weak = strict.assign(t_NW=1.0)
    assert rr.ev.select_factors(weak, corr) == (["b", "c"], ["c"], "exploratory")
    opposed = strict.assign(LS_ann_ret=-strict["IC_mean"])
    assert rr.ev.select_factors(opposed, corr) == ([], [], "none")


def test_report_is_generated_when_no_factor_agrees(tmp_path, monkeypatch):
    """修正 3：沒有因子方向一致時，仍要產生報告與合法的 JSON"""
    original = rr.ev.evaluate_factor

    def opposed(*args):
        res = original(*args)
        return res | {"LS_ann_ret": -np.sign(res["IC_mean"]) * 0.01}

    summary, report = run(str(tmp_path), monkeypatch, opposed)
    assert summary["selected"] == [] and summary["selection_mode"] == "none"
    assert summary["deflated_sharpe_prob"] is None
    assert "沒有任何核心因子入選" in report and "沒有因子入選" in section7(report)


def test_in_sample_ends_the_day_before_the_split(pipeline):
    """修正 4：任何統計都不可同時包含切分日前後，樣本內最後一天是切分日前一個交易日"""
    _, summary, _, spans = pipeline
    is_end = pd.Timestamp(summary["split"]["is_end"])
    cut = pd.Timestamp(summary["split"]["oos_start"])
    assert is_end < cut
    in_sample = [s for s in spans if s[1] < cut]
    assert {s[0] for s in in_sample} == {
        "evaluate_factor",
        "ic_decay",
        "factor_correlation",
        "perf_stats",
    }
    assert all(last == is_end for _, _, last in in_sample)


def test_trial_dispersion_keeps_sign():
    """修正 5：正負對稱的構想，分散程度不可被絕對值壓成 0"""
    icir = pd.Series([-1.0, 1.0, -1.0, 1.0])
    assert rr.val.trial_sharpe_std(icir) == pytest.approx(icir.std() / np.sqrt(252))
    assert rr.val.trial_sharpe_std(icir) > 0


def test_zero_dollar_volume_is_missing_in_size_exposure():
    """修正 6：成交金額為 0 視為缺值，不產生 -inf，也不影響其他股票當天的曝險"""
    dv = pd.DataFrame(1e6, index=pd.bdate_range("2024-01-01", periods=80), columns=list("abc"))
    dv["b"] = 2e6
    dv["c"] = 0.0
    dv.iloc[::2, 0] = 0.0  # 零星無成交日不拉低平均
    size = rr.risk.size_exposure(dv)
    assert not np.isinf(size.values).any()
    assert size["c"].isna().all()
    assert size["a"].iloc[-1] == pytest.approx(np.log(1e6))
    weights = pd.DataFrame({"a": -0.5, "b": 0.5, "c": 0.0}, index=dv.index)
    assert rr.risk.exposure_report(weights, {"size": size}).loc["size", "max"] > 0
