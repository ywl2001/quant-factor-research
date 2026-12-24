"""factor-research skill 與資料快取的測試"""

import importlib.util
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.path.join(ROOT, "src"))
from qfr import data  # noqa: E402

SCRIPT = ROOT / ".claude/skills/factor-research/scripts/test_factor.py"
if not SCRIPT.exists():  # 打包版：framework/ 位於 skill 目錄內
    SCRIPT = ROOT.parent / "scripts/test_factor.py"
spec = importlib.util.spec_from_file_location("skill_test_factor", SCRIPT)
tf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tf)


@pytest.fixture(scope="module")
def panel():
    return data.make_synthetic(n_stocks=60, n_days=900, seed=1)


@pytest.mark.parametrize(
    "leaky",
    [
        lambda p: p.close.shift(-1) / p.close - 1,
        lambda p: p.volume.shift(-1),
        lambda p: p.close - p.close.mean(),
        lambda p: p.returns.rolling(5, center=True).mean(),
    ],
    ids=["future_return", "future_volume", "full_sample_mean", "centered_window"],
)
def test_lookahead_is_rejected(panel, leaky):
    assert tf.evaluate(leaky, panel)["verdict"] == "invalid_lookahead"


def test_valid_factor_is_evaluated_and_direction_follows_in_sample(panel):
    up = tf.evaluate(lambda p: p.close.pct_change(10), panel)
    down = tf.evaluate(lambda p: -p.close.pct_change(10), panel)
    assert up["lookahead_leaks"] == []
    assert up["flipped"] != down["flipped"]
    assert up["in_sample"]["IC_mean"] == pytest.approx(down["in_sample"]["IC_mean"])
    assert up["in_sample"]["IC_mean"] > 0


def test_more_trials_raise_adjusted_p_value(panel):
    one = tf.evaluate(lambda p: -p.close.pct_change(5), panel, trials=1)
    ten = tf.evaluate(lambda p: -p.close.pct_change(5), panel, trials=10)
    assert ten["p_IS_bonferroni"] == pytest.approx(min(1, one["p_IS_bonferroni"] * 10))


def test_cache_is_not_shared_between_lists_of_equal_length(tmp_path):
    raw = pd.DataFrame([[1.0, 2.0]], columns=pd.MultiIndex.from_product([["Close"], ["A", "B"]]))
    raw.to_pickle(tmp_path / "yf_2_2015-01-01_None.pkl")
    assert data._read_cache(["B", "A"], "2015-01-01", None, tmp_path) is not None
    assert data._read_cache(["A", "C"], "2015-01-01", None, tmp_path) is None
