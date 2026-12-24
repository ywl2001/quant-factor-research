"""
測試單一自訂因子：前視檢查 → 樣本內評估 → 樣本外驗證 → 與核心因子重複性 → 回測成本敏感度

python test_factor.py my_factor.py                      # 模擬市場
python test_factor.py my_factor.py --source yfinance    # 台灣50 真實資料
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SKILL_DIR = Path(__file__).resolve().parents[1]
# 打包版的框架在 skill 內的 framework/；在專案內則往上找 src/qfr
ROOT = next(
    (d for d in (SKILL_DIR / "framework", *SKILL_DIR.parents) if (d / "src/qfr").is_dir()), None
)
if ROOT is None:
    sys.exit("找不到 qfr 框架（src/qfr）。")
sys.path.insert(0, str(ROOT / "src"))

from qfr import backtest as bt  # noqa: E402
from qfr import data, factors, preprocess, risk  # noqa: E402
from qfr import evaluation as ev  # noqa: E402
from qfr import validation as val  # noqa: E402

HORIZON = 5
COST_BPS = 20
WARMUP = 300
MIN_STOCKS = 25  # 五分位各至少 5 檔


def load_factor(path: str):
    spec = importlib.util.spec_from_file_location("user_factor", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "factor", None)):
        sys.exit(f"{path} 必須定義 factor(p)，並回傳 日期 × 股票 的 DataFrame。")
    return module.factor


def compute(fn, p: data.Panel) -> pd.DataFrame:
    f = fn(p)
    if not isinstance(f, pd.DataFrame) or f.shape != p.close.shape:
        sys.exit("factor(p) 必須回傳與 p.close 相同形狀的 DataFrame。")
    return f.astype(float).replace([np.inf, -np.inf], np.nan)


def lookahead_dates(fn, p: data.Panel, base: pd.DataFrame, seed: int = 0) -> list[str]:
    """隨機改掉 t 日之後的資料；若 t 日（含）以前的因子值改變，就是偷看了未來。"""
    rng = np.random.default_rng(seed)
    leaks = []
    for frac in (0.4, 0.6, 0.8):
        t = int(len(p.close) * frac)
        noise = np.ones(p.close.shape)
        noise[t + 1 :] = rng.uniform(0.5, 1.5, noise[t + 1 :].shape)
        changed = data.Panel(
            p.close * noise,
            p.volume * noise[:, ::-1],
            None if p.high is None else p.high * noise,
            None if p.low is None else p.low * noise,
            p.sector,
            p.source,
        )
        a, b = base.iloc[: t + 1], compute(fn, changed).iloc[: t + 1]
        if not np.allclose(a, b, rtol=1e-6, atol=1e-9, equal_nan=True):
            leaks.append(str(p.close.index[t].date()))
    return leaks


def evaluate(fn, p: data.Panel, trials: int = 1, top_n: int | None = None) -> dict:
    result = {
        "data": {
            "source": p.source,
            "n_stocks": p.close.shape[1],
            "start": str(p.close.index[0].date()),
            "end": str(p.close.index[-1].date()),
        }
    }
    raw = compute(fn, p)
    leaks = lookahead_dates(fn, p, raw)
    result["lookahead_leaks"] = leaks
    if leaks:
        return result | {"verdict": "invalid_lookahead"}

    mask = data.universe_mask(p, top_n=top_n)
    f = preprocess.standard_pipeline(raw, mask, sector=p.sector)
    _, _, cut = val.split_is_oos(p.close.index)
    before, after = p.close.index < cut, p.close.index >= cut
    if f[before].count(axis=1).max() < MIN_STOCKS:
        sys.exit(f"有效股票不足 {MIN_STOCKS} 檔，無法做橫斷面分組檢定。")

    # 方向只由樣本內決定，樣本外沿用
    sign = -1.0 if ev.daily_ic(f[before], ev.forward_returns(p.close[before])).mean() < 0 else 1.0
    f = f * sign
    s_is = ev.evaluate_factor("factor", f[before], p.close[before], HORIZON)
    s_oos = ev.evaluate_factor("factor", f[after], p.close[after], HORIZON)
    p_adj = min(1.0, 2 * stats.norm.sf(abs(s_is["t_NW"])) * trials)

    corr = {}
    for name, g in factors.compute_all(p).items():
        g = preprocess.standard_pipeline(g, mask, sector=p.sector)
        corr[name] = ev.daily_ic(f[before], g[before]).mean()
    corr = pd.Series(corr).dropna().sort_values(key=abs, ascending=False)

    keys = [
        "IC_mean",
        "ICIR_annual",
        "t_NW",
        "monotonicity",
        "LS_ann_ret",
        "LS_sharpe",
        "top_turnover",
    ]
    result |= {
        "split_date": str(cut.date()),
        "flipped": sign < 0,
        "trials": trials,
        "p_IS_bonferroni": p_adj,
        "in_sample": {k: float(s_is[k]) for k in keys},
        "out_of_sample": {k: float(s_oos[k]) for k in keys},
        "ic_decay_IS": {
            str(h): float(v) for h, v in ev.ic_decay(f[before], p.close[before]).items()
        },
        "closest_core_factors": {k: float(v) for k, v in corr.head(3).items()},
    }

    start = p.close.index[WARMUP]
    oos_by_cost = {}
    for cost in (0, COST_BPS, 50):
        r = bt.run_backtest(f, p.close, HORIZON, cost_bps=cost).returns.loc[start:]
        oos_by_cost[str(cost)] = risk.perf_stats(r[r.index >= cut])["sharpe"]
        if cost == COST_BPS:
            bench = p.returns.where(mask).mean(axis=1).fillna(0)
            cols = ["ann_return", "sharpe", "max_drawdown", "beta_to_mkt"]
            result["backtest_20bps"] = {
                label: {k: float(risk.perf_stats(part, bench)[k]) for k in cols}
                for label, part in (("IS", r[r.index < cut]), ("OOS", r[r.index >= cut]))
            }
    result["oos_sharpe_by_cost_bps"] = {k: float(v) for k, v in oos_by_cost.items()}

    # 篩選規則與 run_research.py 一致，另加試驗次數修正、樣本外方向與扣成本結果
    mono = pd.Series([s_is["monotonicity"]])
    checks = {
        "IS_t_above_2": bool(s_is["t_NW"] > 2),
        "IS_significant_after_trials": bool(p_adj < 0.05),
        "IS_monotonicity_0.8": bool(ev.meets_threshold_with_float_tolerance(mono, 0.8).iloc[0]),
        "IS_long_short_same_direction": bool(s_is["LS_ann_ret"] > 0),
        "not_redundant_corr_below_0.7": bool(corr.abs().max() < 0.7),
        "OOS_same_direction": bool(s_oos["IC_mean"] > 0),
        "OOS_positive_after_cost": bool(oos_by_cost[str(COST_BPS)] > 0),
    }
    result["checks"] = checks
    result["verdict"] = "passes_screen" if all(checks.values()) else "fails_screen"
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("factor_file", help="定義 factor(p) 的 .py 檔")
    ap.add_argument("--source", default="synthetic", choices=["synthetic", "yfinance"])
    ap.add_argument("--tickers-file", help="自訂股票清單，每行一個 yfinance 代碼")
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--top-n", type=int, help="只取成交金額前 N 名")
    ap.add_argument("--trials", type=int, default=1, help="同一構想至今試過幾個版本（含這次）")
    ap.add_argument("--out", help="結果 JSON 路徑，預設 output/factor_tests/<檔名>_<來源>.json")
    args = ap.parse_args()
    if args.trials < 1:
        ap.error("--trials 至少為 1")

    fn = load_factor(args.factor_file)
    if args.source == "yfinance":
        tickers = data.read_tickers(args.tickers_file) if args.tickers_file else None
        p = data.load_yfinance(tickers=tickers, start=args.start)
    else:
        p = data.make_synthetic()
    result = evaluate(fn, p, args.trials, args.top_n)

    stem = Path(args.factor_file).stem
    out = Path(args.out or f"output/factor_tests/{stem}_{args.source}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    out.write_text(text + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)
    print(f"→ {out}")
    return 2 if result["verdict"] == "invalid_lookahead" else 0


if __name__ == "__main__":
    raise SystemExit(main())
