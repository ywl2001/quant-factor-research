"""
完整研究流程 End-to-end research pipeline
========================================
python run_research.py                       # 模擬市場（驗證流程）
python run_research.py --source yfinance     # 台灣50 真實資料（需網路）

輸出：output/<資料集>/ 底下的圖表、CSV 與 REPORT.md（可用 --out 指定）
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from qfr import backtest as bt
from qfr import data, factors, ideas, preprocess, report, risk
from qfr import evaluation as ev
from qfr import portfolio as pf
from qfr import validation as val

HORIZON = 5  # 預測期（交易日）= 每週換倉
COST_BPS = 20  # 單邊交易成本（bps）


def default_out(args) -> str:
    """每種資料來源各有自己的輸出目錄，避免真實資料與模擬結果互相覆蓋。"""
    if args.source == "synthetic":
        return "output/synthetic"
    if args.tickers_file:
        return f"output/{os.path.splitext(os.path.basename(args.tickers_file))[0]}"
    return "output/tw50"


def main(args):
    t0 = time.time()
    out = args.out or default_out(args)
    os.makedirs(out, exist_ok=True)
    log = {}

    # ------------------------------------------------ 1. 資料
    if args.source == "yfinance":
        tickers = None
        if args.tickers_file:
            with open(args.tickers_file, encoding="utf-8") as fh:
                tickers = [t.strip() for t in fh if t.strip() and not t.strip().startswith("#")]
        p = data.load_yfinance(tickers=tickers, start=args.start)
    else:
        p = data.make_synthetic(n_stocks=args.n_synth, seed=args.seed)
    mask = data.universe_mask(p, min_history=252, top_n=args.top_n)
    log["data"] = {
        "source": p.source,
        "n_stocks": p.close.shape[1],
        "start": str(p.close.index[0].date()),
        "end": str(p.close.index[-1].date()),
        "n_days": len(p.close),
        "avg_universe": float(mask.sum(axis=1).iloc[260:].mean()),
    }
    if args.source == "yfinance" and args.tickers_file:
        log["data"]["tickers_file"] = os.path.basename(args.tickers_file)
        log["data"]["tickers_count"] = len(tickers)
    print("[1] data", log["data"])

    is_idx, oos_idx, cut = val.split_is_oos(p.close.index, oos_frac=0.3)
    log["split"] = {"is_end": str(is_idx[-1].date()), "oos_start": str(cut.date())}

    # ------------------------------------------------ 2. 構想網格（100+ ideas）
    rows = []
    for iid, fam, prm, f in ideas.generate_ideas(p):
        f = preprocess.rank_normalize(f.where(mask))
        ic = ev.daily_ic(f, ev.forward_returns(p.close, HORIZON))
        ic_is, ic_oos = ic[ic.index < cut], ic[ic.index >= cut]
        s = ev.ic_summary(ic_is, HORIZON)
        rows.append(
            {
                "idea": iid,
                "family": fam,
                **{f"param_{k}": v for k, v in prm.items()},
                "IC_IS": s["IC_mean"],
                "ICIR_IS": s["ICIR_annual"],
                "t_NW_IS": s["t_NW"],
                "IC_OOS": ic_oos.mean(),
                "ICIR_OOS": ic_oos.mean() / ic_oos.std() * np.sqrt(252 / HORIZON),
                "t_NW_OOS": ev.newey_west_t(ic_oos, HORIZON),
            }
        )
    grid = pd.DataFrame(rows).set_index("idea")
    from scipy import stats

    grid["p_IS"] = 2 * (1 - stats.norm.cdf(grid["t_NW_IS"].abs()))
    mt = val.multiple_testing(grid["p_IS"])
    grid = grid.join(mt.drop(columns="p_raw"))
    grid["pass_t3"] = grid["t_NW_IS"].abs() > 3
    grid.to_csv(f"{out}/idea_grid.csv", encoding="utf-8-sig")
    log["grid"] = {
        "n_ideas": len(grid),
        "sig_raw_5pct": int(grid["sig_raw"].sum()),
        "sig_holm": int(grid["sig_holm"].sum()),
        "sig_BH": int(grid["sig_BH_fdr"].sum()),
        "pass_t3": int(grid["pass_t3"].sum()),
        "sign_consistency_IS_OOS": float(
            (np.sign(grid["IC_IS"]) == np.sign(grid["IC_OOS"])).mean()
        ),
        "corr_IC_IS_OOS": float(grid["IC_IS"].corr(grid["IC_OOS"])),
    }
    print("[2] grid", log["grid"])

    # ------------------------------------------------ 3. 核心因子：前處理 + 評估
    raw = factors.compute_all(p)
    proc = {k: preprocess.standard_pipeline(v, mask, sector=p.sector) for k, v in raw.items()}
    ev_is = pd.DataFrame(
        [ev.evaluate_factor(k, f.loc[:cut], p.close.loc[:cut], HORIZON) for k, f in proc.items()]
    ).set_index("factor")
    ev_oos = pd.DataFrame(
        [ev.evaluate_factor(k, f.loc[cut:], p.close.loc[cut:], HORIZON) for k, f in proc.items()]
    ).set_index("factor")
    ev_is.to_csv(f"{out}/factor_eval_IS.csv", encoding="utf-8-sig")
    ev_oos.to_csv(f"{out}/factor_eval_OOS.csv", encoding="utf-8-sig")
    decay = pd.DataFrame({k: ev.ic_decay(f.loc[:cut], p.close.loc[:cut]) for k, f in proc.items()})
    decay.to_csv(f"{out}/ic_decay.csv", encoding="utf-8-sig")
    corr = risk.factor_correlation({k: f.loc[:cut] for k, f in proc.items()})
    corr.to_csv(f"{out}/factor_corr.csv", encoding="utf-8-sig")
    print("[3] factor eval done")

    # ------------------------------------------------ 4. 因子篩選（只看樣本內！）
    # 方向依樣本內 IC 決定；若沒有因子通過嚴格規則，改用探索模式。
    sign = np.sign(ev_is["IC_mean"]).replace(0, 1)
    adj_mono = ev_is["monotonicity"] * sign
    ranked = ev_is.assign(abs_icir=ev_is["ICIR"].abs()).sort_values("abs_icir", ascending=False)

    def dedupe(names, k_max=None):
        out_ = []
        for k in names:
            if all(abs(corr.loc[k, s]) < 0.7 for s in out_):
                out_.append(k)
            if k_max and len(out_) >= k_max:
                break
        return out_

    mono_ok = ev.meets_threshold_with_float_tolerance(adj_mono.reindex(ranked.index), 0.8)
    strict = ranked[(ranked["t_NW"].abs() > 2) & mono_ok].index
    selected = dedupe(strict)
    log["selection_mode"] = "strict"
    if not selected:
        selected = dedupe(ranked.index, k_max=3)
        log["selection_mode"] = "exploratory"
    flipped = [k for k in selected if sign[k] < 0]
    for k in flipped:
        proc[k] = -proc[k]
    log["selected"] = selected
    log["flipped"] = flipped
    print("[4] selected", selected, "mode:", log["selection_mode"], "flipped:", flipped)

    # ------------------------------------------------ 5. 合成 + 回測
    sel = {k: proc[k] for k in selected}
    if sel:
        combo_eq = preprocess.zscore(pf.combine_equal(sel))
    else:
        combo_eq = pd.DataFrame(0.0, index=p.close.index, columns=p.close.columns)
    combo_ic, ic_w = pf.combine_ic_weighted(sel, p.close, HORIZON, window=252)
    combo_ic = preprocess.zscore(combo_ic)
    ic_w.to_csv(f"{out}/combo_weights.csv", encoding="utf-8-sig")

    mkt = p.returns.where(mask).mean(axis=1).fillna(0)
    strategies = {}
    for k in selected:
        strategies[k] = bt.run_backtest(proc[k], p.close, HORIZON, "long_short", COST_BPS)
    strategies["combo_equal"] = bt.run_backtest(combo_eq, p.close, HORIZON, "long_short", COST_BPS)
    strategies["combo_ICIR"] = bt.run_backtest(combo_ic, p.close, HORIZON, "long_short", COST_BPS)
    strategies["combo_ICIR_longonly"] = bt.run_backtest(
        combo_ic, p.close, HORIZON, "long_only", COST_BPS
    )

    start = p.close.index[300]  # 留出暖機期（因子需要 252 天歷史 + IC 權重 252 天）
    perf = {}
    for k, r in strategies.items():
        rr = r.returns.loc[start:]
        perf[(k, "IS")] = risk.perf_stats(rr.loc[:cut], mkt.loc[:cut])
        perf[(k, "OOS")] = risk.perf_stats(rr.loc[cut:], mkt.loc[cut:])
        perf[(k, "IS")]["avg_turnover"] = r.turnover[r.turnover > 0].mean()
        perf[(k, "OOS")]["avg_turnover"] = r.turnover[r.turnover > 0].mean()
    perf_df = pd.DataFrame(perf).T
    perf_df.index.names = ["strategy", "sample"]
    perf_df.to_csv(f"{out}/strategy_perf.csv", encoding="utf-8-sig")
    perf_mkt = {"IS": risk.perf_stats(mkt.loc[start:cut]), "OOS": risk.perf_stats(mkt.loc[cut:])}
    pd.DataFrame(perf_mkt).T.to_csv(f"{out}/benchmark_perf.csv", encoding="utf-8-sig")

    main_k = "combo_ICIR"
    main = strategies[main_k]
    cs = bt.cost_sensitivity(
        combo_ic.loc[cut:], p.close.loc[cut:], rebalance=HORIZON, mode="long_short"
    )
    cs.to_csv(f"{out}/cost_sensitivity.csv", encoding="utf-8-sig")
    rb = pd.DataFrame(
        {
            f"rebal_{h}d": risk.perf_stats(
                bt.run_backtest(combo_ic, p.close, h, "long_short", COST_BPS).returns.loc[cut:]
            )
            for h in [1, 5, 10, 21]
        }
    ).T
    rb.to_csv(f"{out}/rebalance_sensitivity.csv", encoding="utf-8-sig")
    print("[5] backtests done")

    # ------------------------------------------------ 6. 風險
    beta_exp = {}
    r_ = p.returns
    m_ = r_.mean(axis=1)
    beta_exp["beta_60d"] = (
        r_.rolling(60, min_periods=40).cov(m_).div(m_.rolling(60, min_periods=40).var(), axis=0)
    )
    beta_exp["size_log_dv"] = np.log(p.dollar_volume.rolling(60, min_periods=30).mean())
    beta_exp["vol_60d"] = r_.rolling(60, min_periods=40).std()
    expo = risk.exposure_report(main.weights.loc[start:], beta_exp)
    expo.to_csv(f"{out}/exposures.csv", encoding="utf-8-sig")
    yearly = pd.DataFrame(
        {
            k: risk.yearly_returns(strategies[k].returns.loc[start:])
            for k in [main_k, "combo_equal", "combo_ICIR_longonly"]
        }
    )
    yearly["market_EW"] = risk.yearly_returns(mkt.loc[start:])
    yearly.to_csv(f"{out}/yearly_returns.csv", encoding="utf-8-sig")
    strat_corr = risk.return_correlation({k: strategies[k].returns.loc[start:] for k in selected})
    strat_corr.to_csv(f"{out}/strategy_corr.csv", encoding="utf-8-sig")

    # Deflated Sharpe：考慮網格中所有構想
    rr = main.returns.loc[cut:]
    sr_trials = grid["ICIR_IS"].abs() / np.sqrt(
        252
    )  # 近似：以各構想年化 ICIR 換算日 SR，代表試驗間的 SR 分散度
    dsr = val.deflated_sharpe(
        rr.mean() / rr.std(),
        n_trials=len(grid),
        n_obs=len(rr),
        sr_trials_std=float(sr_trials.std()),
        skew=float(rr.skew()),
        kurt=float(rr.kurt() + 3),
    )
    log["deflated_sharpe_prob"] = dsr

    # ------------------------------------------------ 7. 配置層：多策略組合
    sr = pd.DataFrame({k: strategies[k].returns for k in selected}).loc[start:]
    alloc = {}
    if not sr.empty:
        for m in ["equal", "inv_vol", "min_var"]:
            port, w = pf.allocate(sr, m)
            alloc[m] = port
            w.to_csv(f"{out}/alloc_weights_{m}.csv", encoding="utf-8-sig")
    alloc_perf = pd.DataFrame({m: risk.perf_stats(r.loc[cut:]) for m, r in alloc.items()}).T
    alloc_perf.to_csv(f"{out}/allocation_perf_OOS.csv", encoding="utf-8-sig")
    print("[7] allocation done")

    # ------------------------------------------------ 8. 圖表 + 報告
    q_oos = ev.quantile_returns(combo_ic.loc[cut:], p.close.loc[cut:], horizon=HORIZON)
    figs = report.make_figures(
        out,
        grid=grid,
        ev_is=ev_is,
        ev_oos=ev_oos,
        decay=decay,
        corr=corr,
        strategies={
            k: strategies[k].returns.loc[start:]
            for k in [main_k, "combo_equal", "combo_ICIR_longonly"]
        },
        mkt=mkt.loc[start:],
        cut=cut,
        q_oos=q_oos,
        cost=cs,
        ic_series=ev.daily_ic(combo_ic, ev.forward_returns(p.close, HORIZON)).loc[start:],
        alloc=alloc,
    )
    log["runtime_sec"] = round(time.time() - t0, 1)
    with open(f"{out}/summary.json", "w", encoding="utf-8") as fh:
        json.dump(log, fh, ensure_ascii=False, indent=2, default=str)
    report.write_markdown(
        out,
        log,
        grid,
        ev_is,
        ev_oos,
        perf_df,
        perf_mkt,
        cs,
        rb,
        expo,
        yearly,
        alloc_perf,
        factors.catalog(),
        figs,
    )
    print(f"done in {log['runtime_sec']}s → {out}/REPORT.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="synthetic", choices=["synthetic", "yfinance"])
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--tickers-file", default=None, help="自訂股票清單（每行一個代碼，如 2330.TW 或 AAPL）"
    )
    ap.add_argument("--top-n", type=int, default=None, help="只取成交金額前 N 名的股票")
    ap.add_argument("--n-synth", type=int, default=150, help="模擬市場的股票數")
    ap.add_argument(
        "--out",
        default=None,
        help="輸出目錄（預設依資料來源：output/synthetic、output/tw50 或 output/<清單檔名>）",
    )
    main(ap.parse_args())
