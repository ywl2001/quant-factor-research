"""
報告產生 Report generation：圖表（PNG）+ Markdown 研究報告
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 經過色盲檢驗的類別色（固定順序）
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRAY, INK, INK2 = "#9c9c9c", "#191919", "#666666"
BLUES = ["#c9def7", "#94bdee", "#5e9ce6", "#257de0", "#1a5aa3"]

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 130,
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#cccccc",
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.grid": True,
        "grid.color": "#eeeeee",
        "grid.linewidth": 0.8,
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "axes.titlecolor": INK,
        "legend.frameon": False,
        "lines.linewidth": 1.8,
        "axes.axisbelow": True,
    }
)


def _save(fig, out, name):
    fig.tight_layout()
    path = f"figures/fig_{name}.png"
    fig.savefig(f"{out}/{path}", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def make_figures(
    out, grid, ev_is, ev_oos, decay, corr, strategies, mkt, cut, q_oos, cost, ic_series, alloc
):
    figs = {}

    # 1. 淨值曲線（含樣本外分界）
    fig, ax = plt.subplots(figsize=(9, 4.2))
    labels = {
        "combo_ICIR": "Long-short, ICIR-weighted combo",
        "combo_equal": "Long-short, equal-weight combo",
        "combo_ICIR_longonly": "Long-only top quintile",
    }
    for i, (k, r) in enumerate(strategies.items()):
        ax.plot((1 + r).cumprod(), color=C[i], label=labels.get(k, k))
    ax.plot((1 + mkt).cumprod(), color=GRAY, lw=1.4, ls="--", label="Market (equal-weight)")
    ax.axvline(cut, color=INK2, lw=1, ls=":")
    ax.text(cut, ax.get_ylim()[1], "  out-of-sample →", va="top", color=INK2, fontsize=8.5)
    ax.set_title("Cumulative return, net of 20 bps one-way cost")
    ax.set_ylabel("Growth of 1")
    ax.legend(loc="upper left", fontsize=8.5)
    figs["equity"] = _save(fig, out, "equity")

    # 2. 回撤
    fig, ax = plt.subplots(figsize=(9, 2.6))
    r = strategies["combo_ICIR"]
    dd = (1 + r).cumprod() / (1 + r).cumprod().cummax() - 1
    ax.fill_between(dd.index, dd.values, 0, color=C[7], alpha=0.35, lw=0)
    ax.plot(dd, color=C[7], lw=1.2)
    ax.set_title("Drawdown — ICIR-weighted long-short combo")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    figs["drawdown"] = _save(fig, out, "drawdown")

    # 3. 樣本外分位數報酬
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    qm = q_oos.drop(columns="LS").mean() * (252 / 5)
    ax.bar(qm.index, qm.values, color=BLUES, width=0.6)
    for x, v in zip(qm.index, qm.values):
        ax.text(
            x, v, f"{v:.1%}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5, color=INK
        )
    ax.axhline(0, color="#cccccc", lw=1)
    ax.set_title("Out-of-sample annualized return by quintile")
    ax.set_xlabel("Q1 = lowest combo score … Q5 = highest")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    figs["quantiles"] = _save(fig, out, "quantiles")

    # 4. 構想網格：樣本內 vs 樣本外 IC
    fig, ax = plt.subplots(figsize=(5.8, 4.6))
    sig = grid["sig_holm"]
    ax.scatter(
        grid.loc[~sig, "IC_IS"],
        grid.loc[~sig, "IC_OOS"],
        s=26,
        color=GRAY,
        alpha=0.7,
        label=f"Not significant after Holm ({(~sig).sum()})",
        edgecolor="white",
        lw=0.6,
    )
    ax.scatter(
        grid.loc[sig, "IC_IS"],
        grid.loc[sig, "IC_OOS"],
        s=34,
        color=C[0],
        label=f"Significant after Holm ({sig.sum()})",
        edgecolor="white",
        lw=0.6,
    )
    lim = np.nanmax(np.abs(grid[["IC_IS", "IC_OOS"]].values)) * 1.1
    ax.plot([-lim, lim], [-lim, lim], color="#cccccc", lw=1)
    ax.axhline(0, color="#dddddd", lw=0.8)
    ax.axvline(0, color="#dddddd", lw=0.8)
    ax.set_xlabel("In-sample mean Rank IC")
    ax.set_ylabel("Out-of-sample mean Rank IC")
    ax.set_title(f"{len(grid)} research ideas: does in-sample predict out-of-sample?")
    ax.legend(loc="upper left", fontsize=8)
    figs["grid"] = _save(fig, out, "grid")

    # 5. 構想網格 t 值分布 vs 門檻
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    t = grid["t_NW_IS"].clip(-12, 12)
    ax.hist(t, bins=30, color=C[0], alpha=0.85, edgecolor="white")
    top_y = ax.get_ylim()[1]
    for x, lab, yy in [(1.96, "t=1.96", 0.95), (3, "t=3 (HLZ 2016)", 0.82)]:
        ax.axvline(x, color=INK2, ls="--", lw=1)
        ax.axvline(-x, color=INK2, ls="--", lw=1)
        ax.text(
            x,
            top_y * yy,
            " " + lab,
            fontsize=8,
            color=INK2,
            bbox=dict(facecolor="white", edgecolor="none", pad=1),
        )
    ax.set_title("Newey-West t-statistics across all ideas (in-sample)")
    ax.set_xlabel("t-statistic (clipped at ±12)")
    ax.set_ylabel("Number of ideas")
    figs["tstat"] = _save(fig, out, "tstat")

    # 6. IC 衰減
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    top = ev_is["ICIR"].abs().sort_values(ascending=False).index[:5]
    for i, k in enumerate(top):
        ax.plot(decay.index, decay[k], marker="o", ms=4, color=C[i], label=k)
    ax.axhline(0, color="#cccccc", lw=1)
    ax.set_xscale("log")
    ax.set_xticks(decay.index)
    ax.set_xticklabels(decay.index)
    ax.set_xlabel("Holding horizon (trading days)")
    ax.set_ylabel("Mean Rank IC")
    ax.set_title("IC decay — how long does the signal last?")
    ax.legend(fontsize=8, ncol=2)
    figs["decay"] = _save(fig, out, "decay")

    # 7. 因子相關性熱圖（發散色：藍-灰-紅）
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("div", ["#1a5aa3", "#f0f0f0", "#c43a3b"])
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(corr)))
    ax.set_yticklabels(corr.index, fontsize=8)
    ax.grid(False)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.values[i, j]
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if abs(v) > 0.6 else INK,
            )
    fig.colorbar(im, ax=ax, shrink=0.75)
    ax.set_title("Cross-sectional rank correlation between factors")
    figs["corr"] = _save(fig, out, "corr")

    # 8. IS vs OOS ICIR（單一因子）
    fig, ax = plt.subplots(figsize=(7, 3.8))
    idx = ev_is.index
    x = np.arange(len(idx))
    ax.bar(x - 0.2, ev_is["ICIR_annual"], 0.38, color=C[0], label="In-sample")
    ax.bar(x + 0.2, ev_oos.loc[idx, "ICIR_annual"], 0.38, color=C[1], label="Out-of-sample")
    ax.axhline(0, color="#cccccc", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(idx, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("Annualized ICIR")
    ax.set_title("Factor stability: in-sample vs out-of-sample ICIR")
    ax.legend(fontsize=8.5)
    figs["icir"] = _save(fig, out, "icir")

    # 9. 滾動 IC
    fig, ax = plt.subplots(figsize=(9, 2.8))
    ax.bar(ic_series.index, ic_series.values, color="#c9def7", width=1.5)
    ax.plot(ic_series.rolling(63).mean(), color=C[0], label="63-day rolling mean")
    ax.axhline(0, color="#cccccc", lw=1)
    ax.axvline(cut, color=INK2, lw=1, ls=":")
    ax.set_title("Daily Rank IC of the combined signal")
    ax.legend(loc="upper left", fontsize=8.5)
    figs["ic_ts"] = _save(fig, out, "ic_ts")

    # 10. 成本敏感度
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.plot(cost.index, cost["sharpe"], marker="o", color=C[0])
    for xx, v in zip(cost.index, cost["sharpe"]):
        ax.text(xx, v, f" {v:.2f}", fontsize=8, va="bottom", color=INK)
    ax.axhline(0, color="#cccccc", lw=1)
    ax.set_xlabel("One-way transaction cost (bps)")
    ax.set_ylabel("OOS Sharpe")
    ax.set_title("Cost sensitivity (out-of-sample)")
    figs["cost"] = _save(fig, out, "cost")

    # 11. 配置方法比較（至少兩個策略才有意義）
    if not alloc:
        return figs
    fig, ax = plt.subplots(figsize=(9, 3.6))
    names = {
        "equal": "Equal weight",
        "inv_vol": "Inverse volatility",
        "min_var": "Min-variance (Ledoit-Wolf)",
    }
    for i, (k, r) in enumerate(alloc.items()):
        ax.plot((1 + r).cumprod(), color=C[i], label=names[k])
    ax.axvline(cut, color=INK2, lw=1, ls=":")
    ax.set_title("Allocating across single-factor strategies")
    ax.set_ylabel("Growth of 1")
    ax.legend(loc="upper left", fontsize=8.5)
    figs["alloc"] = _save(fig, out, "alloc")
    return figs


def _fmt(df: pd.DataFrame, pct_cols=(), dec=3) -> str:
    d = df.copy()
    for c in d.columns:
        if c in pct_cols:
            d[c] = d[c].map(lambda v: f"{v:.1%}" if pd.notna(v) else "")
        elif pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: f"{v:.{dec}f}" if pd.notna(v) else "")
    return d.to_markdown()


def write_markdown(
    out, log, grid, ev_is, ev_oos, perf, perf_mkt, cost, rb, expo, yearly, alloc_perf, catalog, figs
):
    g = log["grid"]
    d = log["data"]
    src_note = (
        "**資料說明：本次為模擬市場資料**（含市場、產業與個股雜訊，並植入微弱的動能/反轉/低波動效應），"
        "用來驗證研究流程是否能「找回已知訊號、拒絕假訊號」。以真實台股執行請用 "
        "`python run_research.py --source yfinance`。"
        if d["source"] == "synthetic"
        else f"**資料說明：yfinance 台灣上市公司日資料，自訂股票清單（{d['tickers_file']}，"
        f"{d['tickers_count']} 檔）。**"
        "股票池依指定名單建立，歷史分析可能存在存活者偏差。"
        if d.get("tickers_file")
        else "**資料說明：yfinance 台灣50 成分股日資料（還原權值）。** 成分股清單為現行名單，存在倖存者偏差，見「研究限制」。"
    )
    pc = [
        "ann_return",
        "ann_vol",
        "max_drawdown",
        "VaR95_daily",
        "CVaR95_daily",
        "hit_rate",
        "avg_turnover",
    ]
    cols = [
        "ann_return",
        "ann_vol",
        "sharpe",
        "sortino",
        "max_drawdown",
        "calmar",
        "beta_to_mkt",
        "avg_turnover",
    ]
    main = perf.loc[["combo_ICIR", "combo_equal", "combo_ICIR_longonly"]][cols]
    single = perf.drop(index=["combo_ICIR", "combo_equal", "combo_ICIR_longonly"], level=0)[cols]
    evc = [
        "IC_mean",
        "ICIR_annual",
        "t_NW",
        "IC>0_ratio",
        "LS_ann_ret",
        "LS_sharpe",
        "monotonicity",
        "top_turnover",
    ]
    top_ideas = grid.sort_values("t_NW_IS", ascending=False).head(10)[
        ["family", "IC_IS", "t_NW_IS", "p_holm", "IC_OOS", "t_NW_OOS"]
    ]
    fam = grid.groupby("family").agg(
        n=("IC_IS", "size"),
        mean_IC_IS=("IC_IS", "mean"),
        mean_IC_OOS=("IC_OOS", "mean"),
        sig_holm=("sig_holm", "sum"),
    )

    names = ", ".join(
        f"`{s}`" + ("（反向）" if s in log.get("flipped", []) else "") for s in log["selected"]
    )
    if not log["selected"]:
        sel_line = (
            "**沒有任何核心因子入選**：樣本內 Rank IC 與多空報酬方向都不一致。"
            "因此沒有合成訊號，第 5、6 節的策略報酬皆為 0，不具意義。"
        )
    elif log.get("selection_mode") == "exploratory":
        sel_line = (
            f"**沒有任何核心因子通過樣本內篩選規則**（|t|>2、單調性≥0.8、IC 與多空報酬方向一致）。以下改為**探索模式**："
            f"從方向一致的因子中，取樣本內 |ICIR| 最高且彼此不高度相關的 {len(log['selected'])} 個因子：{names}。"
            f"這些因子未通過顯著性檢定，回測結果只用來觀察，不能當作有效策略的證據。"
        )
    else:
        sel_line = (
            f"依樣本內規則（|t|>2、方向調整後單調性≥0.8、IC 與多空報酬方向一致、去除相關>0.7 的重複訊號）選出 "
            f"**{len(log['selected'])}** 個因子：{names}。IC 顯著為負的因子反向使用。"
        )

    if not log["selected"]:
        alloc_section = "**未執行組合配置：沒有因子入選。**"
    elif len(log["selected"]) == 1:
        alloc_section = (
            f"本次只選出 1 個因子（{names}），等權、反波動與最小變異數配置都會是 100% 持有同一個策略，"
            "沒有可比較的配置結果，因此略過本節。績效請見第 5 節。"
        )
    else:
        alloc_section = _fmt(
            alloc_perf[["ann_return", "ann_vol", "sharpe", "max_drawdown"]],
            pct_cols=["ann_return", "ann_vol", "max_drawdown"],
        )
        alloc_section += f"\n\n![alloc]({figs['alloc']})"

    if log["selected"]:
        oos = perf.loc[("combo_ICIR", "OOS")]
        perf_lines = (
            f"- ICIR 加權多空組合 **樣本外** 年化報酬 {oos['ann_return']:.1%}、Sharpe {oos['sharpe']:.2f}、"
            f"最大回撤 {oos['max_drawdown']:.1%}（已扣成本）；對市場 beta {oos['beta_to_mkt']:.2f}。\n"
            f"- 考慮了 {g['n_ideas']} 次試驗後的 Deflated Sharpe 機率：**{log['deflated_sharpe_prob']:.2f}**。"
        )
    else:
        perf_lines = "- 沒有可回測的組合，因此不計算樣本外績效與 Deflated Sharpe。"

    md = f"""# 橫斷面股票因子研究報告
### Cross-Sectional Equity Factor Research — 獨立研究專案

{src_note}

| 項目 | 設定 |
|---|---|
| 樣本期間 | {d["start"]} ～ {d["end"]}（{d["n_days"]} 交易日） |
| 股票數 | {d["n_stocks"]}（平均可投資池 {d["avg_universe"]:.0f} 檔） |
| 樣本內 / 樣本外 | 前 70% ／ 後 30%（樣本外起始 {log["split"]["oos_start"]}） |
| 預測期 / 換倉 | 5 個交易日（每週） |
| 交易假設 | 訊號延遲 1 日成交、單邊成本 20 bps |
| 執行時間 | {log["runtime_sec"]} 秒 |

---

## 1. 摘要 Executive summary

- 系統化測試 **{g["n_ideas"]} 個因子構想**（{grid["family"].nunique()} 個家族 × 參數網格）。原始 p<5% 有 **{g["sig_raw_5pct"]}** 個，經 Holm 多重檢定修正後剩 **{g["sig_holm"]}** 個，達 Harvey-Liu-Zhu 建議 t>3 門檻者 **{g["pass_t3"]}** 個。
- 樣本內與樣本外 IC 的方向一致率 **{g["sign_consistency_IS_OOS"]:.0%}**，兩者相關係數 **{g["corr_IC_IS_OOS"]:.2f}**。
- {sel_line}
{perf_lines}

![equity]({figs["equity"]})
![drawdown]({figs["drawdown"]})

---

## 2. 研究流程 Research process

```
構想（經濟假說） → 因子計算 → 前處理（去極值/產業中性/標準化）
   → 單因子評估（IC、分位數、衰減、換手） → 多重檢定 → 樣本內篩選
   → 訊號合成 → 回測（延遲、成本） → 風險分析 → 樣本外驗證 → 組合配置
```

每一步都只使用「當下以前」的資料：股票池、前處理、合成權重（滾動 ICIR，額外延遲 horizon+1 天）、配置權重（滾動 252 天估計，次日生效）。

### 因子目錄（每個因子都附經濟假說）
{catalog.set_index("factor").to_markdown()}

---

## 3. 構想網格與多重檢定 Idea grid & multiple testing

{fam.to_markdown(floatfmt=".4f")}

![tstat]({figs["tstat"]})
![grid]({figs["grid"]})

**樣本內 t 值最高的 10 個構想**
{_fmt(top_ideas, dec=4)}

> 解讀：網格中大量構想屬於同一家族的參數變化，彼此高度相關，因此「顯著數量」不等於「獨立發現數量」。真正的判準是樣本外是否維持方向與強度，以及鄰近參數是否形成「高原」而非單一尖峰。

---

## 4. 單因子評估 Single-factor evaluation

**樣本內**
{_fmt(ev_is[evc], pct_cols=["LS_ann_ret", "IC>0_ratio", "top_turnover"])}

**樣本外**
{_fmt(ev_oos[evc], pct_cols=["LS_ann_ret", "IC>0_ratio", "top_turnover"])}

![icir]({figs["icir"]})
![decay]({figs["decay"]})
![corr]({figs["corr"]})

---

## 5. 訊號合成與回測 Combination & backtest

{_fmt(main, pct_cols=pc)}

市場（等權）基準：樣本內年化 {perf_mkt["IS"]["ann_return"]:.1%}、Sharpe {perf_mkt["IS"]["sharpe"]:.2f}；樣本外年化 {perf_mkt["OOS"]["ann_return"]:.1%}、Sharpe {perf_mkt["OOS"]["sharpe"]:.2f}。

![quantiles]({figs["quantiles"]})
![ic_ts]({figs["ic_ts"]})

**單因子多空策略**
{_fmt(single, pct_cols=pc)}

---

## 6. 風險與穩健性 Risk & robustness

**成本敏感度（樣本外）**
{_fmt(cost[["ann_return", "sharpe", "max_drawdown"]], pct_cols=["ann_return", "max_drawdown"])}

![cost]({figs["cost"]})

**換倉頻率敏感度（樣本外，20 bps）**
{_fmt(rb[["ann_return", "sharpe", "max_drawdown"]], pct_cols=["ann_return", "max_drawdown"])}

**風格曝險（投組權重 × 標準化特徵；接近 0 = 中性）**
{_fmt(expo)}

**逐年報酬**
{_fmt(yearly, pct_cols=list(yearly.columns))}

---

## 7. 組合配置 Portfolio allocation（樣本外）

{alloc_section}

---

## 8. 研究限制與下一步 Limitations

1. **倖存者偏差**：使用現行成分股回推歷史，會高估績效；正式研究應使用歷史成分股（point-in-time）。
2. **放空限制**：台股融券有成本、額度與停券期，多空結果僅代表訊號品質；實務上可參考純多頭版本或以期貨避險。
3. **交易成本**：20 bps 單邊為簡化假設；小型股的衝擊成本更高，應依成交量建模。
4. **基本面因子**：本專案僅使用量價資料；加入財報（價值、品質、獲利）需處理公告延遲。
5. **多重檢定**：網格內構想高度相關，Holm/Bonferroni 偏保守；可改用 bootstrap reality check 或 SPA 檢定。
"""
    with open(f"{out}/REPORT.md", "w", encoding="utf-8") as fh:
        fh.write(md)
