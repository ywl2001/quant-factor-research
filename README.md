# Cross-Sectional Equity Factor Research｜橫斷面股票因子研究

> 一個從資料、因子、統計檢定、回測、風險到組合配置的**完整、可重現**量化研究框架。
> 純 Python（pandas / numpy / scipy），不依賴任何量化平台。

**本文結果來自台灣50真實資料，完整報告見 [report/REPORT.md](report/REPORT.md)。**

![台灣50：扣除成本後的累積報酬](report/figures/fig_equity.png)

## 這個專案證明什麼

| 能力 | 在專案中的位置 |
|---|---|
| **研究能力**：從經濟假說出發，系統化測試 100+ 構想 | `src/qfr/factors.py`、`src/qfr/ideas.py` |
| **統計能力**：Rank IC、Newey-West t、多重檢定（Bonferroni/Holm/BH）、Deflated Sharpe | `src/qfr/evaluation.py`、`src/qfr/validation.py` |
| **回測經驗**：訊號延遲、交易成本、權重漂移、樣本內/外切分、成本與換倉敏感度 | `src/qfr/backtest.py` |
| **風險分析**：回撤、VaR/CVaR、beta、風格曝險、因子相關性 | `src/qfr/risk.py` |
| **組合建構**：IC/ICIR 加權合成、反波動、Ledoit-Wolf 最小變異數 | `src/qfr/portfolio.py` |
| **工程能力**：模組化、單元測試（含「前視偏差」測試）、一鍵重現 | `tests/`、`run_research.py` |

## 快速開始

```bash
pip install -r requirements.txt
python run_research.py                     # 模擬市場：約 25 秒，驗證流程
python run_research.py --source yfinance   # 台灣50 真實資料（需網路）
python -m pytest -q                        # 單元測試
```

進階選項：

```bash
python run_research.py --source yfinance --tickers-file config/tickers_tw.txt --out output/tw200
python run_research.py --source yfinance --tickers-file config/tickers_tw.txt --top-n 200 --out output/liquid200
python run_research.py --n-synth 50 --out output/synth50
```

`--tickers-file` 指向純文字清單：每行一個 yfinance 代碼，不加逗號或引號；空白行及以 `#` 開頭的註解會忽略。例如：

```text
# 台灣上市公司代碼
2330.TW
2454.TW
```

`config/tickers_tw.txt` 是本專案依證交所公開資料整理的台灣上市公司市值前 200 名清單。指定 `--tickers-file` 時，`--top-n` 會在該清單下載到的股票中，依過去 60 個交易日的平均成交金額逐日篩選流動性前 N 名；它是流動性篩選，不是市值排名。未提供 ticker 檔時，yfinance 模式使用程式內建的台灣50清單。

`--n-synth 50` 會建立 50 檔**合成股票**，不是抓取台灣50或任何真實股票。當你想快速測試較小股票池、觀察樣本數對因子檢定／篩選的影響，或離線驗證研究流程時使用；模擬結果不應當作真實市場績效。

若沒有任何因子通過篩選，程式會改為**探索模式**並在報告中明確標示。兩種模式都要求樣本內 Rank IC 與多空報酬方向一致；IC 為負的入選因子會反向使用。

每次執行會在 `output/<資料集>/` 產生 `REPORT.md`、`summary.json`、`figures/`（圖）和 `tables/`（中間結果 CSV），可用 `--out` 指定其他位置。`output/` 不納入版控。

`report/` 是唯一納入版控的正式報告，內容是台灣50執行結果中的 `REPORT.md`、`summary.json` 和 `figures/`。更新方式：重跑 `python run_research.py --source yfinance`，再把 `output/tw50/` 的這三項複製到 `report/`。

## 研究流程

![量化因子研究架構流程圖](docs/architecture/quant-factor-research-architecture.svg)

此架構圖也有可在瀏覽器點選節點的 [GitHub Pages 互動版](https://ywl2001.github.io/quant-factor-research/)。開啟節點可查看程式輸入、處理步驟、輸出數據與研究洞察。圖表資料來源為 `docs/diagram.json`。

修改圖表資料後，重新產生 README 使用的靜態 SVG（網頁會直接讀取 `docs/diagram.json`）；`--check` 檢查 SVG 是否過期，不會修改檔案：

```bash
python scripts/render_architecture_svg.py
python scripts/render_architecture_svg.py --check
```

Pages 由 `.github/workflows/deploy-pages.yml` 自動部署：合併到 `main` 後會更新網站。初次設定時，請在 GitHub 專案的 **Settings → Pages → Build and deployment → Source** 選擇 **GitHub Actions**。本機預覽互動網頁可執行 `python -m http.server 8000 --directory docs`，再開啟 `http://localhost:8000`。

```
經濟假說 → 因子計算 → 前處理（MAD去極值 / 產業中性 / z-score）
   → 單因子評估（Rank IC、ICIR、NW t、分位數單調性、IC衰減、換手）
   → 102 個構想網格 + 多重檢定 → 樣本內篩選（t>2、單調性、多空方向一致、去重複）
   → 滾動 ICIR 加權合成 → 回測（延遲1日、20bps）→ 風險 → 樣本外驗證 → 配置
```

## 架構與資料流

`run_research.py` 是流程入口，將下列模組串成一次完整研究：

```mermaid
flowchart LR
    CLI["run_research.py<br/>CLI 參數與流程協調"]
    DATA["data.py<br/>載入、清理、股票池遮罩"]
    FACTORS["factors.py<br/>核心因子"]
    IDEAS["ideas.py<br/>102 個構想網格"]
    PRE["preprocess.py<br/>去極值、中性化、標準化"]
    EVAL["evaluation.py<br/>IC、ICIR、NW t、單調性"]
    VALID["validation.py<br/>樣本切分、多重檢定、DSR"]
    SELECT["樣本內篩選<br/>相關性去重／探索模式"]
    PORT["portfolio.py<br/>訊號合成與配置"]
    BT["backtest.py<br/>延遲成交與交易成本"]
    RISK["risk.py<br/>績效、回撤、曝險"]
    REPORT["report.py<br/>Markdown 報告與圖表"]
    OUTPUT["輸出目錄<br/>REPORT.md、summary.json、figures、tables"]

    CLI --> DATA
    DATA --> FACTORS
    DATA --> IDEAS
    DATA --> PRE
    FACTORS --> PRE
    PRE --> EVAL
    IDEAS --> EVAL
    IDEAS --> VALID
    DATA --> VALID
    EVAL --> VALID
    EVAL --> SELECT
    SELECT --> PORT
    PRE --> PORT
    DATA --> PORT
    PORT --> BT
    DATA --> BT
    BT --> RISK
    PORT --> RISK
    EVAL --> REPORT
    VALID --> REPORT
    SELECT --> REPORT
    BT --> REPORT
    RISK --> REPORT
    REPORT --> OUTPUT
```

資料以 `data.py` 的 `Panel` 與逐日股票池遮罩流入因子、前處理及回測。構想網格和核心因子評估後，篩選只使用樣本內結果；若沒有因子通過嚴格條件，流程會明確切換到探索模式。回測報酬與權重再交給風險分析及報告產生器。

| 模組 | 主要輸入 → 輸出 |
|---|---|
| `data.py` | yfinance／合成資料 → 價格、報酬、成交量、產業及股票池 |
| `factors.py`、`ideas.py` | 市場資料 → 核心訊號與參數化研究構想 |
| `preprocess.py`、`evaluation.py`、`validation.py` | 原始訊號與報酬 → 標準化因子、評估統計及檢定結果 |
| `portfolio.py`、`backtest.py` | 篩選後訊號與價格 → 組合權重、報酬及換手 |
| `risk.py`、`report.py` | 策略結果與評估統計 → 風險指標、Markdown、圖表及 CSV |

### CI 與安全檢查

- [CI workflow](.github/workflows/ci.yml)：push／PR 時執行 Ruff（檢查與格式）、架構圖同步檢查、pytest 和合成資料 smoke test，並保存研究報告及圖表 artifact。
- [CodeQL workflow](.github/workflows/codeql.yml)：對 Python 程式碼執行 CodeQL 分析，包含 push／PR 與定期掃描。

## 研究結論：台灣50

樣本外區間為 2023-05-04～2026-11-27，組合為 ICIR 加權多空，已扣單邊 20 bps 成本。

| 股票池 | 入選因子 | 樣本外年化報酬 | 樣本外 Sharpe | 最大回撤 | Deflated Sharpe | 原始顯著數 | Holm 後顯著數 |
|---|---|---:|---:|---:|---:|---:|---:|
| 台灣50（50 檔） | 嚴格：`mom_6_1` | 8.6% | 0.63 | -22.3% | 0.29 | 17 | 0 |

只有 `mom_6_1` 通過樣本內篩選；102 個構想在 Holm 修正後沒有任何一個顯著。考慮試驗次數後的 Deflated Sharpe 只有 0.29，因此**不能視為已驗證的投資策略**。使用現行成分股也有存活者偏差。

### 對照：市值前 200

同一流程換成 200 檔股票（`config/tickers_tw.txt`，依 2026-11-26 市值排序），樣本外區間相同：

| 股票池 | 入選因子 | 樣本外年化報酬 | 樣本外 Sharpe | 最大回撤 | Deflated Sharpe | 原始顯著數 | Holm 後顯著數 |
|---|---|---:|---:|---:|---:|---:|---:|
| 市值前 200（200 檔） | 探索：`mom_6_1`、`mom_12_1`、`amihud_illiq` | 3.6% | 0.34 | -19.0% | 0.15 | 16 | 0 |

沒有因子通過嚴格篩選，結果屬於**探索模式**，不是策略有效的證據，且同樣有存活者偏差。這組結果對篩選規則非常敏感：加入「IC 與多空報酬方向一致」的條件前，入選的是另外三個因子，樣本外 Sharpe 為 -2.06。這項條件只使用樣本內資料判斷，但它是在看過舊的樣本外結果之後才加入的，所以改善後的數字不能當成獨立驗證。

### 模擬資料的用途

`--source synthetic`（預設）會產生已知植入動能、短期反轉和低波動效應的假市場，只用來確認流程找得回已知訊號、不會無中生有，也供 CI 自動檢查。它的績效沒有市場意義，因此不列在本文。

## 專案結構

```
quant-factor-research/
├── run_research.py          # 一鍵執行全部研究
├── src/qfr/
│   ├── data.py              # 資料下載、清理、可投資股票池
│   ├── factors.py           # 10 個經典因子（附經濟假說與文獻）
│   ├── ideas.py             # 102 個構想網格
│   ├── preprocess.py        # 去極值、中性化、標準化
│   ├── evaluation.py        # IC、NW t、分位數、衰減、換手
│   ├── backtest.py          # 向量化回測引擎
│   ├── risk.py              # 績效與風險指標
│   ├── portfolio.py         # 訊號合成與資產配置
│   ├── validation.py        # 多重檢定、Deflated Sharpe
│   └── report.py            # 圖表與報告
├── report/                  # 正式報告（台灣50）：REPORT.md、summary.json、figures/
├── config/tickers_tw.txt    # 台灣上市公司市值前 200 名清單
├── tests/                   # 前視偏差、成本、篩選、樣本切分、skill 等測試
├── scripts/                 # 產生架構圖、打包 skill
├── docs/                    # GitHub Pages 互動架構圖
├── .claude/skills/          # AI skill：factor-research
└── output/                  # 每次執行的結果（不納入版控）
```

## 研究限制

倖存者偏差（現行成分股）、台股放空限制、成本模型簡化、尚未納入基本面因子、網格內構想高度相關。詳見 [report/REPORT.md](report/REPORT.md) 第 8 節。

## 參考文獻

Jegadeesh & Titman (1993)；Amihud (2002)；Ang, Hodrick, Xing & Zhang (2006)；Bali, Cakici & Whitelaw (2011)；
Frazzini & Pedersen (2014)；George & Hwang (2004)；Harvey, Liu & Zhu (2016)；Bailey & López de Prado (2014)；Ledoit & Wolf (2004)。
