# Cross-Sectional Equity Factor Research｜橫斷面股票因子研究

> 一個從資料、因子、統計檢定、回測、風險到組合配置的**完整、可重現**量化研究框架。
> 純 Python（pandas / numpy / scipy），不依賴任何量化平台。

![各因子樣本內與樣本外 ICIR（市值前 200）](output/tw200/fig_icir.png)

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
python run_research.py --source yfinance --tickers-file tickers_tw.txt --out output/tw200
python run_research.py --source yfinance --tickers-file tickers_tw.txt --top-n 200 --out output/liquid200
python run_research.py --n-synth 50 --out output/synth50
```

`--tickers-file` 指向純文字清單：每行一個 yfinance 代碼，不加逗號或引號；空白行及以 `#` 開頭的註解會忽略。例如：

```text
# 台灣上市公司代碼
2330.TW
2454.TW
```

`tickers_tw.txt` 是本專案依證交所公開資料整理的台灣上市公司市值前 200 名清單。指定 `--tickers-file` 時，`--top-n` 會在該清單下載到的股票中，依過去 60 個交易日的平均成交金額逐日篩選流動性前 N 名；它是流動性篩選，不是市值排名。未提供 ticker 檔時，yfinance 模式使用程式內建的台灣50清單。

`--n-synth 50` 會建立 50 檔**合成股票**，不是抓取台灣50或任何真實股票。當你想快速測試較小股票池、觀察樣本數對因子檢定／篩選的影響，或離線驗證研究流程時使用；模擬結果不應當作真實市場績效。

若沒有任何因子通過篩選，程式會改為**探索模式**並在報告中明確標示。樣本內 IC 顯著為負的因子會反向使用。

每次執行會產生 `REPORT.md`（完整研究報告）、11 張圖和所有中間結果 CSV。未指定 `--out` 時，依資料來源寫入各自的目錄：

| 目錄 | 內容 | 是否納入版控 |
|---|---|---|
| `output/synthetic/` | 模擬市場（預設） | ✅ |
| `output/tw50/` | 台灣50 真實資料 | ✅ |
| `output/tw200/` | 市值前 200 真實資料 | ✅ |
| `output/` 下的其他目錄 | 自訂執行結果 | ❌ |

## 研究流程

![量化因子研究架構流程圖](docs/architecture/quant-factor-research-architecture.svg)

此架構圖也提供 VS Code 互動版，以及可在瀏覽器點選節點的 [GitHub Pages 網頁](https://ywl2001.github.io/quant-factor-research/)。開啟節點可查看程式輸入、處理步驟、輸出數據與研究洞察。圖表資料來源為 `.github/extensions/quant-factor-research-architecture/diagram.json`。

修改圖表資料後，重新產生 README 使用的靜態 SVG 及 Pages 網頁資料；`--check` 檢查生成檔是否過期，不會修改檔案：

```bash
python scripts/render_architecture_svg.py
python scripts/render_architecture_svg.py --check
```

Pages 由 `.github/workflows/deploy-pages.yml` 自動部署：合併到 `main` 後會更新網站。初次設定時，請在 GitHub 專案的 **Settings → Pages → Build and deployment → Source** 選擇 **GitHub Actions**。本機預覽互動網頁可執行 `python -m http.server 8000 --directory docs`，再開啟 `http://localhost:8000`。

```
經濟假說 → 因子計算 → 前處理（MAD去極值 / 產業中性 / z-score）
   → 單因子評估（Rank IC、ICIR、NW t、分位數單調性、IC衰減、換手）
   → 102 個構想網格 + 多重檢定 → 樣本內篩選（t>2、單調性、去重複）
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
    OUTPUT["輸出目錄<br/>summary.json、CSV、PNG、REPORT.md"]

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

## 為什麼先用模擬資料？——驗證「研究流程本身」是對的

模擬市場中我**已知**植入了哪些效應（中期動能、短期反轉、低波動），也知道哪些沒有（例如成交量衝擊）。
好的研究流程應該：找回植入的訊號、拒絕不存在的訊號、對反向對照組給出相反結論。

| 檢查 | 結果 |
|---|---|
| 植入的動能（16 個變體） | 14 個在 Holm 修正後顯著 ✅ |
| 植入的短期反轉（1–10 日） | 顯著；長期（126 日）反而方向相反 ✅ |
| **未植入**的量價家族（29 個變體） | 僅 1 個顯著（且是反轉的代理）✅ 接近隨機誤判率 |
| 反向對照組 `anti_mom` | 顯著為**負** ✅ |
| 隨機訊號（單元測試） | t 值不顯著 ✅ |
| 「偷看未來」訊號（單元測試） | 延遲 1 日後優勢消失 ✅ |

確認流程可靠後，再換上真實資料，得到的結論才值得相信。

## 研究結論（台股真實資料）

以下為 yfinance 歷史回測；兩組樣本外區間皆為 2023-05-04～2026-11-27。

| 股票池 | Holm 後顯著數 | 原始顯著數 | IC 方向一致率 | 篩選模式 | ICIR 組合樣本外 Sharpe | Deflated Sharpe |
|---|---:|---:|---:|---|---:|---:|
| 台灣50（50 檔） | 0 | 17 | 85% | 嚴格（`mom_6_1`） | 0.63 | 0.54 |
| 市值前 200（200 檔） | 0 | 16 | 68% | 探索 | -2.06 | 0.00* |

台灣50 只有 `mom_6_1` 通過嚴格樣本內篩選；200 檔沒有核心因子通過，因此處於**探索模式**。兩組的構想網格在 Holm 修正後都沒有顯著結果，都不是已驗證的投資策略。兩組績效方向相反，反映結果對股票池選擇敏感；台灣50 使用現行成分股，200 檔則依 2026-11-26 市值名單回測，兩者都有存活者偏差，且 200 檔並非歷史逐日市值前 200 名。

\* Deflated Sharpe 顯示至小數點後兩位；200 檔的未四捨五入值為 `5.89e-07`。

## 主要結果（模擬資料，樣本外 2022-05 ～ 2024-09）

| 策略 | 年化報酬 | Sharpe | 最大回撤 |
|---|---|---|---|
| ICIR 加權多空組合 | 9.9% | 2.00 | -2.4% |
| 等權多空組合 | 8.4% | 1.86 | -3.9% |

> ⚠️ 模擬市場的訊號是刻意植入的，數字只用來證明流程能正確運作，**不代表真實市場可獲得的報酬**。真實資料結果請見 `output/tw50/REPORT.md` 與 `output/tw200/REPORT.md`。

## AI skill：用對話測試因子

`.claude/skills/factor-research/` 把這個框架包成 AI skill。在 Claude Code 開啟本專案後，直接描述想法即可，例如「幫我測試 20 日量價背離因子」；也可以輸入 `/factor-research`。Skill 會寫出因子、檢查前視偏差、分開評估樣本內外，再說明結果與限制。

不透過 AI 也能直接執行測試工具：

```bash
python .claude/skills/factor-research/scripts/test_factor.py .claude/skills/factor-research/examples/reversal_10d.py
```

要在其他地方使用，可打包成內含框架程式的 zip：

```bash
python scripts/package_skill.py            # 產生 dist/factor-research.zip
```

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
├── tests/test_core.py       # 前視偏差、隨機訊號、成本、中性化等測試
├── .claude/skills/          # AI skill：factor-research
├── scripts/                 # 產生架構圖、打包 skill
├── docs/                    # GitHub Pages 互動架構圖
├── tickers_tw.txt           # 台灣上市公司市值前 200 名清單
└── output/                  # 報告、圖表、CSV
    ├── synthetic/           # 模擬市場
    ├── tw50/                # 台灣50
    └── tw200/               # 市值前 200
```

## 研究限制

倖存者偏差（現行成分股）、台股放空限制、成本模型簡化、尚未納入基本面因子、網格內構想高度相關。詳見 `output/tw50/REPORT.md` 第 8 節。

## 參考文獻

Jegadeesh & Titman (1993)；Amihud (2002)；Ang, Hodrick, Xing & Zhang (2006)；Bali, Cakici & Whitelaw (2011)；
Frazzini & Pedersen (2014)；George & Hwang (2004)；Harvey, Liu & Zhu (2016)；Bailey & López de Prado (2014)；Ledoit & Wolf (2004)。
