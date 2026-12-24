---
name: factor-research
description: 測試與回測橫斷面股票因子（台股或自訂清單）。當使用者想驗證選股因子或交易訊號構想、檢查前視偏差與過度擬合、比較樣本內外 IC 與 Sharpe、跑完整因子研究，或解讀 qfr 的 REPORT.md 時使用。
---

# 橫斷面因子研究

用 `qfr` 框架把選股構想變成可檢驗的結果。目標是誠實判斷訊號是否站得住腳，不是找出最漂亮的回測。

## 路徑與環境

- `SKILL_DIR`：這份 SKILL.md 所在目錄。
- 框架根目錄：若有 `SKILL_DIR/framework/` 就用它（打包版），否則是含有 `run_research.py` 的專案根目錄。
- 執行前確認套件可用；專案有 `.venv` 就用它的 Python。缺套件時安裝框架根目錄的 `requirements.txt`。
- 輸出與資料快取寫在目前工作目錄的 `output/`、`data/`。

## 選擇流程

| 使用者想要 | 做法 |
|---|---|
| 測試一個構想 | 流程 A |
| 跑完整研究（10 個核心因子＋102 個構想） | 流程 B |
| 解讀既有結果 | 正式報告在專案的 `report/`（台灣50，打包版沒有）；自己跑的在 `output/<資料集>/`。讀 `summary.json` 與 `REPORT.md`，套用「解讀規則」 |

## 流程 A：測試單一因子

1. **先寫假說**：用一句話說明為什麼這個訊號應該預測報酬、方向為何。使用者沒說清楚就提出你的假設並標明。
2. **寫因子檔**：參考 `SKILL_DIR/examples/reversal_10d.py`，定義 `factor(p)`，存到 `output/factor_tests/<名稱>.py`。
   - `p.close`、`p.volume`、`p.high`、`p.low`、`p.returns`、`p.dollar_volume` 都是 日期 × 股票 的 DataFrame。只有這些量價資料，沒有財報或籌碼；構想需要其他資料時直接說明做不到。
   - 回傳與 `p.close` 同形狀的 DataFrame，值越大代表越看好。
   - 只能用 t 日（含）以前的資料：不可用 `shift(-n)`、`rolling(center=True)`、`bfill()`，或全期間的平均、標準差、排名。
   - 不必自己去極值、標準化或延遲交易，框架會處理。
3. **先用模擬資料檢查程式能跑**：

   ```bash
   python SKILL_DIR/scripts/test_factor.py output/factor_tests/<名稱>.py
   ```

   模擬市場刻意植入了動能、短期反轉和低波動，所以這一步的績效**不是**市場證據。
4. **再用真實資料**（第一次需要網路）：

   ```bash
   python SKILL_DIR/scripts/test_factor.py output/factor_tests/<名稱>.py --source yfinance --trials N
   ```

   加 `--tickers-file <清單>` 可換股票池；框架根目錄的 `config/tickers_tw.txt` 是台股市值前 200。至少需要 25 檔有效股票。
5. **`--trials` 要誠實**：填同一構想至今在真實資料上試過的版本總數，包含失敗的與這次。每改一次參數就加一。
6. `verdict` 為 `invalid_lookahead` 時，修正因子再重跑，不要引用任何績效。

不要看了樣本外結果再回頭調參數。使用者要求這樣做時，照做但說明樣本外已不再是獨立驗證。

## 流程 B：完整研究

在框架根目錄執行：

```bash
python run_research.py                                                    # 模擬市場 → output/synthetic
python run_research.py --source yfinance                                  # 台灣50 → output/tw50
python run_research.py --source yfinance --tickers-file config/tickers_tw.txt --out output/tw200
```

每次執行產生 `REPORT.md`、`summary.json`、`figures/`、`tables/`，重跑會覆蓋同一目錄。`report/` 是正式報告，使用者要求更新時才把 `output/tw50/` 的 `REPORT.md`、`summary.json`、`figures/` 複製過去。要把新因子納入完整研究，在 `src/qfr/factors.py` 用 `@register` 登記，並執行 `python -m pytest -q`。

## 解讀規則

- 依序看：前視檢查 → 樣本內顯著性（`t_NW`、`p_IS_bonferroni`）→ 單調性 → 樣本外方向 → 扣成本後 Sharpe → 與核心因子的相關性。
- `passes_screen` 只代表通過初步篩選，不代表能獲利；`fails_screen` 要指出是哪幾項 `checks` 沒過。
- `flipped: true` 代表樣本內方向與假說相反，原本的假說沒有得到支持。
- 樣本外 Sharpe 很高但樣本內不顯著，較可能是運氣或市場環境，不要當成發現。
- 相關性 ≥ 0.7 表示大致是既有因子換個包裝。
- `run_research.py` 的 `selection_mode: exploratory` 代表沒有因子通過嚴格篩選，績效只供觀察；`none` 代表沒有因子的 IC 與多空報酬方向一致，沒有可用的績效。

## 回報格式

先用一句話說結論，再給一張樣本內／樣本外對照表（IC、t 值、Sharpe、最大回撤），列出沒通過的檢查，最後說明限制。數字一律引用輸出檔案，不要憑記憶或推估。

必須提到的限制：使用現行成分股造成倖存者偏差；台股放空有成本與限制，多空績效不等於可執行績效；單邊 20 bps 是簡化假設。

這是研究工具。不要提供個人化投資建議、買賣指示，也不要代為下單。
