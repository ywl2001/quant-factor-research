"""
資料層 Data layer
-----------------
兩種資料來源：
1. yfinance  : 真實市場資料（台股請用 2330.TW 這種代碼），在你自己的電腦執行。
2. synthetic : 模擬市場（含市場因子、產業因子、個股雜訊），用來驗證研究流程與單元測試。

所有函式回傳「寬表」(wide panel)：index = 日期, columns = 股票代碼。
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

# 台灣 50 成分股（示範用代碼清單，實際成分請以證交所公告為準）
TW50 = [
    "2330.TW",
    "2317.TW",
    "2454.TW",
    "2308.TW",
    "2382.TW",
    "2881.TW",
    "2882.TW",
    "2891.TW",
    "2303.TW",
    "2412.TW",
    "3711.TW",
    "2886.TW",
    "2884.TW",
    "1216.TW",
    "2885.TW",
    "3231.TW",
    "2892.TW",
    "2357.TW",
    "2002.TW",
    "2880.TW",
    "2883.TW",
    "5880.TW",
    "2890.TW",
    "3008.TW",
    "2345.TW",
    "2603.TW",
    "1303.TW",
    "1301.TW",
    "3037.TW",
    "2887.TW",
    "2327.TW",
    "2379.TW",
    "3034.TW",
    "4938.TW",
    "2395.TW",
    "6669.TW",
    "3045.TW",
    "2207.TW",
    "1101.TW",
    "2912.TW",
    "5871.TW",
    "2301.TW",
    "4904.TW",
    "6505.TW",
    "2801.TW",
    "3017.TW",
    "1326.TW",
    "2059.TW",
    "3661.TW",
    "2408.TW",
]


@dataclass
class Panel:
    """研究用資料容器"""

    close: pd.DataFrame
    volume: pd.DataFrame
    high: pd.DataFrame | None = None
    low: pd.DataFrame | None = None
    sector: pd.Series | None = None  # 股票 -> 產業
    source: str = "unknown"

    @property
    def returns(self) -> pd.DataFrame:
        return self.close.pct_change(fill_method=None)

    @property
    def dollar_volume(self) -> pd.DataFrame:
        return self.close * self.volume


# ---------------------------------------------------------------- yfinance
def read_tickers(path: str) -> list[str]:
    """讀取股票清單：每行一個代碼，忽略空白行與 # 註解"""
    with open(path, encoding="utf-8") as fh:
        return [t.strip() for t in fh if t.strip() and not t.strip().startswith("#")]


def _cache_path(tickers, start, end, cache_dir) -> str:
    """檔名含清單雜湊，避免檔數相同但內容不同的清單共用快取"""
    digest = hashlib.sha256(",".join(sorted(tickers)).encode()).hexdigest()[:8]
    return os.path.join(cache_dir, f"yf_{len(tickers)}_{digest}_{start}_{end}.pkl")


def _read_cache(tickers, start, end, cache_dir) -> pd.DataFrame | None:
    path = _cache_path(tickers, start, end, cache_dir)
    if os.path.exists(path):
        return pd.read_pickle(path)
    # 舊版檔名只含檔數：確認股票代碼完全相同才沿用
    legacy = os.path.join(cache_dir, f"yf_{len(tickers)}_{start}_{end}.pkl")
    if os.path.exists(legacy):
        raw = pd.read_pickle(legacy)
        if set(raw["Close"].columns) == set(tickers):
            return raw
    return None


def load_yfinance(tickers=None, start="2015-01-01", end=None, cache_dir="data") -> Panel:
    """下載真實資料並快取成 pickle（第二次執行就不必重抓）"""
    import yfinance as yf  # 延遲匯入：模擬模式不需要安裝

    tickers = tickers or TW50
    os.makedirs(cache_dir, exist_ok=True)
    raw = _read_cache(tickers, start, end, cache_dir)
    if raw is None:
        raw = yf.download(
            tickers, start=start, end=end, auto_adjust=True, progress=False, group_by="column"
        )
        raw.to_pickle(_cache_path(tickers, start, end, cache_dir))

    close = raw["Close"].dropna(how="all", axis=1)
    keep = close.columns
    panel = Panel(
        close=close,
        volume=raw["Volume"][keep],
        high=raw["High"][keep],
        low=raw["Low"][keep],
        source="yfinance",
    )
    return clean_panel(panel)


# ---------------------------------------------------------------- synthetic
def make_synthetic(n_stocks=150, n_days=252 * 8, n_sectors=8, seed=42) -> Panel:
    """
    模擬市場：r_it = beta_i * mkt_t + sector_t + 特質報酬 e_it
    並刻意放入「微弱」的可預測性（中期動能、短期反轉、低波動異象），
    讓研究流程能抓到訊號，也有大量雜訊——就像真實市場。
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2017-01-02", periods=n_days)
    names = [f"S{i:03d}" for i in range(n_stocks)]

    beta = rng.normal(1.0, 0.3, n_stocks).clip(0.3, 2.0)
    sector_id = rng.integers(0, n_sectors, n_stocks)
    idio_vol = rng.uniform(0.010, 0.030, n_stocks)  # 日特質波動
    base_vol = rng.lognormal(13, 1, n_stocks)  # 成交量規模

    mkt = rng.standard_t(5, n_days) * 0.009 + 0.0003
    sec = rng.normal(0, 0.005, (n_days, n_sectors))

    ret = np.zeros((n_days, n_stocks))
    eps_hist = np.zeros((n_days, n_stocks))
    for t in range(n_days):
        eps = rng.standard_t(4, n_stocks) * idio_vol / np.sqrt(2)
        alpha = np.zeros(n_stocks)
        if t > 260:
            mom = eps_hist[t - 252 : t - 21].sum(0)  # 12-1 月動能（特質部分）
            rev = eps_hist[t - 5 : t].sum(0)  # 1 週反轉
            alpha += 0.012 * (mom - mom.mean()) / (mom.std() + 1e-9) * idio_vol
            alpha -= 0.020 * (rev - rev.mean()) / (rev.std() + 1e-9) * idio_vol
            alpha -= 0.00010 * (idio_vol - idio_vol.mean()) / idio_vol.std()  # 低波動異象
        eps_hist[t] = eps
        ret[t] = beta * mkt[t] + sec[t, sector_id] + eps + alpha

    close = pd.DataFrame(100 * np.exp(np.cumsum(np.log1p(ret), 0)), dates, names)
    shock = np.abs(ret) / idio_vol
    volume = pd.DataFrame(
        base_vol * (0.6 + 0.4 * shock) * rng.lognormal(0, 0.3, ret.shape), dates, names
    ).round()
    rng_hl = np.abs(rng.normal(0, 1, ret.shape)) * idio_vol
    high = close * (1 + rng_hl)
    low = close * (1 - rng_hl)

    # 模擬上市/下市：部分股票前段期間無資料（避免倖存者偏差的練習）
    for j in rng.choice(n_stocks, n_stocks // 10, replace=False):
        cut = rng.integers(100, n_days // 2)
        for df in (close, volume, high, low):
            df.iloc[:cut, j] = np.nan

    sector = pd.Series([f"Sector{k}" for k in sector_id], index=names)
    return clean_panel(Panel(close, volume, high, low, sector, source="synthetic"))


# ---------------------------------------------------------------- cleaning
def clean_panel(p: Panel, min_price=1.0) -> Panel:
    """基本清理：去除異常價格、極端單日報酬（資料錯誤）"""
    close = p.close.where(p.close > min_price)
    r = close.pct_change(fill_method=None)
    bad = r.abs() > 0.5  # 單日 ±50% 多半是資料錯誤（台股漲跌幅10%）
    close = close.mask(bad)
    p.close = close
    p.volume = p.volume.where(close.notna())
    return p


def universe_mask(p: Panel, lookback=60, min_history=252, top_n=None) -> pd.DataFrame:
    """
    可投資股票池：上市滿 min_history 天、過去 lookback 天有成交，
    可選擇只取成交金額前 top_n（流動性篩選）。只用「當天以前」的資料 → 無前視偏差。
    """
    hist = p.close.notna().cumsum()
    adv = p.dollar_volume.rolling(lookback, min_periods=lookback // 2).mean()
    mask = (hist >= min_history) & adv.notna() & p.close.notna()
    if top_n:
        rank = adv.where(mask).rank(axis=1, ascending=False)
        mask &= rank <= top_n
    return mask
