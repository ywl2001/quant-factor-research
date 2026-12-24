"""範例因子：10 日反轉。檔案只需要定義 factor(p)。"""


def factor(p):
    # 值越大 = 預期未來報酬越高；第 t 日只能使用 t 日（含）以前的資料
    return -(p.close / p.close.shift(10) - 1)
