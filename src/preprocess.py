"""Сборка признаков из OHLCV: индикаторы, лаги и целевая переменная."""

import os
import pandas as pd
import numpy as np
from ta.momentum import RSIIndicator
from ta.trend import MACD, SMAIndicator
from ta.volatility import AverageTrueRange
from config import DATA_DIR

def load_raw():
    """
    Читает OHLCV‑файл, который был сохранён в `collect.py`.
    Возвращает кортеж (ohlcv, onchain). Поскольку сейчас мы работаем
    только с OHLCV, второй элемент – `None`.
    """
    ohlcv = pd.read_parquet(os.path.join(DATA_DIR, "crypto_ohlcv.parquet"))
    return ohlcv, None

def build_features(ohlcv: pd.DataFrame, onchain: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Формирует признаки:
        • RSI (14)
        • MACD (12, 26, 9) + сигнальная линия
        • SMA (20)
        • ATR (14)
        • Лаги цены (1‑6ч)
        • (опционально) on‑chain‑данные
        • Целевая переменная `log_ret_1h` (лог‑возврат за 1ч)
    """
    df = ohlcv.copy()
    df["rsi_14"] = RSIIndicator(close=df["close"], window=14, fillna=False).rsi()
    macd_obj = MACD(close=df["close"], window_fast=12, window_slow=26, window_sign=9, fillna=False)
    df["macd"] = macd_obj.macd()
    df["macd_signal"] = macd_obj.macd_signal()
    df["sma_20"] = SMAIndicator(close=df["close"], window=20, fillna=False).sma_indicator()
    df["atr_14"] = AverageTrueRange(high=df["high"],low=df["low"],close=df["close"],window=14,fillna=False).average_true_range()
    for lag in range(1, 7):
        df[f"close_lag{lag}"] = df["close"].shift(lag)
    if onchain is not None and len(onchain) > 0:
        df = df.join(onchain, how="left")
    df["log_ret_1h"] = np.log(df["close"]).diff().shift(-1)

    df = df.dropna().reset_index(drop=True)
    return df

def save_features(df: pd.DataFrame):
    """
    Сохраняет готовый датафрейм в `data/crypto_features.parquet`.
    """
    out_path = os.path.join(DATA_DIR, "crypto_features.parquet")
    df.to_parquet(out_path, index=False)
    print(f"Таблица признаков сохранена: {out_path} (строк: {len(df)})")

def main():
    ohlcv, onchain = load_raw()
    feats = build_features(ohlcv, onchain)
    save_features(feats)

if __name__ == "__main__":
    main()
