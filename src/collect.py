"""Загрузка исторических OHLCV-данных (1 час) для BTC/USDT через ccxt.okx."""

import os
import time
import pandas as pd
import ccxt
from config import (
    DATA_DIR,
    SYMBOL,        # "BTC/USDT"
    TIMEFRAME,     # "1h"
    START_DATE,
    END_DATE,
)

# Утилиты для записи/чтения parquet
def _save_dataframe(df: pd.DataFrame, path_without_ext: str) -> None:
    """
    Пытается сохранить DataFrame в Parquet.
    Если импорт pyarrow не найден – сохраняет в CSV.
    """
    parquet_path = f"{path_without_ext}.parquet"
    csv_path = f"{path_without_ext}.csv"
    try:
        df.to_parquet(parquet_path, engine="pyarrow")
        print(f"Сохранён Parquet: {parquet_path} (rows={len(df)})")
    except Exception as exc:
        print(f"Не удалось записать Parquet ({exc}); сохраняем CSV: {csv_path}")
        df.to_csv(csv_path, index=False)
        print(f"Сохранён CSV: {csv_path} (rows={len(df)})")

def _load_dataframe(path_without_ext: str) -> pd.DataFrame:
    """
    Пытается прочитать Parquet, если такой файл есть.
    Если Parquet‑файла нет – читает CSV.
    """
    parquet_path = f"{path_without_ext}.parquet"
    csv_path = f"{path_without_ext}.csv"

    if os.path.exists(parquet_path):
        try:
            return pd.read_parquet(parquet_path, engine="pyarrow")
        except Exception as exc:
            print(f"Не удалось прочитать Parquet ({exc}); пробуем CSV.")
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    raise FileNotFoundError(f"Ни {parquet_path}, ни {csv_path} не существует.")

# Запрос к OKX через ccxt
def _fetch_okx_ohlcv(symbol: str = SYMBOL, timeframe: str = TIMEFRAME, start: str = START_DATE, end: str | None = END_DATE) -> pd.DataFrame:
    """
    Возвращает DataFrame с колонками:
        timestamp (UTC datetime), open, high, low, close, volume
    """
    exchange = ccxt.okx({
        "enableRateLimit": True,
        "options": {"adjustForTimeDifference": True},
    })
    since_ms = exchange.parse8601(f"{start}T00:00:00Z")
    if end is None:
        end_ms = exchange.milliseconds()
    else:
        end_ms = exchange.parse8601(f"{end}T00:00:00Z")

    limit = 1000          # максимум OKX за один запрос
    all_batches = []

    while since_ms < end_ms:
        try:
            batch = exchange.fetch_ohlcv(
                symbol,
                timeframe=timeframe,
                since=since_ms,
                limit=limit,
            )
        except ccxt.BaseError as exc:
            raise RuntimeError(f"ccxt.okx fetch_ohlcv failed: {exc}") from exc

        if not batch:
            break

        df_batch = pd.DataFrame(
            batch,
            columns=["timestamp", "open", "high", "low", "close", "volume"],
        )
        df_batch["timestamp"] = pd.to_datetime(
            df_batch["timestamp"], unit="ms", utc=True
        )
        all_batches.append(df_batch)

        # следующая итерация начинается сразу после последней свечи
        last_ts = batch[-1][0]
        since_ms = last_ts + 1
        # небольшая пауза, чтобы не превысить лимиты OKX
        time.sleep(0.15)

    if not all_batches:
        raise RuntimeError("OKX вернул пустой набор OHLCV‑данных")

    ohlcv = pd.concat(all_batches, ignore_index=True)
    ohlcv = ohlcv.set_index("timestamp")
    # Обрезаем точно до стартового значения (может быть чуть раньше из‑за лимита)
    ohlcv = ohlcv[ohlcv.index >= pd.to_datetime(start, utc=True)]
    return ohlcv

def fetch_ohlcv() -> pd.DataFrame:
    """
    Попытка загрузить данные через ccxt.okx.
    При любой ошибке читает из локального кеша (`crypto_ohlcv.parquet` или `.csv`).
    Если кеша нет – бросает RuntimeError.
    """
    cache_base = os.path.join(DATA_DIR, "crypto_ohlcv")
    try:
        print("Пытаемся загрузить исторические свечи с OKX (ccxt)...")
        df = _fetch_okx_ohlcv()
        _save_dataframe(df, cache_base)
        return df
    except Exception as err:
        print(f"Ошибка при запросе OKX: {err!s}")

    try:
        print(f"Читаем локальный кеш: {cache_base}.*")
        df = _load_dataframe(cache_base)
        print(f"Кеш загружен (rows={len(df)})")
        return df
    except FileNotFoundError:
        # Нет кеша и запрос не удался - явно сообщаем пользователю
        raise RuntimeError(
            "Не удалось получить исторические OHLCV‑данные ни из OKX, ни из локального кеша."
        ) from err

def main():
    # Разархивировать, если папок нет
    #os.makedirs(DATA_DIR, exist_ok=True)

    ohlcv = fetch_ohlcv()
    final_path = os.path.join(DATA_DIR, "crypto_ohlcv.parquet")
    try:
        ohlcv.to_parquet(final_path, engine="pyarrow")
        print(f"Финальный Parquet файл - {final_path} (rows={len(ohlcv)})")
    except Exception:
        csv_path = final_path.replace(".parquet", ".csv")
        ohlcv.to_csv(csv_path, index=False)
        print(f"Финальный CSV файл - {csv_path} (rows={len(ohlcv)})")

if __name__ == "__main__":
    main()
