"""Глобальные настройки проекта: пути, тикер, параметры RL и прогноза."""

import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Директории, куда будем сохранять и откуда читать данные
DATA_DIR    = os.path.join(PROJECT_ROOT, "data")
MODEL_DIR   = os.path.join(PROJECT_ROOT, "models")
FIGURE_DIR  = os.path.join(PROJECT_ROOT, "figures")
LOG_DIR     = os.path.join(PROJECT_ROOT, "logs")

for _dir in (DATA_DIR, MODEL_DIR, FIGURE_DIR, LOG_DIR):
    if not os.path.isdir(_dir):
        os.makedirs(_dir, exist_ok=True)

# Тикер, тайм‑фрейм и диапазон данных
BASE_ASSET = "BTC"
QUOTE_ASSET = "USDT"
SYMBOL = f"{BASE_ASSET}/{QUOTE_ASSET}"
TIMEFRAME = "1h"               # 1‑hour candles
START_DATE = "2020-01-01"      # первая доступная дата
END_DATE = None                # до текущего момента (если None)

# API‑ключи (берутся из переменных окружения)
OKX_API_KEY      = os.getenv("OKX_API_KEY")
OKX_SECRET_KEY   = os.getenv("OKX_SECRET_KEY")
OKX_PASSPHRASE   = os.getenv("OKX_PASSPHRASE")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID   = os.getenv("TELEGRAM_CHAT_ID")

# Параметры обучения‑RL
RL_WINDOW               = 24          # сколько часов «видит» агент
RL_MAX_EPISODE_STEPS   = 720          # 30 дней по часовым свечам
RL_TRANSACTION_COST    = 0.0005      # 0.05% на каждую транзакцию
RL_REWARD_SCALING      = 100.0
RL_GAMMA                = 0.95
RL_LEARNING_RATE       = 3e-4

# Параметры LightGBM‑forecast (Вариант был экспериментом и предшествовал RL-подходу)
FC_N_ESTIMATORS               = 2000
FC_LEARNING_RATE              = 0.003
FC_MAX_LEAVES                 = 64
FC_EARLY_STOPPING_ROUNDS     = 1000

# Путь к файлам модели (строковые пути, а не Path‑объекты)
FC_MODEL_PATH = os.path.join(MODEL_DIR, "lightgbm_forecast.txt")
RL_MODEL_PATH = os.path.join(MODEL_DIR, "ppo_crypto_agent.zip")
