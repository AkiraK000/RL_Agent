"""
Оценка агента на отложенном участке данных.

Последние 20% ряда не участвуют в обучении: агент прогоняется только по ним,
рядом считается пассивная стратегия «купил и держишь» на том же отрезке.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from config import (
    DATA_DIR,
    FIGURE_DIR,
    RL_MODEL_PATH,
    RL_WINDOW,
    RL_MAX_EPISODE_STEPS,
    RL_TRANSACTION_COST,
    RL_REWARD_SCALING,
)
from env import CryptoTradingEnv

TEST_FRACTION = 0.2
N_EPISODES = 20
HOURS_PER_YEAR = 24 * 365

def sharpe_hourly(returns: np.ndarray) -> float:
    """Sharpe для часовых доходностей."""
    if len(returns) < 2:
        return 0.0
    std = returns.std()
    if std == 0 or np.isnan(std):
        return 0.0
    return float(np.sqrt(HOURS_PER_YEAR) * returns.mean() / std)

def run_episode(model, env, seed: int):
    obs, _ = env.reset(seed=seed)
    equities, prices, actions = [], [], []
    done = False

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        equities.append(info["equity"])
        prices.append(info["price"])
        actions.append(int(action))

    return np.array(equities), np.array(prices), np.array(actions)

def main():
    df = pd.read_parquet(os.path.join(DATA_DIR, "crypto_features_with_pred.parquet"))

    split = int(len(df) * (1 - TEST_FRACTION))
    # окно контекста перед тестовым отрезком, чтобы наблюдение было полным
    test_df = df.iloc[split - RL_WINDOW:].reset_index(drop=True)
    max_steps = min(RL_MAX_EPISODE_STEPS, len(test_df) - RL_WINDOW - 2)

    env = CryptoTradingEnv(
        test_df,
        window=RL_WINDOW,
        transaction_cost=RL_TRANSACTION_COST,
        reward_scaling=RL_REWARD_SCALING,
        max_episode_steps=max_steps,
    )
    model = PPO.load(str(RL_MODEL_PATH))

    period_start = test_df["timestamp"].iloc[RL_WINDOW]
    period_end = test_df["timestamp"].iloc[-1]
    print(f"Тестовый период: {period_start} … {period_end} ({len(test_df)} часов)")
    print(f"Эпизодов: {N_EPISODES}, длина до {max_steps} часов\n")

    rows = []
    first_equity = first_baseline = None

    for i in range(N_EPISODES):
        equities, prices, actions = run_episode(model, env, seed=i)
        agent_return = equities[-1] - 1.0

        # пассивная стратегия на том же отрезке, с теми же комиссиями
        baseline_return = prices[-1] / prices[0] - 1.0 - 2 * RL_TRANSACTION_COST
        step_returns = np.diff(equities) / equities[:-1]

        hold, buy, sell = (int((actions == a).sum()) for a in (0, 1, 2))
        rows.append({
            "эпизод": i,
            "доход агента, %": agent_return * 100,
            "buy & hold, %": baseline_return * 100,
            "Sharpe": sharpe_hourly(step_returns),
            "hold": hold,
            "buy": buy,
            "sell": sell,
        })

        if i == 0:
            first_equity, first_baseline = equities, prices / prices[0]

    table = pd.DataFrame(rows)
    print(table.round(2).to_string(index=False))

    mean_agent = table["доход агента, %"].mean()
    mean_baseline = table["buy & hold, %"].mean()
    hit_rate = (table["доход агента, %"] > table["buy & hold, %"]).mean() * 100

    print(f"\nСредний доход агента:      {mean_agent:+.2f}%")
    print(f"Средний купил-и-держи:     {mean_baseline:+.2f}%")
    print(f"Средний Sharpe:            {table['Sharpe'].mean():.2f}")
    print(f"Эпизодов лучше пассива:    {hit_rate:.0f}%")

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(first_equity, label="Агент", color="tab:blue")
    ax.plot(first_baseline, label="Купил и держишь", color="tab:orange", alpha=0.7)
    ax.set_title("Первый эпизод на тестовом отрезке: equity агента и пассивной стратегии")
    ax.set_xlabel("Часы")
    ax.set_ylabel("Стоимость портфеля, начальная = 1.0")
    ax.legend()
    ax.grid(alpha=0.3)

    out_path = os.path.join(FIGURE_DIR, "paper_trading.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"\nГрафик сохранён: {out_path}")

if __name__ == "__main__":
    main()
