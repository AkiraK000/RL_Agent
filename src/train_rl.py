"""
Файл устарел и уже не используется. Вместо него использовать train_rl_optuna.py
"""
import os
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from config import (
    DATA_DIR,
    LOG_DIR,
    RL_MODEL_PATH,
    RL_WINDOW,
    RL_MAX_EPISODE_STEPS,
    RL_TRANSACTION_COST,
    RL_REWARD_SCALING,
)
from env import CryptoTradingEnv

class EquityLoggerCallback(BaseCallback):
    """Записывает баланс агента каждые `n_steps` в CSV."""

    def __init__(self, n_steps: int = 100, verbose: int = 0):
        super().__init__(verbose)
        self.n_steps = n_steps
        self.history = []

    def _on_step(self) -> bool:
        if self.num_timesteps % self.n_steps == 0:
            equity = self.training_env.envs[0].equity
            self.history.append([self.num_timesteps, equity])
        return True

    def _on_training_end(self):
        df = pd.DataFrame(self.history, columns=["step", "equity"])
        out_path = os.path.join(LOG_DIR, "equity_log.csv")
        df.to_csv(out_path, index=False)
        print(f"Лог equity сохранён: {out_path}")

def main():
    # Загрузка фич с предсказанием
    df = pd.read_parquet(os.path.join(DATA_DIR, "crypto_features_with_pred.parquet"))

    # Создаём окружение
    env = DummyVecEnv(
        [lambda: CryptoTradingEnv(
            df,
            window=RL_WINDOW,
            transaction_cost=RL_TRANSACTION_COST,
            reward_scaling=RL_REWARD_SCALING,
            max_episode_steps=RL_MAX_EPISODE_STEPS,
        )]
    )

    # PPO‑модель
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=0.008181967511565707,
        gamma=0.9859869852673088,
        n_steps=128,
        batch_size=128,
        ent_coef=0.05188387426811918,
        seed=42,
        verbose=1,
        tensorboard_log=os.path.join(LOG_DIR, "tensorboard"),
    )

    # Тренируем
    callback = EquityLoggerCallback(n_steps=200)
    model.learn(total_timesteps=500_000, callback=callback)

    # Сохраняем
    #RL_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(RL_MODEL_PATH))
    print(f"Модель сохранена: {RL_MODEL_PATH}")

if __name__ == "__main__":
    main()
