"""Часовое окружение для одной пары (BTC/USDT)."""

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces
from config import (
    RL_WINDOW,
    RL_MAX_EPISODE_STEPS,
    RL_TRANSACTION_COST,
    RL_REWARD_SCALING,
)

DROP_COLUMNS = ["timestamp", "log_ret_1h"]

class CryptoTradingEnv(gym.Env):
    """Действия: 0 — держать, 1 — войти в лонг, 2 — закрыть лонг."""

    metadata = {"render_modes": ["human"]}

    def __init__(self, df: pd.DataFrame,
                 window: int = RL_WINDOW,
                 transaction_cost: float = RL_TRANSACTION_COST,
                 reward_scaling: float = RL_REWARD_SCALING,
                 max_episode_steps: int = RL_MAX_EPISODE_STEPS):
        super().__init__()

        self.df = df.reset_index(drop=True)
        self.window = window
        self.transaction_cost = transaction_cost
        self.reward_scaling = reward_scaling
        self.max_steps = max_episode_steps

        if len(self.df) < window + max_episode_steps + 2:
            raise ValueError(
                f"Данных слишком мало: {len(self.df)} строк при window={window} "
                f"и max_episode_steps={max_episode_steps}"
            )

        self.feature_columns = [c for c in self.df.columns if c not in DROP_COLUMNS]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.window, len(self.feature_columns)), dtype=np.float32
        )
        self.action_space = spaces.Discrete(3)

        self.current_step = None
        self.start_idx = None
        self.position = 0
        self.equity = 1.0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        max_start = len(self.df) - self.max_steps - 1
        self.start_idx = int(self.np_random.integers(self.window - 1, max_start))
        self.current_step = self.start_idx
        self.position = 0
        self.equity = 1.0
        return self._get_obs(), {}

    def _get_obs(self):
        """Окно закрытых свечей, включая текущую: всё известно на момент решения."""
        start = self.current_step - self.window + 1
        obs = self.df.iloc[start:self.current_step + 1][self.feature_columns]
        return obs.values.astype(np.float32)

    def step(self, action):
        price_now = float(self.df.loc[self.current_step, "close"])
        # Действие исполняется по текущей цене, комиссия — за смену позиции.
        cost = 0.0
        if action == 1 and self.position == 0:
            self.position = 1
            cost = self.transaction_cost
        elif action == 2 and self.position == 1:
            self.position = 0
            cost = self.transaction_cost

        next_step = self.current_step + 1
        terminated = next_step >= len(self.df) or next_step >= self.start_idx + self.max_steps

        if terminated:
            # Конец эпизода: позиция закрывается по текущей цене, платим комиссию.
            if self.position == 1:
                cost += self.transaction_cost
                self.position = 0
            price_next = price_now
        else:
            price_next = float(self.df.loc[next_step, "close"])

        step_return = self.position * (price_next / price_now - 1.0) - cost
        self.equity *= 1.0 + step_return
        reward = step_return * self.reward_scaling

        self.current_step = next_step
        info = {
            "equity": self.equity,
            "price": price_next,
            "position": self.position,
            "action": int(action),
        }
        return self._get_obs(), reward, terminated, False, info

    def render(self):
        print(
            f"step={self.current_step}, price={self.df.loc[self.current_step, 'close']:.2f}, "
            f"pos={self.position}, equity={self.equity:.4f}"
        )

    def close(self):
        pass
