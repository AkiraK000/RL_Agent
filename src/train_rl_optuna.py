import os
import numpy as np
import optuna
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback
from stable_baselines3.common.monitor import Monitor
from config import (
    DATA_DIR,
    LOG_DIR,
    RL_MODEL_PATH,
    RL_LEARNING_RATE,
    RL_GAMMA,
    RL_WINDOW,
    RL_MAX_EPISODE_STEPS,
    RL_TRANSACTION_COST,
    RL_REWARD_SCALING,
)
from env import CryptoTradingEnv

class EquityLoggerCallback(BaseCallback):
    """Записывает состояние баланса каждые n_steps шагов в CSV."""
    def __init__(self, n_steps: int = 200, verbose: int = 1):
        super().__init__(verbose)
        self.n_steps = n_steps
        self.history = []

    def _get_real_env(self):
        """
        Возвращает вложенный CryptoTradingEnv, чтобы добраться до .equity-поля.
        Зачем оно вообще надо - сохранил на будущее в журнал решений.
        Проблема вообще интересная, связана с косячной реализацией специального окружения в
        библиотеке stable-baseline3, которую уже давно никто не чинит и просто решают таким
        вот интересным костылем.
        """
        env = self.training_env.envs[0]          # первый элемент VecEnv
        # Monitor может быть вложен в несколько уровней, поэтому «спуск»
        while hasattr(env, "env"):
            env = env.env
        return env

    def _on_step(self) -> bool:
        if self.num_timesteps % self.n_steps == 0:
            real_env = self._get_real_env()
            equity = real_env.equity
            self.history.append([self.num_timesteps, equity])
        return True

    def _on_training_end(self):
        df = pd.DataFrame(self.history, columns=["step", "equity"])
        out_path = os.path.join(LOG_DIR, "equity_optuna_log.csv")
        df.to_csv(out_path, index=False)
        print(f"Лог equity сохранён: {out_path}")

def objective(trial: optuna.trial.Trial) -> float:
    """
    Возвращаем среднюю награду, полученную агентом после короткого обучения.
    Ее мы и будем максимизировать.
    Всё, что мы пробуем менять с пояснениями, а то тут названия вообще не говорящие:

    * learning_rate   – лог‑униформное от 1e‑5 до 1e‑2. Это будет уровень "резкости" при коррекции весов. Выше значение - быстрее смещается в нужную сторону, но труднее достичь наиболее оптимального значения.
    * gamma           – от 0.90 до 0.9999. Отличный параметр, но жутко трудный в подборе. Чем ближе к единице - тем более значимыми агент считает долгосрочные успехи. Чем ближе к нулю - тем важнее краткосрочные и сиюминутные.
    * n_steps         – [64, 128, 256, 512]. Тут тоже пляски с бубном, а не параметр. По сути чем больше значение - тем дольше и затратнее по памяти будет обучение, но лучше результат в среднем. Чем меньше - тем быстрее, но и хуже будет результат. Ограничено объемом имеющихся данных, так что до бесконечности не выйдет раздуть. Да и не всегда больше = лучше, везде баланс важен.
    * batch_size      – [32, 64, 128, 256]. Связано с предыдущим полем. Это мини-батчи, на которых идет непосредтсвенно обучение. С настройкой муторно всё, там 3 других параметра задействованы в расчетах, так что если читает кто-то кроме меня - лучше не трогать без понимания процесса или хотя бы погуглить перед этом.
    * ent_coef       – лог‑униформное от 1e‑5 до 0.1. Коэффициент энтропии. По названию ясно, но опишу. Параметр отвечает за то, насколько стабильным является установившийся результат обучения и насколько сильно сужается пространство для маневра у обучения и модели при обучении со времени.
    * net_arch       – одна из предопределенных MLP‑архитектур.
    """
    # Настройка гиперпараметров
    learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-2)
    gamma = trial.suggest_float("gamma", 0.90, 0.9999)
    n_steps = trial.suggest_categorical("n_steps", [64, 128, 256, 512])
    batch_size = trial.suggest_categorical("batch_size", [32, 64, 128, 256])
    ent_coef = trial.suggest_float("ent_coef", 0.01, 0.4)
    # Также подбираем архитектуру сети
    # Возможные варианты net_arch (внутри MlpPolicy) – задаём списки слоёв
    net_arch_name = trial.suggest_categorical(
        "net_arch",
        ["tiny", "small", "medium"]
    )
    if net_arch_name == "tiny":
        net_arch = dict(pi=[32, 32], vf=[32, 32])
    elif net_arch_name == "small":
        net_arch = dict(pi=[64, 64], vf=[64, 64])
    else:  # medium
        net_arch = dict(pi=[128, 128], vf=[128, 128])

    policy_kwargs = dict(net_arch=net_arch)

    # Подгружаем данные (фичи с предсказанием)
    df_path = os.path.join(DATA_DIR, "crypto_features_with_pred.parquet")
    df = pd.read_parquet(df_path)    # Не люблю работать с parquet, но реализация под csv сильно хромает технически, насколько мог заметить и насколько помню
    # Ну и то самое проблемное окружение. В будущем можно сменить на SubprocVecEnv, оно покруче и на удивление по стабильнее. Особенно на тяжелых средах.
    train_env = DummyVecEnv([lambda: Monitor(
        CryptoTradingEnv(df,
                         window=RL_WINDOW,
                         transaction_cost=RL_TRANSACTION_COST,
                         reward_scaling=RL_REWARD_SCALING,
                         max_episode_steps=RL_MAX_EPISODE_STEPS),
        filename=os.path.join(LOG_DIR, "train_monitor.csv"))])

    eval_env = DummyVecEnv([lambda: Monitor(
        CryptoTradingEnv(df,
                         window=RL_WINDOW,
                         transaction_cost=RL_TRANSACTION_COST,
                         reward_scaling=RL_REWARD_SCALING,
                         max_episode_steps=RL_MAX_EPISODE_STEPS),
        filename=os.path.join(LOG_DIR, "eval_monitor.csv"))])

    # Коллбэк с поисков
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(LOG_DIR, "optuna", "best_model"),
        log_path=os.path.join(LOG_DIR, "optuna", "log"),
        eval_freq=10_000,          # Оценку проводим каждые 10000 шагов. Можно крутить
        deterministic=True,
        render=False,
        verbose=0,
    )
    equity_cb = EquityLoggerCallback(n_steps=5000)    # В логи записываем каждые 5к шагов, тоже можно крутить, зависит от того, как много данных об обучении вы хотите собрать

    # Короткое обучение
    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=learning_rate,
        gamma=gamma,
        n_steps=n_steps,
        batch_size=batch_size,
        ent_coef=ent_coef,
        policy_kwargs=policy_kwargs,
        verbose=0,
    )
    model.learn(total_timesteps=100_000, callback=[eval_cb, equity_cb])

    # Оцениваем получившуюся модель
    mean_reward, std_reward = evaluate_policy(
        model,
        eval_env,
        n_eval_episodes=10,    # Тут стоит задуматься, как именно оценивать модель. Тоже может сильно на результат влиять
        deterministic=True,
        warn=False,
    )

    return mean_reward

# Запуск Optuna‑исследования (магия оптимизации, чесслово)
def run_optuna_search(
    n_trials: int = 30,
    timeout: int | None = None,
    seed: int = 42,
) -> optuna.study.Study:
    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = optuna.pruners.MedianPruner()

    study = optuna.create_study(
        study_name="ppo_crypto_optuna",
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
    )
    study.optimize(objective, n_trials=n_trials, timeout=timeout)

    # Вывод лучших параметров
    print("\nЛучшая попытка:")
    best = study.best_trial
    print(f"  Оценка награды: {best.value:.4f}")
    print("  Параметры модели:")
    for k, v in best.params.items():
        print(f"    {k}: {v}")

    # Сохранение результатов
    df = study.trials_dataframe()

    # Приводим datetime‑столбцы к строкам, чтобы JSON мог их сериализовать
    for col in df.select_dtypes(include=["datetime64[ns]"]).columns:
        df[col] = df[col].astype(str)

    out_json = os.path.join(LOG_DIR, "optuna_study_results.json")
    os.makedirs(os.path.dirname(out_json), exist_ok=True)

    df.to_json(out_json, orient="records", date_format="iso", indent=2)

    print(f"\nПолный журнал обучения: {out_json}")
    return study

# Пере‑обучение лучшей модели
def train_best_model(best_params: dict):
    """
    Принимает словарь гиперпараметров, полученных из лучшего обучающего набора,
    обучает агента на полном количестве шагов обучения и сохраняет
    модель в RL_MODEL_PATH.
    """
    df_path = os.path.join(DATA_DIR, "crypto_features_with_pred.parquet")
    df = pd.read_parquet(df_path)

    # Окружение (полный размер эпизода)
    env = DummyVecEnv(
        [lambda: CryptoTradingEnv(
            df,
            window=RL_WINDOW,
            transaction_cost=RL_TRANSACTION_COST,
            reward_scaling=RL_REWARD_SCALING,
            max_episode_steps=RL_MAX_EPISODE_STEPS,
        )]
    )

    # Архитектура сети из best_params
    net_arch_name = best_params["net_arch"]
    if net_arch_name == "tiny":
        net_arch = dict(pi=[32, 32], vf=[32, 32])
    elif net_arch_name == "small":
        net_arch = dict(pi=[64, 64], vf=[64, 64])
    else:  # medium
        net_arch = dict(pi=[128, 128], vf=[128, 128])
    policy_kwargs = dict(net_arch=net_arch)

    # Создаём PPO с лучшими гиперпараметрами
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=best_params["learning_rate"],
        gamma=best_params["gamma"],
        n_steps=best_params["n_steps"],
        batch_size=best_params["batch_size"],
        ent_coef=best_params["ent_coef"],
        policy_kwargs=policy_kwargs,
        verbose=0,
        tensorboard_log=os.path.join(LOG_DIR, "tensorboard_optuna"),
    )

    # Сохраняем equity‑лог для полного обучения
    equity_cb = EquityLoggerCallback(n_steps=5000)

    print("\nПереобучение лучшей модели на полном объёме timesteps...")
    model.learn(total_timesteps=500_000, callback=equity_cb)

    # Сохраняем модель в глобальном пути (будет использоваться в evaluate)
    os.makedirs(os.path.dirname(RL_MODEL_PATH), exist_ok=True)
    model.save(str(RL_MODEL_PATH))
    print(f"Модель сохранена: {RL_MODEL_PATH}")

def main():
    # Можно менять количество попыток для Optuna или поставить таймаут
    study = run_optuna_search(n_trials=10, timeout=None)
    best_params = study.best_trial.params
    train_best_model(best_params)

if __name__ == "__main__":
    main()
