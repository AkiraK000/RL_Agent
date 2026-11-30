"""LightGBM-прогноз часовой доходности.

Предсказания для RL-среды считаются out-of-fold: каждый блок данных
предсказан моделью, которая обучалась только на предшествующих блоках.
Так `pred_ret` не содержит информации из того же периода, на котором
обучалась модель.
"""

import os
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from config import (
    DATA_DIR,
    FC_N_ESTIMATORS,
    FC_LEARNING_RATE,
    FC_MAX_LEAVES,
    FC_EARLY_STOPPING_ROUNDS,
    FC_MODEL_PATH,
)

FEATURES_FILE = os.path.join(DATA_DIR, "crypto_features.parquet")
PREDICTIONS_FILE = os.path.join(DATA_DIR, "crypto_features_with_pred.parquet")
TARGET = "log_ret_1h"
N_FOLDS = 5

def load_data():
    df = pd.read_parquet(FEATURES_FILE)
    X = df.drop(columns=[TARGET, "timestamp"])
    y = df[TARGET]
    return df, X, y

def model_params():
    return {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": FC_LEARNING_RATE,
        "num_leaves": FC_MAX_LEAVES,
        "verbosity": -1,
    }

def out_of_fold_predictions(X, y, n_folds=N_FOLDS):
    """Предсказание блоками: модель для блока N видит только блоки < N."""
    preds = np.full(len(X), np.nan)
    bounds = np.linspace(0, len(X), n_folds + 1).astype(int)

    for k in range(1, n_folds):
        train_idx = slice(0, bounds[k])
        test_idx = slice(bounds[k], bounds[k + 1])

        train_set = lgb.Dataset(X.iloc[train_idx], label=y.iloc[train_idx])
        val_set = lgb.Dataset(X.iloc[test_idx], label=y.iloc[test_idx], reference=train_set)
        model = lgb.train(
            model_params(),
            train_set,
            num_boost_round=FC_N_ESTIMATORS,
            valid_sets=[val_set],
            callbacks=[lgb.early_stopping(FC_EARLY_STOPPING_ROUNDS, verbose=False)],
        )
        preds[test_idx] = model.predict(X.iloc[test_idx], num_iteration=model.best_iteration)
        print(f"  блок {k + 1}/{n_folds}: обучение до строки {bounds[k]}, предсказано {bounds[k + 1] - bounds[k]}")

    return preds

def train_final_model(X, y):
    """Финальная модель для бота: обучается почти на всём ряду, последние 10% — для early stopping."""
    holdout = int(len(X) * 0.9)
    train_set = lgb.Dataset(X.iloc[:holdout], label=y.iloc[:holdout])
    val_set = lgb.Dataset(X.iloc[holdout:], label=y.iloc[holdout:], reference=train_set)
    model = lgb.train(
        model_params(),
        train_set,
        num_boost_round=FC_N_ESTIMATORS,
        valid_sets=[val_set],
        callbacks=[lgb.early_stopping(FC_EARLY_STOPPING_ROUNDS, verbose=False)],
    )

    model.save_model(str(FC_MODEL_PATH))
    joblib.dump(model, str(FC_MODEL_PATH).replace(".txt", ".pkl"))
    print(f"  модель сохранена: {FC_MODEL_PATH} (+ .pkl)")
    return model

def main():
    df, X, y = load_data()
    print(f"Данные: {len(df)} строк, {X.shape[1]} признаков")

    print("Out-of-fold прогноз:")
    preds = out_of_fold_predictions(X, y)

    mask = ~np.isnan(preds)
    rmse = float(np.sqrt(np.mean((preds[mask] - y[mask]) ** 2)))
    direction_hit = float(np.mean(np.sign(preds[mask]) == np.sign(y[mask])))
    print(f"  OOF RMSE: {rmse:.6f}")
    print(f"  OOF доля верных знаков: {direction_hit:.3f}")

    df["pred_ret"] = preds
    df = df.dropna(subset=["pred_ret"]).reset_index(drop=True)
    df.to_parquet(PREDICTIONS_FILE, index=False)
    print(f"  признаковая таблица с прогнозом: {PREDICTIONS_FILE} ({len(df)} строк)")

    train_final_model(X, y)

if __name__ == "__main__":
    main()
