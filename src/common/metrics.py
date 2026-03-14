import numpy as np


def compute_cumulative_regret(
    rewards: np.ndarray, oracle_rewards: np.ndarray
) -> np.ndarray:
    return np.cumsum(oracle_rewards - rewards)


def compute_rolling_ctr(rewards: np.ndarray, window: int = 100) -> np.ndarray:
    if len(rewards) < window:
        return np.cumsum(rewards) / np.arange(1, len(rewards) + 1)
    kernel = np.ones(window) / window
    rolling = np.convolve(rewards, kernel, mode="valid")
    # pad the beginning with expanding-window averages
    prefix = np.cumsum(rewards[: window - 1]) / np.arange(1, window)
    return np.concatenate([prefix, rolling])


def compute_cumulative_reward(rewards: np.ndarray) -> np.ndarray:
    return np.cumsum(rewards)
