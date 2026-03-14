"""Stage 3: PPO 训练脚本"""

import os

import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from src.stage3_budget.env import BudgetAllocationEnv


class ProgressCallback(BaseCallback):
    """打印训练进度。"""

    def __init__(self, print_freq: int = 10000, verbose: int = 0):
        super().__init__(verbose)
        self.print_freq = print_freq

    def _on_step(self) -> bool:
        if self.num_timesteps % self.print_freq == 0:
            info = self.locals.get("infos", [{}])
            latest = info[-1] if info else {}
            total_inst = latest.get("total_installs", 0)
            total_sp = latest.get("total_spend", 0)
            print(
                f"[Step {self.num_timesteps:>7d}] "
                f"total_installs={total_inst:.0f}, total_spend=${total_sp:.0f}"
            )
        return True


def train(config_path: str = "configs/default.yaml") -> str:
    """训练 PPO 模型并保存。"""
    with open(config_path) as f:
        full_config = yaml.safe_load(f)

    config = full_config["stage3_budget"]
    seed = full_config["common"]["seed"]
    total_timesteps = config["total_timesteps"]

    env = BudgetAllocationEnv(config, seed=seed)

    model = PPO(
        "MlpPolicy",
        env,
        verbose=0,
        seed=seed,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
    )

    print(f"开始训练 PPO, total_timesteps={total_timesteps}")
    model.learn(
        total_timesteps=total_timesteps,
        callback=ProgressCallback(print_freq=10000),
    )

    save_dir = "artifacts/stage3_models"
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "ppo_budget_allocation")
    model.save(save_path)
    print(f"模型已保存到 {save_path}")

    return save_path


if __name__ == "__main__":
    train()
