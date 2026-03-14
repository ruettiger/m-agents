"""使用 SB3 SAC 训练竞价策略"""
import os

import yaml
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback

from src.stage2_bidding.env import BiddingEnv


def main():
    project_root = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    with open(os.path.join(project_root, "configs/default.yaml")) as f:
        config = yaml.safe_load(f)

    stage2_cfg = config["stage2_bidding"]
    env = BiddingEnv(stage2_cfg, seed=config["common"]["seed"])
    eval_env = BiddingEnv(stage2_cfg, seed=config["common"]["seed"] + 1)

    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=stage2_cfg["learning_rate"],
        batch_size=256,
        buffer_size=100000,
        learning_starts=1000,
        verbose=1,
        seed=config["common"]["seed"],
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(project_root, "artifacts/stage2_models/"),
        log_path=os.path.join(project_root, "artifacts/stage2_logs/"),
        eval_freq=10000,
        n_eval_episodes=10,
        deterministic=True,
    )

    total_timesteps = stage2_cfg["total_timesteps"]
    print(f"Training SAC for {total_timesteps} timesteps...")
    model.learn(total_timesteps=total_timesteps, callback=eval_callback)

    save_path = os.path.join(
        project_root, "artifacts/stage2_models/sac_bidding_final"
    )
    model.save(save_path)
    print(f"Model saved to {save_path}")


if __name__ == "__main__":
    main()
