"""对比 RL 策略 vs 固定出价 vs 规则出价"""
import os

import numpy as np
import yaml
from stable_baselines3 import SAC

from src.stage2_bidding.env import BiddingEnv


class FixedBidder:
    """固定出价策略"""

    def __init__(self, bid=2.0, min_bid=0.1, max_bid=10.0):
        self.action = np.array(
            [(bid - min_bid) / (max_bid - min_bid)], dtype=np.float32
        )

    def predict(self, obs, deterministic=True):
        return self.action, None


class PacingBidder:
    """Pacing 规则出价：根据预算消耗进度调整"""

    def __init__(self, base_bid=2.0, min_bid=0.1, max_bid=10.0):
        self.base_bid = base_bid
        self.min_bid = min_bid
        self.max_bid = max_bid

    def predict(self, obs, deterministic=True):
        budget_ratio = obs[0]
        time_remaining = 1.0 - obs[1]
        if time_remaining < 0.01:
            time_remaining = 0.01
        pacing_factor = budget_ratio / time_remaining
        bid = self.base_bid * np.clip(pacing_factor, 0.5, 2.0)
        action = np.array(
            [(bid - self.min_bid) / (self.max_bid - self.min_bid)], dtype=np.float32
        )
        action = np.clip(action, 0, 1)
        return action, None


def evaluate_policy(env, policy, n_episodes=20):
    """评估策略在多个 episode 上的表现"""
    results = {"installs": [], "spend": [], "cpi": [], "budget_util": []}
    for _ in range(n_episodes):
        obs, _ = env.reset()
        total_installs = 0
        total_spend = 0.0
        done = False
        while not done:
            action, _ = policy.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_installs += info["installs"]
            total_spend += info["cost"]
            done = terminated or truncated
        results["installs"].append(total_installs)
        results["spend"].append(total_spend)
        results["cpi"].append(total_spend / max(total_installs, 1))
        results["budget_util"].append(total_spend / env.daily_budget)
    return {k: (np.mean(v), np.std(v)) for k, v in results.items()}


def main():
    project_root = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    with open(os.path.join(project_root, "configs/default.yaml")) as f:
        config = yaml.safe_load(f)

    stage2_cfg = config["stage2_bidding"]
    env = BiddingEnv(stage2_cfg, seed=99)

    policies = {
        "Fixed($2.0)": FixedBidder(2.0, stage2_cfg["min_bid"], stage2_cfg["max_bid"]),
        "Pacing": PacingBidder(2.0, stage2_cfg["min_bid"], stage2_cfg["max_bid"]),
    }

    model_path = os.path.join(
        project_root, "artifacts/stage2_models/sac_bidding_final.zip"
    )
    if os.path.exists(model_path):
        policies["SAC (RL)"] = SAC.load(model_path)
    else:
        print(f"No trained model found at {model_path}, evaluating baselines only")

    print("\n=== Bidding Strategy Evaluation ===")
    print(
        f"{'Policy':<20} {'Installs':>12} {'Spend':>12} {'CPI':>10} {'Budget%':>10}"
    )
    print("-" * 64)

    all_results = {}
    for name, policy in policies.items():
        results = evaluate_policy(env, policy)
        all_results[name] = results
        inst = results["installs"]
        spend = results["spend"]
        cpi = results["cpi"]
        util = results["budget_util"]
        print(
            f"{name:<20} {inst[0]:>8.1f}±{inst[1]:<4.1f} "
            f"${spend[0]:>7.0f}±{spend[1]:<5.0f} "
            f"${cpi[0]:>6.2f}±{cpi[1]:<4.2f} "
            f"{util[0]:>7.1%}±{util[1]:<4.1%}"
        )

    return all_results


if __name__ == "__main__":
    main()
