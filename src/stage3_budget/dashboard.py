"""Stage 3: 控制台 Dashboard - 运行一个 episode 并展示预算分配详情"""

import os

import numpy as np
import yaml
from stable_baselines3 import PPO

from src.stage3_budget.env import BudgetAllocationEnv


def run_dashboard(
    config_path: str = "configs/default.yaml",
    model_path: str | None = None,
) -> None:
    """运行一个 episode，逐天打印预算分配和效果。"""
    with open(config_path) as f:
        full_config = yaml.safe_load(f)

    config = full_config["stage3_budget"]
    seed = full_config["common"]["seed"]

    env = BudgetAllocationEnv(config, seed=seed)

    # 加载模型或使用随机策略
    model = None
    if model_path and os.path.exists(model_path + ".zip"):
        model = PPO.load(model_path)
        print("使用训练好的 PPO 策略\n")
    else:
        print("未找到模型，使用随机策略\n")

    obs, _ = env.reset()

    # 构建缩写标签
    labels = []
    abbrev = {"facebook": "FB", "google": "G", "tiktok": "TT"}
    for ch in config["channels"]:
        for rg in config["regions"]:
            labels.append(f"{abbrev.get(ch, ch)}-{rg.upper()}")

    print("=" * 90)
    print(f"{'Day':>4} | {'Budget':>10} | 各渠道分配 (预算 → 安装量)")
    print("=" * 90)

    total_reward = 0.0
    day = 1

    while True:
        if model is not None:
            action, _ = model.predict(obs, deterministic=True)
        else:
            action = env.action_space.sample()

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        allocation = info["allocation"]
        daily_spend = info["daily_spend"]

        # 计算各渠道当日安装量（从 total_installs 差值推算）
        parts = []
        for j in range(env.n_combos):
            budget_j = allocation[j] * daily_spend / max(allocation.sum(), 1e-8)
            parts.append(f"{labels[j]}=${allocation[j] * daily_spend:.0f}")

        line = f"Day {day:>2} | ${daily_spend:>9.0f} | "
        # 每行最多显示 4 个渠道
        for k in range(0, len(parts), 4):
            chunk = " | ".join(parts[k : k + 4])
            if k == 0:
                print(line + chunk)
            else:
                print(" " * len(line) + chunk)

        day += 1

        if terminated or truncated:
            break

    print("=" * 90)
    total_inst = info["total_installs"]
    total_sp = info["total_spend"]
    avg_cpi = total_sp / total_inst if total_inst > 0 else 0
    roi = total_inst * 5.0 / total_sp if total_sp > 0 else 0

    print(f"\n总结:")
    print(f"  总安装量: {total_inst:,.0f}")
    print(f"  总花费:   ${total_sp:,.0f}")
    print(f"  平均 CPI: ${avg_cpi:.2f}")
    print(f"  ROI:      {roi:.2f}x")
    print(f"  累计奖励: {total_reward:.2f}")
    print(f"  预算利用率: {total_sp / env.total_budget * 100:.1f}%")


if __name__ == "__main__":
    run_dashboard()
