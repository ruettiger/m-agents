"""竞价策略可视化"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from src.stage2_bidding.env import BiddingEnv


def plot_bid_over_time(env, policy, save_path, title="Bid Over Time"):
    """绘制一个 episode 中出价随时段变化"""
    obs, _ = env.reset()
    bids = []
    times = []
    for step in range(env.max_steps):
        action, _ = policy.predict(obs, deterministic=True)
        bid = env.min_bid + float(action[0]) * (env.max_bid - env.min_bid)
        bids.append(bid)
        times.append(step * 15 / 60)  # 转为小时
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(times, bids, linewidth=1.5)
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Bid ($)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved bid plot to {save_path}")


def plot_comparison_bars(results: dict, save_path: str):
    """ROI 对比柱状图"""
    names = list(results.keys())
    installs = [results[n]["installs"][0] for n in names]
    cpis = [results[n]["cpi"][0] for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].bar(
        names, installs, color=["steelblue", "orange", "green"][: len(names)]
    )
    axes[0].set_ylabel("Total Installs")
    axes[0].set_title("Installs Comparison")

    axes[1].bar(names, cpis, color=["steelblue", "orange", "green"][: len(names)])
    axes[1].set_ylabel("CPI ($)")
    axes[1].set_title("CPI Comparison")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved comparison to {save_path}")
