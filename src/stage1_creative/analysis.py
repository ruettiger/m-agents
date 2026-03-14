import os

import numpy as np
import yaml

from src.common.features import build_context
from src.common.visualize import plot_heatmap
from src.stage1_creative.agents import LinUCBAgent
from src.stage1_creative.env import CreativeSelectionEnv


def main():
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    config_path = os.path.join(project_root, "configs", "default.yaml")
    with open(config_path) as f:
        config = yaml.safe_load(f)

    stage1_cfg = config["stage1_creative"]
    seed = config["common"]["seed"]
    n_actions = stage1_cfg["n_creatives"]
    n_regions = stage1_cfg["n_regions"]
    n_devices = stage1_cfg["n_devices"]
    n_time_slots = stage1_cfg["n_time_slots"]
    episodes = stage1_cfg["episodes"]

    # 训练 LinUCB
    env = CreativeSelectionEnv(stage1_cfg, seed=seed)
    agent = LinUCBAgent(n_actions, alpha=stage1_cfg["linucb_alpha"])

    print("Training LinUCB agent...")
    for ep in range(episodes):
        obs, _ = env.reset()
        action = agent.select_action(obs)
        _, reward, _, _, _ = env.step(action)
        agent.update(obs, action, reward)
        if (ep + 1) % 2000 == 0:
            print(f"  Episode {ep + 1}/{episodes}")

    # 分析每个地区的素材选择分布
    rng = np.random.default_rng(seed)
    n_samples = 1000
    freq_matrix = np.zeros((n_regions, n_actions))

    print("Analyzing regional preferences...")
    for region in range(n_regions):
        for _ in range(n_samples):
            device = rng.integers(n_devices)
            time_slot = rng.integers(n_time_slots)
            history_ctr = rng.uniform(0, 1)
            context = build_context(region, device, time_slot, history_ctr,
                                    n_regions, n_devices, n_time_slots)
            action = agent.select_action(context)
            freq_matrix[region, action] += 1

    # 归一化为频率
    freq_matrix /= n_samples

    # 打印 Top-3
    print("\n=== Regional Creative Preferences ===")
    for region in range(n_regions):
        top3 = np.argsort(freq_matrix[region])[-3:][::-1]
        top3_str = ", ".join(
            f"Creative {c}({freq_matrix[region, c]:.2%})" for c in top3
        )
        print(f"Region {region}: {top3_str}")

    # 生成热力图
    artifacts_dir = os.path.join(project_root, "artifacts")
    os.makedirs(artifacts_dir, exist_ok=True)
    save_path = os.path.join(artifacts_dir, "stage1_creative_heatmap.png")
    x_labels = [f"C{i}" for i in range(n_actions)]
    y_labels = [f"Region {i}" for i in range(n_regions)]
    plot_heatmap(freq_matrix, x_labels, y_labels,
                 "Creative Selection Frequency by Region", save_path)


if __name__ == "__main__":
    main()
