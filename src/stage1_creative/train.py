import os

import numpy as np
import yaml

from src.common.metrics import compute_cumulative_regret
from src.common.visualize import plot_regret_comparison
from src.stage1_creative.agents import (
    EpsilonGreedyAgent,
    LinUCBAgent,
    NeuralBanditAgent,
    UCBAgent,
)
from src.stage1_creative.env import CreativeSelectionEnv


def main():
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    config_path = os.path.join(project_root, "configs", "default.yaml")
    with open(config_path) as f:
        config = yaml.safe_load(f)

    stage1_cfg = config["stage1_creative"]
    seed = config["common"]["seed"]
    episodes = stage1_cfg["episodes"]
    eval_interval = stage1_cfg["eval_interval"]
    n_actions = stage1_cfg["n_creatives"]

    env = CreativeSelectionEnv(stage1_cfg, seed=seed)

    agents = [
        EpsilonGreedyAgent(n_actions, epsilon=stage1_cfg["epsilon"]),
        UCBAgent(n_actions, c=stage1_cfg["ucb_c"]),
        LinUCBAgent(n_actions, alpha=stage1_cfg["linucb_alpha"]),
        NeuralBanditAgent(n_features=16, n_actions=n_actions, epsilon=stage1_cfg["epsilon"]),
    ]

    # 追踪每个 agent 的 rewards 和 oracle_rewards
    all_rewards = {a.get_name(): np.zeros(episodes) for a in agents}
    all_oracle = np.zeros(episodes)

    for ep in range(episodes):
        obs, _ = env.reset()
        oracle_reward = env.get_oracle_reward(obs)
        all_oracle[ep] = oracle_reward

        for agent in agents:
            action = agent.select_action(obs)
            _, reward, _, _, _ = env.step(action)
            agent.update(obs, action, reward)
            all_rewards[agent.get_name()][ep] = reward

        if (ep + 1) % eval_interval == 0:
            print(f"Episode {ep + 1}/{episodes}")
            for agent in agents:
                name = agent.get_name()
                cum_regret = compute_cumulative_regret(
                    all_rewards[name][: ep + 1], all_oracle[: ep + 1]
                )
                avg_ctr = np.mean(all_rewards[name][: ep + 1])
                print(f"  {name}: regret={cum_regret[-1]:.1f}, avg_ctr={avg_ctr:.4f}")

    # 最终统计
    print("\n=== Final Results ===")
    regret_results = {}
    for agent in agents:
        name = agent.get_name()
        cum_regret = compute_cumulative_regret(all_rewards[name], all_oracle)
        regret_results[name] = cum_regret
        avg_ctr = np.mean(all_rewards[name])
        print(f"{name}: final_regret={cum_regret[-1]:.1f}, avg_ctr={avg_ctr:.4f}")

    # 绘制 regret 对比图
    artifacts_dir = os.path.join(project_root, "artifacts")
    os.makedirs(artifacts_dir, exist_ok=True)
    save_path = os.path.join(artifacts_dir, "stage1_regret_comparison.png")
    plot_regret_comparison(regret_results, save_path)


if __name__ == "__main__":
    main()
