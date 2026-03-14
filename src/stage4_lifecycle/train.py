"""使用 d3rlpy CQL 进行离线 RL 训练"""
import os
import numpy as np


def main():
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_path = os.path.join(project_root, "data/processed/lifecycle_data.npz")

    # 如果数据不存在，先生成
    if not os.path.exists(data_path):
        from src.stage4_lifecycle.data_pipeline import generate_synthetic_data, save_dataset
        data = generate_synthetic_data()
        os.makedirs(os.path.dirname(data_path), exist_ok=True)
        save_dataset(data, data_path)

    # 加载数据
    raw = np.load(data_path)
    observations = raw["observations"]
    actions = raw["actions"].reshape(-1, 1).astype(np.int64)
    rewards = raw["rewards"].astype(np.float32)
    terminals = raw["terminals"].astype(np.float32)

    try:
        import d3rlpy

        # 创建 d3rlpy dataset
        dataset = d3rlpy.dataset.MDPDataset(
            observations=observations,
            actions=actions,
            rewards=rewards,
            terminals=terminals,
        )

        print(f"Dataset: {dataset.size()} transitions")

        # 使用 CQL (Conservative Q-Learning)
        cql = d3rlpy.algos.DiscreteCQLConfig(
            learning_rate=1e-4,
            batch_size=256,
        ).create(device="cpu:0")

        # 训练
        save_dir = os.path.join(project_root, "artifacts/stage4_models")
        os.makedirs(save_dir, exist_ok=True)

        cql.fit(
            dataset,
            n_steps=10000,
            n_steps_per_epoch=1000,
            experiment_name="lifecycle_cql",
        )

        # 保存模型
        model_path = os.path.join(save_dir, "cql_lifecycle.d3")
        cql.save(model_path)
        print(f"Model saved to {model_path}")

        # 简单评估: 在数据上预测动作分布
        sample_obs = observations[:100]
        predicted_actions = cql.predict(sample_obs)
        action_counts = np.bincount(predicted_actions.flatten().astype(int), minlength=4)
        action_names = ["none", "push", "reward", "promo"]
        print("\nPredicted action distribution (first 100 samples):")
        for name, count in zip(action_names, action_counts):
            print(f"  {name}: {count}%")

    except Exception as e:
        print(f"d3rlpy 训练出错: {e}")
        print("请确认 d3rlpy>=2.8 已安装: uv add d3rlpy")
        raise


if __name__ == "__main__":
    main()
