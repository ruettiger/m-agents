"""生成模拟的历史用户行为数据，转换为 d3rlpy 格式"""
import numpy as np


def generate_synthetic_data(n_users=10000, n_steps=30, seed=42):
    """生成模拟历史数据

    每个用户有 n_steps 天的行为记录。

    状态 (6维):
    - activity_level: 活跃度 [0,1]
    - days_since_last_play: 上次登录天数 (归一化) [0,1]
    - total_playtime_hours: 总游戏时长 (归一化) [0,1]
    - payment_history: 付费历史金额 (归一化) [0,1]
    - game_progress: 游戏进度 [0,1]
    - churn_risk: 流失风险评分 [0,1]

    动作 (4种):
    0: 不干预
    1: 推送通知
    2: 奖励道具
    3: 特惠活动

    奖励:
    - 用户回流: +1
    - 用户付费: +付费金额
    - 用户流失: -10
    """
    rng = np.random.default_rng(seed)

    observations = []
    actions = []
    rewards = []
    terminals = []

    for user_id in range(n_users):
        # 用户初始状态
        activity = rng.uniform(0.3, 1.0)
        days_since = 0.0
        playtime = rng.uniform(0, 0.5)
        payment = rng.uniform(0, 0.3)
        progress = rng.uniform(0, 0.5)

        for step in range(n_steps):
            # 计算流失风险
            churn_risk = np.clip(
                0.3 - activity * 0.5 + days_since * 0.8 - payment * 0.2,
                0, 1
            )

            state = np.array([
                activity, days_since, playtime, payment, progress, churn_risk
            ], dtype=np.float32)

            # 历史策略（随机 + 简单规则）
            if churn_risk > 0.7:
                action = rng.choice([1, 2, 3])  # 高风险用户更积极干预
            elif churn_risk > 0.4:
                action = rng.choice([0, 1, 2])
            else:
                action = rng.choice([0, 0, 0, 1])  # 低风险用户少干预

            # 计算奖励（干预效果）
            reward = 0.0
            if action == 0:  # 不干预
                if rng.random() < churn_risk * 0.3:
                    reward = -10.0  # 流失
                    activity *= 0.5
                    days_since = min(days_since + 0.1, 1.0)
                else:
                    reward = 0.1  # 正常留存
            elif action == 1:  # 推送通知
                if rng.random() < 0.3:
                    reward = 1.0  # 回流
                    activity = min(activity + 0.1, 1.0)
                    days_since = max(days_since - 0.05, 0)
            elif action == 2:  # 奖励道具
                if rng.random() < 0.5:
                    reward = 1.5
                    activity = min(activity + 0.15, 1.0)
                    days_since = max(days_since - 0.1, 0)
                    progress = min(progress + 0.02, 1.0)
            elif action == 3:  # 特惠活动
                if rng.random() < 0.2:
                    pay_amount = rng.uniform(1, 10)
                    reward = pay_amount
                    payment = min(payment + pay_amount / 100, 1.0)
                    activity = min(activity + 0.2, 1.0)

            # 自然衰减
            activity *= 0.98
            days_since = min(days_since + 0.02, 1.0)
            playtime = min(playtime + 0.01, 1.0)

            is_terminal = (step == n_steps - 1) or (activity < 0.05)

            observations.append(state)
            actions.append(action)
            rewards.append(reward)
            terminals.append(is_terminal)

            if activity < 0.05:
                break

    return {
        "observations": np.array(observations),
        "actions": np.array(actions),
        "rewards": np.array(rewards),
        "terminals": np.array(terminals),
    }


def save_dataset(data: dict, path: str):
    """保存为 npz 格式"""
    np.savez(path, **data)
    print(f"Dataset saved to {path}: {len(data['observations'])} transitions")


if __name__ == "__main__":
    import os
    data = generate_synthetic_data()
    os.makedirs("data/processed", exist_ok=True)
    save_dataset(data, "data/processed/lifecycle_data.npz")
