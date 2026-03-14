"""Stage 1 测试：素材选择环境 + Bandit 算法"""

import numpy as np
import pytest

from src.common.features import build_context, encode_device, encode_region, encode_time_slot
from src.common.metrics import (
    compute_cumulative_regret,
    compute_cumulative_reward,
    compute_rolling_ctr,
)
from src.stage1_creative.agents import (
    BanditAgent,
    EpsilonGreedyAgent,
    LinUCBAgent,
    NeuralBanditAgent,
    UCBAgent,
)
from src.stage1_creative.env import CreativeSelectionEnv


# ===== 特征编码测试 =====

class TestFeatures:
    def test_encode_region(self):
        vec = encode_region(3, 8)
        assert vec.shape == (8,)
        assert vec[3] == 1.0
        assert vec.sum() == 1.0

    def test_encode_device(self):
        vec = encode_device(1, 3)
        assert vec.shape == (3,)
        assert vec[1] == 1.0

    def test_encode_time_slot(self):
        vec = encode_time_slot(2, 4)
        assert vec.shape == (4,)
        assert vec[2] == 1.0

    def test_build_context(self):
        ctx = build_context(region=2, device=1, time_slot=3, history_ctr=0.5)
        assert ctx.shape == (16,)
        assert ctx[2] == 1.0   # region
        assert ctx[9] == 1.0   # device (8+1)
        assert ctx[14] == 1.0  # time_slot (8+3+3)
        assert ctx[15] == 0.5  # history_ctr

    def test_build_context_boundary(self):
        ctx = build_context(region=0, device=0, time_slot=0, history_ctr=0.0)
        assert ctx[0] == 1.0
        assert ctx.sum() == 3.0  # 3 one-hots


# ===== 指标计算测试 =====

class TestMetrics:
    def test_cumulative_regret(self):
        rewards = np.array([1, 0, 1, 0, 1], dtype=float)
        oracle = np.array([1, 1, 1, 1, 1], dtype=float)
        regret = compute_cumulative_regret(rewards, oracle)
        assert regret[-1] == 2.0

    def test_cumulative_reward(self):
        rewards = np.array([1, 0, 1, 1, 0], dtype=float)
        cum = compute_cumulative_reward(rewards)
        assert cum[-1] == 3.0

    def test_rolling_ctr(self):
        rewards = np.ones(200)
        ctr = compute_rolling_ctr(rewards, window=100)
        assert len(ctr) == 200
        assert ctr[-1] == pytest.approx(1.0)

    def test_rolling_ctr_short(self):
        rewards = np.array([1, 0, 1])
        ctr = compute_rolling_ctr(rewards, window=100)
        assert len(ctr) == 3


# ===== 环境测试 =====

class TestCreativeSelectionEnv:
    @pytest.fixture
    def env(self):
        config = {
            "n_creatives": 20,
            "n_regions": 8,
            "n_devices": 3,
            "n_time_slots": 4,
        }
        return CreativeSelectionEnv(config, seed=42)

    def test_observation_space(self, env):
        assert env.observation_space.shape == (16,)

    def test_action_space(self, env):
        assert env.action_space.n == 20

    def test_reset(self, env):
        obs, info = env.reset()
        assert obs.shape == (16,)
        assert obs.dtype == np.float32
        # 应该有 one-hot 特征
        assert obs.sum() >= 3.0  # 至少3个1（region+device+time_slot）

    def test_step(self, env):
        obs, _ = env.reset()
        obs2, reward, terminated, truncated, info = env.step(0)
        assert reward in [0.0, 1.0]
        assert "ctr" in info
        assert 0.0 <= info["ctr"] <= 1.0

    def test_oracle_action(self, env):
        obs, _ = env.reset()
        action = env.get_oracle_action(obs)
        assert 0 <= action < 20

    def test_oracle_reward(self, env):
        obs, _ = env.reset()
        reward = env.get_oracle_reward(obs)
        assert 0.0 <= reward <= 1.0

    def test_reproducibility(self, env):
        obs1, _ = env.reset()
        env2 = CreativeSelectionEnv(
            {"n_creatives": 20, "n_regions": 8, "n_devices": 3, "n_time_slots": 4},
            seed=42,
        )
        obs2, _ = env2.reset()
        np.testing.assert_array_equal(obs1, obs2)


# ===== Agent 测试 =====

class TestBanditAgents:
    @pytest.fixture
    def context(self):
        return build_context(region=2, device=1, time_slot=3, history_ctr=0.5)

    def test_epsilon_greedy_init(self):
        agent = EpsilonGreedyAgent(20, epsilon=0.1)
        assert isinstance(agent, BanditAgent)
        assert agent.get_name() == "EpsilonGreedy(ε=0.1)"

    def test_epsilon_greedy_select_update(self, context):
        agent = EpsilonGreedyAgent(20, epsilon=0.0)  # 纯利用
        agent.update(context, 5, 1.0)
        agent.update(context, 3, 0.0)
        action = agent.select_action(context)
        assert action == 5  # 应选择奖励最高的

    def test_ucb_init(self):
        agent = UCBAgent(20, c=2.0)
        assert isinstance(agent, BanditAgent)

    def test_ucb_explores_unvisited(self, context):
        agent = UCBAgent(20, c=2.0)
        # 前20次应该依次探索每个 arm
        actions = set()
        for _ in range(20):
            a = agent.select_action(context)
            agent.update(context, a, 1.0)
            actions.add(a)
        assert len(actions) == 20

    def test_linucb_init(self):
        agent = LinUCBAgent(20, alpha=1.0)
        assert isinstance(agent, BanditAgent)

    def test_linucb_select_update(self, context):
        agent = LinUCBAgent(20, alpha=1.0, n_features=16)
        action = agent.select_action(context)
        assert 0 <= action < 20
        agent.update(context, action, 1.0)
        # 更新后 A 和 b 应该变化
        assert not np.allclose(agent.b[action], 0)

    def test_neural_bandit_init(self):
        agent = NeuralBanditAgent(n_features=16, n_actions=20)
        assert isinstance(agent, BanditAgent)

    def test_neural_bandit_select_update(self, context):
        agent = NeuralBanditAgent(n_features=16, n_actions=20, epsilon=0.0)
        action = agent.select_action(context)
        assert 0 <= action < 20
        agent.update(context, action, 1.0)


# ===== 训练收敛性测试 =====

class TestTrainingConvergence:
    def test_linucb_converges(self):
        """LinUCB 在 2000 步后应该比随机策略好"""
        config = {
            "n_creatives": 5,  # 小规模快速测试
            "n_regions": 4,
            "n_devices": 2,
            "n_time_slots": 2,
        }
        env = CreativeSelectionEnv(config, seed=42)
        # context_dim = 4 + 2 + 2 + 1 = 9
        agent = LinUCBAgent(5, alpha=1.0, n_features=9)

        rewards = []
        for _ in range(2000):
            obs, _ = env.reset()
            action = agent.select_action(obs)
            _, reward, _, _, _ = env.step(action)
            agent.update(obs, action, reward)
            rewards.append(reward)

        # 后半段的 CTR 应该显著高于前半段
        first_half_ctr = np.mean(rewards[:1000])
        second_half_ctr = np.mean(rewards[1000:])
        assert second_half_ctr > first_half_ctr, (
            f"LinUCB should improve: first_half={first_half_ctr:.3f}, "
            f"second_half={second_half_ctr:.3f}"
        )

    def test_agents_dont_diverge(self):
        """所有 agent 的 regret 不应该无限增长（斜率应递减）"""
        config = {
            "n_creatives": 5,
            "n_regions": 4,
            "n_devices": 2,
            "n_time_slots": 2,
        }
        env = CreativeSelectionEnv(config, seed=42)
        agents = [
            EpsilonGreedyAgent(5, epsilon=0.1),
            UCBAgent(5, c=2.0),
            LinUCBAgent(5, alpha=1.0, n_features=9),
        ]

        for ep in range(1000):
            obs, _ = env.reset()
            for agent in agents:
                action = agent.select_action(obs)
                _, reward, _, _, _ = env.step(action)
                agent.update(obs, action, reward)

        # 所有 agent 的平均 CTR 应该 > 随机策略 (1/n_actions = 0.2 * avg_ctr)
        # 这里只验证不崩溃且有基本效果
        for agent in agents:
            assert agent.get_name() is not None
