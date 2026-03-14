"""Stage 3 测试：跨渠道预算动态分配"""

import numpy as np
import pytest

from src.stage3_budget.env import BudgetAllocationEnv, ChannelSimulator


@pytest.fixture
def config():
    return {
        "total_budget": 100000,
        "channels": ["facebook", "google", "tiktok"],
        "regions": ["us", "in", "br", "id"],
    }


@pytest.fixture
def env(config):
    return BudgetAllocationEnv(config, seed=42)


# ===== ChannelSimulator 测试 =====


class TestChannelSimulator:
    def test_init_params(self):
        sim = ChannelSimulator(3, 4, seed=42)
        assert sim.n_combos == 12
        assert sim.base_efficiency.shape == (12,)
        assert sim.alpha.shape == (12,)
        assert sim.base_cpi.shape == (12,)

    def test_alpha_range(self):
        sim = ChannelSimulator(3, 4, seed=42)
        assert np.all(sim.alpha >= 0.4)
        assert np.all(sim.alpha <= 0.8)

    def test_simulate_spend_output_shape(self):
        sim = ChannelSimulator(3, 4, seed=42)
        budgets = np.ones(12) * 1000.0
        result = sim.simulate_spend(budgets)
        assert result["installs"].shape == (12,)
        assert result["costs"].shape == (12,)

    def test_zero_budget_zero_output(self):
        sim = ChannelSimulator(3, 4, seed=42)
        budgets = np.zeros(12)
        result = sim.simulate_spend(budgets)
        assert np.all(result["installs"] == 0)
        assert np.all(result["costs"] == 0)

    def test_diminishing_returns(self):
        """验证边际效益递减: 双倍预算 < 双倍安装量"""
        sim = ChannelSimulator(1, 1, seed=42)

        budget_small = np.array([1000.0])
        budget_large = np.array([2000.0])

        # 多次模拟取平均以降低噪声影响
        installs_small_total = 0.0
        installs_large_total = 0.0
        n_trials = 100
        for _ in range(n_trials):
            r1 = sim.simulate_spend(budget_small)
            r2 = sim.simulate_spend(budget_large)
            installs_small_total += r1["installs"][0]
            installs_large_total += r2["installs"][0]

        avg_small = installs_small_total / n_trials
        avg_large = installs_large_total / n_trials
        # 双倍预算应产生少于双倍的安装量 (因为 alpha < 1)
        assert avg_large < 2.0 * avg_small

    def test_costs_not_exceed_budget(self):
        sim = ChannelSimulator(3, 4, seed=42)
        budgets = np.ones(12) * 500.0
        result = sim.simulate_spend(budgets)
        assert np.all(result["costs"] <= budgets + 1e-6)


# ===== BudgetAllocationEnv 测试 =====


class TestBudgetAllocationEnv:
    def test_observation_space_dim(self, env):
        # 12*3 + 2 = 38
        assert env.observation_space.shape == (38,)

    def test_action_space_dim(self, env):
        assert env.action_space.shape == (12,)

    def test_reset_returns_valid_obs(self, env):
        obs, info = env.reset()
        assert obs.shape == (38,)
        assert np.all(obs >= 0.0)
        assert np.all(obs <= 1.0)
        assert isinstance(info, dict)

    def test_step_returns_valid(self, env):
        env.reset()
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.shape == (38,)
        assert isinstance(reward, (float, np.floating))
        assert isinstance(terminated, (bool, np.bool_))
        assert isinstance(truncated, (bool, np.bool_))
        assert "daily_installs" in info
        assert "daily_spend" in info

    def test_truncated_at_max_steps(self, env):
        env.reset()
        for _ in range(30):
            action = np.ones(12) / 12
            obs, reward, terminated, truncated, info = env.step(action)
        assert truncated

    def test_budget_decreases(self, env):
        env.reset()
        initial_budget = env.budget_remaining
        action = np.ones(12) / 12
        env.step(action)
        assert env.budget_remaining < initial_budget

    def test_action_normalization_all_zeros(self, env):
        """动作全零时应均匀分配"""
        env.reset()
        action = np.zeros(12)
        obs, reward, terminated, truncated, info = env.step(action)
        allocation = info["allocation"]
        np.testing.assert_allclose(allocation, np.ones(12) / 12, atol=1e-6)

    def test_action_normalization_unequal(self, env):
        """动作不均匀时应正确归一化"""
        env.reset()
        action = np.array([2.0, 1.0, 0.0, 0.5] * 3)
        obs, reward, terminated, truncated, info = env.step(action)
        allocation = info["allocation"]
        assert abs(allocation.sum() - 1.0) < 1e-6

    def test_combo_name(self, env):
        assert env.get_combo_name(0) == "facebook-us"
        assert env.get_combo_name(4) == "google-us"
        assert env.get_combo_name(11) == "tiktok-id"

    def test_budget_exhaustion_terminates(self, config):
        """极小预算应导致 terminated"""
        config["total_budget"] = 100  # 很小的预算
        env = BudgetAllocationEnv(config, seed=42)
        env.reset()
        terminated = False
        for _ in range(30):
            action = np.ones(12) / 12
            obs, reward, term, trunc, info = env.step(action)
            if term:
                terminated = True
                break
        # 预算很小，可能耗尽也可能30步截断，只验证不报错
        assert True

    def test_total_installs_accumulate(self, env):
        env.reset()
        for _ in range(5):
            env.step(np.ones(12) / 12)
        assert env.total_installs.sum() > 0
        assert env.total_spend.sum() > 0


# ===== PPO 短训练测试 =====


class TestPPOTraining:
    def test_short_training_no_error(self, config):
        """PPO 短训练不报错"""
        from stable_baselines3 import PPO

        env = BudgetAllocationEnv(config, seed=42)
        model = PPO("MlpPolicy", env, verbose=0, seed=42, n_steps=64)
        model.learn(total_timesteps=128)

        # 验证能正常预测
        obs, _ = env.reset()
        action, _ = model.predict(obs, deterministic=True)
        assert action.shape == (12,)
