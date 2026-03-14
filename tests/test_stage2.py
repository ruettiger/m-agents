"""Stage 2 竞价优化模块测试"""
import numpy as np
import pytest

from src.stage2_bidding.env import BiddingEnv, MarketSimulator
from src.stage2_bidding.evaluate import FixedBidder, PacingBidder, evaluate_policy


@pytest.fixture
def config():
    return {
        "daily_budget": 10000,
        "min_bid": 0.1,
        "max_bid": 10.0,
    }


@pytest.fixture
def env(config):
    return BiddingEnv(config, seed=42)


# --- MarketSimulator 测试 ---


class TestMarketSimulator:
    def test_market_price_positive(self):
        sim = MarketSimulator(seed=42)
        price = sim.get_market_price(0.5, 0.5)
        assert price > 0

    def test_ctr_range(self):
        sim = MarketSimulator(seed=42)
        for tod in [0.0, 0.25, 0.5, 0.75, 0.9]:
            ctr = sim.get_ctr(tod)
            assert 0 <= ctr <= 0.1, f"CTR {ctr} out of range at time {tod}"

    def test_n_impressions_positive(self):
        sim = MarketSimulator(seed=42)
        for tod in [0.0, 0.1, 0.5, 0.8, 0.95]:
            n = sim.get_n_impressions(tod)
            assert n > 0, f"n_impressions={n} at time {tod}"


# --- BiddingEnv 基础接口测试 ---


class TestBiddingEnvInterface:
    def test_observation_space_shape(self, env):
        assert env.observation_space.shape == (8,)

    def test_action_space_shape(self, env):
        assert env.action_space.shape == (1,)

    def test_reset_returns_correct_shape(self, env):
        obs, info = env.reset()
        assert obs.shape == (8,)
        assert isinstance(info, dict)

    def test_obs_in_bounds(self, env):
        obs, _ = env.reset()
        assert np.all(obs >= 0.0)
        assert np.all(obs <= 1.0)

    def test_step_returns_correct_format(self, env):
        env.reset()
        action = np.array([0.5], dtype=np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.shape == (8,)
        assert isinstance(reward, float)
        assert isinstance(terminated, (bool, np.bool_))
        assert isinstance(truncated, (bool, np.bool_))
        assert "installs" in info
        assert "cost" in info
        assert "bid" in info

    def test_obs_stays_in_bounds_after_steps(self, env):
        env.reset()
        for _ in range(10):
            action = np.array([np.random.rand()], dtype=np.float32)
            obs, _, term, trunc, _ = env.step(action)
            assert np.all(obs >= 0.0), f"obs below 0: {obs}"
            assert np.all(obs <= 1.0), f"obs above 1: {obs}"
            if term or trunc:
                break


# --- 终止条件测试 ---


class TestTermination:
    def test_truncated_at_max_steps(self, env):
        """96步后应触发 truncated"""
        env.reset()
        # 用很低的出价避免赢得竞价，确保预算不耗尽
        action = np.array([0.0], dtype=np.float32)
        for i in range(96):
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated:
                break
        # 要么预算耗尽（terminated），要么到96步（truncated）
        assert terminated or truncated

    def test_terminated_on_budget_exhaustion(self, config):
        """高出价 + 小预算应触发 terminated"""
        small_budget_config = config.copy()
        small_budget_config["daily_budget"] = 100  # 很小的预算
        env = BiddingEnv(small_budget_config, seed=42)
        env.reset()
        action = np.array([1.0], dtype=np.float32)  # 最高出价
        terminated = False
        for _ in range(96):
            _, _, terminated, truncated, _ = env.step(action)
            if terminated:
                break
        assert terminated, "Budget should be exhausted with max bid and small budget"


# --- 奖励合理性测试 ---


class TestReward:
    def test_reward_is_finite(self, env):
        env.reset()
        action = np.array([0.5], dtype=np.float32)
        _, reward, _, _, _ = env.step(action)
        assert np.isfinite(reward)

    def test_zero_bid_low_cost(self, env):
        """最低出价应花费很少"""
        env.reset()
        action = np.array([0.0], dtype=np.float32)  # min_bid
        total_cost = 0.0
        for _ in range(10):
            _, _, term, trunc, info = env.step(action)
            total_cost += info["cost"]
            if term or trunc:
                break
        # 最低出价赢得竞价概率低，花费应该较少
        assert total_cost < env.daily_budget * 0.5


# --- 基线策略测试 ---


class TestBaselines:
    def test_fixed_bidder_constant_action(self, config):
        bidder = FixedBidder(2.0, config["min_bid"], config["max_bid"])
        obs = np.zeros(8, dtype=np.float32)
        action, _ = bidder.predict(obs)
        expected = (2.0 - 0.1) / (10.0 - 0.1)
        assert abs(action[0] - expected) < 1e-5

    def test_pacing_bidder_adjusts(self, config):
        bidder = PacingBidder(2.0, config["min_bid"], config["max_bid"])
        # 预算充足 + 时间剩余多 → 正常出价
        obs_normal = np.array([0.8, 0.2, 0, 0, 0, 0, 0, 0], dtype=np.float32)
        action_normal, _ = bidder.predict(obs_normal)
        # 预算少 + 时间剩余少 → 不同出价
        obs_low = np.array([0.1, 0.9, 0, 0, 0, 0, 0, 0], dtype=np.float32)
        action_low, _ = bidder.predict(obs_low)
        # 应该产生不同的出价
        assert action_normal[0] != action_low[0]

    def test_fixed_bidder_runs_episode(self, env):
        bidder = FixedBidder(2.0, env.min_bid, env.max_bid)
        results = evaluate_policy(env, bidder, n_episodes=2)
        assert results["installs"][0] >= 0
        assert results["spend"][0] >= 0
        assert results["cpi"][0] > 0

    def test_pacing_bidder_runs_episode(self, env):
        bidder = PacingBidder(2.0, env.min_bid, env.max_bid)
        results = evaluate_policy(env, bidder, n_episodes=2)
        assert results["installs"][0] >= 0
        assert results["spend"][0] >= 0


# --- SAC 短训练冒烟测试 ---


class TestSACSmoke:
    def test_sac_short_train(self, config):
        """SAC 短训练不报错"""
        from stable_baselines3 import SAC

        env = BiddingEnv(config, seed=42)
        model = SAC(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            batch_size=64,
            buffer_size=1000,
            learning_starts=100,
            verbose=0,
            seed=42,
        )
        model.learn(total_timesteps=500)
        # 用训练后的模型跑一个 episode
        obs, _ = env.reset()
        done = False
        steps = 0
        while not done and steps < 96:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, _ = env.step(action)
            done = term or trunc
            steps += 1
        assert steps > 0
