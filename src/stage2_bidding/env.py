"""广告竞价环境：BiddingEnv + MarketSimulator"""
import gymnasium
from gymnasium import spaces
import numpy as np


class MarketSimulator:
    """模拟广告市场的价格分布"""

    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)

    def get_market_price(self, time_of_day: float, competition: float) -> float:
        """生成市场价格 ~ LogNormal, 参数随时段变化
        time_of_day: [0,1] 归一化时间
        高峰时段(0.33-0.42即8-10am, 0.75-0.92即18-22pm): mu更高
        """
        base_mu = 0.5
        # 高峰时段 mu 增加
        if 0.33 <= time_of_day <= 0.42 or 0.75 <= time_of_day <= 0.92:
            base_mu = 1.0
        elif 0.0 <= time_of_day <= 0.25:  # 凌晨低谷
            base_mu = 0.0
        mu = base_mu + competition * 0.5
        sigma = 0.5
        return float(self.rng.lognormal(mu, sigma))

    def get_ctr(self, time_of_day: float) -> float:
        """模拟 CTR, 高峰时段稍高"""
        base_ctr = 0.02  # 2% 基础 CTR
        if 0.75 <= time_of_day <= 0.92:
            base_ctr = 0.03
        return base_ctr + self.rng.uniform(-0.005, 0.005)

    def get_n_impressions(self, time_of_day: float) -> int:
        """每步可用展示数量"""
        base = 300
        if 0.75 <= time_of_day <= 0.92:
            return int(base * 1.5 + self.rng.integers(-50, 50))
        elif 0.0 <= time_of_day <= 0.25:
            return int(base * 0.5 + self.rng.integers(-30, 30))
        return int(base + self.rng.integers(-50, 50))


class BiddingEnv(gymnasium.Env):
    """广告竞价环境。Episode = 一天(96步, 每步15分钟)。"""

    def __init__(self, config: dict, seed: int = 42):
        super().__init__()
        self.daily_budget = config["daily_budget"]  # 10000
        self.min_bid = config["min_bid"]  # 0.1
        self.max_bid = config["max_bid"]  # 10.0
        self.max_steps = 96  # 24h / 15min
        self.ltv_estimate = 5.0  # 每个安装的预估 LTV

        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(8,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=0.0, high=1.0, shape=(1,), dtype=np.float32
        )

        self.market = MarketSimulator(seed)
        # 内部状态
        self.budget_remaining = self.daily_budget
        self.current_step = 0
        self.recent_costs = []  # 最近的花费记录
        self.recent_installs = []
        self.recent_wins = []
        self.total_installs = 0
        self.total_spend = 0.0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.budget_remaining = self.daily_budget
        self.current_step = 0
        self.recent_costs = []
        self.recent_installs = []
        self.recent_wins = []
        self.total_installs = 0
        self.total_spend = 0.0
        return self._get_obs(), {}

    def step(self, action):
        bid = self.min_bid + float(action[0]) * (self.max_bid - self.min_bid)
        bid = np.clip(bid, self.min_bid, self.max_bid)

        time_of_day = self.current_step / self.max_steps
        competition = 0.3 + 0.4 * np.sin(np.pi * time_of_day)

        n_impressions = self.market.get_n_impressions(time_of_day)
        step_installs = 0
        step_cost = 0.0
        step_wins = 0

        for _ in range(n_impressions):
            if self.budget_remaining <= 0:
                break
            market_price = self.market.get_market_price(time_of_day, competition)
            if bid >= market_price:  # 赢得竞价
                cost = min(market_price, self.budget_remaining)  # 二价扣费
                self.budget_remaining -= cost
                step_cost += cost
                step_wins += 1
                # 是否产生安装
                ctr = self.market.get_ctr(time_of_day)
                if self.market.rng.random() < ctr:
                    step_installs += 1

        self.total_installs += step_installs
        self.total_spend += step_cost
        self.recent_costs.append(step_cost)
        self.recent_installs.append(step_installs)
        self.recent_wins.append(step_wins)

        # 奖励: 安装价值 - 花费
        reward = step_installs * self.ltv_estimate - step_cost
        # 归一化奖励
        reward = reward / self.daily_budget * 100

        self.current_step += 1
        terminated = self.budget_remaining <= 0
        truncated = self.current_step >= self.max_steps

        info = {
            "installs": step_installs,
            "cost": step_cost,
            "wins": step_wins,
            "n_impressions": n_impressions,
            "total_installs": self.total_installs,
            "total_spend": self.total_spend,
            "bid": bid,
        }

        return self._get_obs(), reward, terminated, truncated, info

    def _get_obs(self):
        time_progress = self.current_step / self.max_steps
        budget_ratio = self.budget_remaining / self.daily_budget

        window = 10
        recent_c = self.recent_costs[-window:] if self.recent_costs else [0]
        recent_i = self.recent_installs[-window:] if self.recent_installs else [0]
        recent_w = self.recent_wins[-window:] if self.recent_wins else [0]

        avg_cost = (
            np.mean(recent_c) / (self.daily_budget / self.max_steps)
            if sum(recent_c) > 0
            else 0
        )
        avg_cpi = (np.sum(recent_c) / max(np.sum(recent_i), 1)) / self.max_bid
        avg_ctr = (
            np.mean(recent_i) / max(np.mean(recent_w), 1)
            if sum(recent_w) > 0
            else 0
        )
        competition = 0.3 + 0.4 * np.sin(np.pi * time_progress)
        install_rate = np.mean(recent_i) / 10.0
        spend_rate = np.clip(avg_cost, 0, 1)
        win_rate = np.mean(recent_w) / 300.0 if sum(recent_w) > 0 else 0

        obs = np.array(
            [
                np.clip(budget_ratio, 0, 1),
                time_progress,
                np.clip(avg_cpi, 0, 1),
                np.clip(avg_ctr, 0, 1),
                np.clip(competition, 0, 1),
                np.clip(install_rate, 0, 1),
                np.clip(spend_rate, 0, 1),
                np.clip(win_rate, 0, 1),
            ],
            dtype=np.float32,
        )

        return obs
