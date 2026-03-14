"""Stage 3: 跨渠道预算动态分配环境"""

import gymnasium
import numpy as np
from gymnasium import spaces


class ChannelSimulator:
    """模拟各渠道-地区组合的广告效果。

    边际效益递减模型: installs = efficiency * budget^alpha, alpha < 1
    """

    def __init__(self, n_channels: int, n_regions: int, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.n_combos = n_channels * n_regions
        # 基础效率: 每个渠道-地区有不同的效率
        self.base_efficiency = self.rng.uniform(0.5, 2.0, self.n_combos)
        # 边际递减系数: alpha ∈ [0.4, 0.8]
        self.alpha = self.rng.uniform(0.4, 0.8, self.n_combos)
        # 基础 CPI
        self.base_cpi = self.rng.uniform(1.0, 5.0, self.n_combos)

    def simulate_spend(self, budgets: np.ndarray) -> dict:
        """给定各渠道预算，模拟安装量和实际花费。"""
        installs = np.zeros(self.n_combos)
        costs = np.zeros(self.n_combos)
        for i in range(self.n_combos):
            if budgets[i] > 0:
                raw_installs = self.base_efficiency[i] * (budgets[i] ** self.alpha[i])
                noise = 1.0 + self.rng.normal(0, 0.05)
                installs[i] = max(0, raw_installs * noise)
                costs[i] = installs[i] * self.base_cpi[i] * (0.8 + 0.4 * self.rng.random())
                costs[i] = min(costs[i], budgets[i])
        return {"installs": installs, "costs": costs}


class BudgetAllocationEnv(gymnasium.Env):
    """跨渠道预算动态分配环境。

    智能体每步决定 12 个渠道-地区组合的预算分配比例，
    目标是在 30 天内最大化总 ROI。
    """

    metadata = {"render_modes": []}

    def __init__(self, config: dict, seed: int = 42):
        super().__init__()
        self.channels = config["channels"]
        self.regions = config["regions"]
        self.n_channels = len(self.channels)
        self.n_regions = len(self.regions)
        self.n_combos = self.n_channels * self.n_regions
        self.total_budget = config["total_budget"]
        self.max_steps = 30

        # 观测: 每个渠道的 (CPI趋势, ROI趋势, 消耗比例) + 剩余预算 + 时间进度
        obs_dim = self.n_combos * 3 + 2
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )

        # 动作: 12 个渠道的预算分配比例
        self.action_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.n_combos,), dtype=np.float32
        )

        self.simulator = ChannelSimulator(self.n_channels, self.n_regions, seed)

        # 运行时状态
        self.budget_remaining = 0.0
        self.current_step = 0
        self.history: dict[str, list] = {}
        self.total_installs = np.zeros(self.n_combos)
        self.total_spend = np.zeros(self.n_combos)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.budget_remaining = self.total_budget
        self.current_step = 0
        self.history = {
            "cpis": [np.ones(self.n_combos) * 3.0],
            "rois": [np.ones(self.n_combos) * 1.0],
            "spends": [np.zeros(self.n_combos)],
        }
        self.total_installs = np.zeros(self.n_combos)
        self.total_spend = np.zeros(self.n_combos)
        return self._get_obs(), {}

    def step(self, action):
        # 归一化为分配比例
        action = np.clip(action, 0, 1)
        action_sum = action.sum()
        if action_sum > 0:
            allocation = action / action_sum
        else:
            allocation = np.ones(self.n_combos) / self.n_combos

        # 每日预算
        daily_budget = self.budget_remaining / max(self.max_steps - self.current_step, 1)
        budgets = allocation * daily_budget

        # 模拟效果
        result = self.simulator.simulate_spend(budgets)
        installs = result["installs"]
        costs = result["costs"]

        self.total_installs += installs
        self.total_spend += costs
        self.budget_remaining -= costs.sum()
        self.budget_remaining = max(0, self.budget_remaining)

        # 更新历史
        with np.errstate(divide="ignore", invalid="ignore"):
            cpis = np.where(installs > 0, costs / installs, self.history["cpis"][-1])
            rois = np.where(costs > 0, installs * 5.0 / costs, 0)
        self.history["cpis"].append(cpis)
        self.history["rois"].append(rois)
        self.history["spends"].append(costs)

        # 奖励: 利润归一化
        reward = (installs.sum() * 5.0 - costs.sum()) / daily_budget * 10

        self.current_step += 1
        terminated = self.budget_remaining <= 0
        truncated = self.current_step >= self.max_steps

        info = {
            "daily_installs": installs.sum(),
            "daily_spend": costs.sum(),
            "total_installs": self.total_installs.sum(),
            "total_spend": self.total_spend.sum(),
            "allocation": allocation,
        }
        return self._get_obs(), reward, terminated, truncated, info

    def _get_obs(self) -> np.ndarray:
        obs = []
        last_cpi = self.history["cpis"][-1]
        last_roi = self.history["rois"][-1]
        last_spend = self.history["spends"][-1]

        for i in range(self.n_combos):
            obs.append(np.clip(last_cpi[i] / 10.0, 0, 1))
            obs.append(np.clip(last_roi[i] / 5.0, 0, 1))
            obs.append(
                np.clip(last_spend[i] / (self.total_budget / self.max_steps), 0, 1)
            )

        obs.append(self.budget_remaining / self.total_budget)
        obs.append(self.current_step / self.max_steps)

        return np.array(obs, dtype=np.float32)

    def get_combo_name(self, index: int) -> str:
        """返回渠道-地区组合名称。"""
        ch_idx = index // self.n_regions
        rg_idx = index % self.n_regions
        return f"{self.channels[ch_idx]}-{self.regions[rg_idx]}"
