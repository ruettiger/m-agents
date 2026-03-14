# Stage 2 架构设计：广告实时竞价优化（SAC）

> 设计日期：2026-03-14
> 基于调研报告：artifacts/research/stage2_bidding_survey.md

---

## 1. 组件架构图

```
configs/default.yaml
       │
       ▼
┌─────────────┐    ┌──────────────────┐    ┌─────────────────┐
│  train.py   │───▶│ BiddingEnv       │◄───│ AuctionSimulator│
│  训练入口    │    │ (gymnasium.Env)  │    │ (市场价格模拟)   │
└──────┬──────┘    └────────┬─────────┘    └─────────────────┘
       │                    │
       │  SB3 SAC           │ obs, reward
       │                    │
       ▼                    ▼
┌─────────────────────────────┐    ┌──────────────────┐
│  Stable-Baselines3 SAC      │    │  baselines.py    │
│  (自动温度调节 + Twin Critic)│    │  固定/规则出价    │
└──────────┬──────────────────┘    └────────┬─────────┘
           │                                │
           ▼                                ▼
┌─────────────────────────────┐    ┌──────────────────┐
│  evaluate.py                │◄───│  metrics 对比    │
│  RL vs 固定 vs 规则         │    └──────────────────┘
└──────────┬──────────────────┘
           ▼
┌─────────────────────────────┐
│  visualize.py               │───▶ artifacts/results/stage2/
│  出价曲线 + ROI 对比        │
└─────────────────────────────┘
```

---

## 2. 环境设计 — `src/stage2_bidding/env.py`

### 2.1 BiddingEnv(gymnasium.Env)

```python
class BiddingEnv(gymnasium.Env):
    """广告竞价环境。Episode = 一天(96步, 每步15分钟)。"""

    def __init__(self, config: dict):
        self.daily_budget = config["daily_budget"]        # 1000.0 USD
        self.min_bid = config["min_bid"]                  # 0.1 USD
        self.max_bid = config["max_bid"]                  # 10.0 USD
        self.n_steps = config["steps_per_episode"]        # 96
        self.estimated_ltv = config["estimated_ltv"]      # 5.0 USD
        self.window_size = config["window_size"]          # 10

        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(8,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=0.0, high=1.0, shape=(1,), dtype=np.float32
        )
        self.auction = AuctionSimulator(config)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.remaining_budget = self.daily_budget
        self.current_step = 0
        self.history = {"cpi": [], "ctr": [], "installs": []}
        self.auction.reset(seed=seed)
        return self._get_obs(), {}

    def step(self, action):
        bid = self.min_bid + action[0] * (self.max_bid - self.min_bid)
        market_price = self.auction.sample_market_price(
            self.current_step, self.n_steps
        )
        installs, cost = 0, 0.0

        if bid >= market_price and self.remaining_budget >= market_price:
            cost = market_price  # 二价拍卖
            self.remaining_budget -= cost
            ctr = self.auction.sample_ctr(self.current_step, self.n_steps)
            if self.np_random.random() < ctr:
                installs = 1

        self._update_history(installs, cost)
        self.current_step += 1

        reward = installs * self.estimated_ltv - cost
        terminated = self.current_step >= self.n_steps
        truncated = self.remaining_budget <= self.min_bid
        return self._get_obs(), reward, terminated, truncated, {
            "installs": installs, "cost": cost, "bid": bid,
            "market_price": market_price,
        }

    def _get_obs(self):
        return np.array([
            self.remaining_budget / self.daily_budget,          # 预算剩余比例
            self.current_step / self.n_steps,                   # 当日时段
            self._window_mean("cpi"),                           # 近N步平均CPI
            self._window_mean("ctr"),                           # 近N步平均CTR
            self.auction.competition_level(                     # 市场竞争度
                self.current_step, self.n_steps),
            self._window_mean("installs"),                      # 近N步安装率
            1.0 - self.remaining_budget / self.daily_budget,    # 已消耗预算比例
            self.current_step / self.n_steps,                   # 时间进度
        ], dtype=np.float32)
```

### 2.2 AuctionSimulator

```python
class AuctionSimulator:
    """二价拍卖市场模拟器。"""

    def sample_market_price(self, step, total_steps):
        """LogNormal(μ_t, σ_t)，μ/σ 随时段和竞争度变化。"""
        progress = step / total_steps
        hour = (progress * 24) % 24
        peak_factor = self._peak_multiplier(hour)
        mu = self.base_mu + peak_factor * 0.3
        sigma = self.base_sigma + peak_factor * 0.1
        return np.random.lognormal(mu, sigma)

    def sample_ctr(self, step, total_steps):
        """CTR 随时段变化，休闲游戏晚间 CTR 更高。"""
        hour = (step / total_steps * 24) % 24
        base_ctr = 0.02 + 0.01 * np.sin(2 * np.pi * (hour - 14) / 24)
        return np.clip(base_ctr + np.random.normal(0, 0.005), 0.005, 0.1)

    def competition_level(self, step, total_steps):
        """归一化竞争度 [0,1]。"""
        hour = (step / total_steps * 24) % 24
        return np.clip(self._peak_multiplier(hour), 0, 1)
```

**设计要点**：
- 市场价格 LogNormal 分布，具有时段周期性和随机波动
- CTR 随时段变化（模拟真实休闲游戏用户行为）
- 预算耗尽触发 truncated，RL 需学会节制
- 奖励 = installs × LTV - cost，直接优化 ROI

---

## 3. 基线策略 — `src/stage2_bidding/baselines.py`

```python
class FixedBidPolicy:
    """固定出价 $2.0。"""
    def predict(self, obs): return np.array([2.0])

class RuleBasedPolicy:
    """规则出价：预算充足出高价，不足出低价。"""
    def predict(self, obs):
        budget_ratio = obs[0]
        time_progress = obs[1]
        if budget_ratio > time_progress:  # 花得比时间慢
            return np.array([3.0])        # 加价
        else:
            return np.array([1.0])        # 减价
```

---

## 4. 训练流程 — `src/stage2_bidding/train.py`

```
1. 加载 configs/default.yaml → stage2_bidding 配置
2. 创建 BiddingEnv(config)
3. 初始化 SB3 SAC:
   - policy: "MlpPolicy"
   - learning_rate: 3e-4
   - buffer_size: 100000
   - batch_size: 256
   - ent_coef: "auto"  (自动温度调节)
   - gamma: 0.99
4. 训练 total_timesteps = 100000
5. 每 10000 步调用 evaluate_policy()，记录指标
6. 保存模型 → artifacts/results/stage2/sac_model.zip
```

---

## 5. 评估模块 — `src/stage2_bidding/evaluate.py`

```python
def evaluate_all(env, sac_model, n_episodes=50):
    """对比三种策略在相同随机种子下的表现。"""
    policies = {
        "SAC": sac_model,
        "Fixed ($2.0)": FixedBidPolicy(),
        "Rule-based": RuleBasedPolicy(),
    }
    # 每个策略跑 n_episodes 个 episode，收集指标
```

**评估指标**：

| 指标 | 计算方式 |
|------|---------|
| 总安装量 | Σ installs |
| 总花费 | Σ cost |
| CPI | total_cost / total_installs |
| ROI | (total_installs × LTV - total_cost) / total_cost |
| 预算利用率 | total_cost / daily_budget |
| 日均安装 | total_installs / n_episodes |

---

## 6. 可视化 — `src/stage2_bidding/visualize.py`

| 图表 | 文件 | 内容 |
|------|------|------|
| 出价策略曲线 | `bidding_by_hour.png` | 三种策略出价随时段变化（x=小时, y=出价） |
| ROI 对比柱状图 | `roi_comparison.png` | 三种策略 ROI 柱状图 + 误差棒 |
| 预算消耗曲线 | `budget_consumption.png` | 预算随时间消耗的轨迹 |
| 训练收敛曲线 | `training_reward.png` | SAC 训练过程 episode reward |

---

## 7. 文件结构

```
m-agents/
├── configs/default.yaml                # 增加 stage2_bidding 配置段
├── src/
│   └── stage2_bidding/
│       ├── __init__.py                 # 已存在
│       ├── env.py                      # BiddingEnv + AuctionSimulator
│       ├── baselines.py                # FixedBid + RuleBased
│       ├── train.py                    # SAC 训练入口
│       ├── evaluate.py                 # 多策略对比评估
│       └── visualize.py                # 图表生成
├── artifacts/results/stage2/           # 输出目录
└── tests/test_stage2.py                # 单元测试
```

---

## 8. 关键设计决策

| 决策 | 选择 | 理由 |
|------|------|------|
| RL 算法 | SAC | 最大熵探索 + 自动温度，竞价场景最稳定 |
| 观测空间 | 8维 Box | 涵盖预算、时段、历史指标、竞争度 |
| 动作空间 | Box(1,) [0,1] | 映射到 [min_bid, max_bid]，连续出价 |
| Episode 长度 | 96 步 | 一天 / 15分钟 = 96，粒度适中 |
| 竞价机制 | 二价拍卖 | 业界主流，激励真实出价 |
| 市场模型 | LogNormal + 时段因子 | 模拟真实市场价格分布和周期性 |
| 奖励函数 | installs×LTV - cost | 直接优化 ROI，非单纯最大化安装 |
| 框架 | Stable-Baselines3 | 成熟可靠，SAC 实现经过充分验证 |

---

## 9. 配置参数映射

```yaml
# configs/default.yaml → stage2_bidding
daily_budget: 1000.0       → env 初始预算
min_bid: 0.1               → 动作下界
max_bid: 10.0              → 动作上界
steps_per_episode: 96      → 一天96步
estimated_ltv: 5.0         → 奖励计算
window_size: 10            → 历史指标滑动窗口
total_timesteps: 100000    → SAC 训练步数
eval_interval: 10000       → 评估间隔
n_eval_episodes: 50        → 评估 episode 数
```

---

*设计长度：~195行 | 状态：完成 | 下一步：Dev 实现*
