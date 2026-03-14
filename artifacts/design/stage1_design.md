# Stage 1 架构设计：广告素材智能选择（Contextual Bandit）

> 设计日期：2026-03-14
> 基于调研报告：artifacts/research/stage1_bandit_algorithms.md

---

## 1. 组件架构图

```
configs/default.yaml
       │
       ▼
┌─────────────┐    ┌──────────────────┐    ┌─────────────────┐
│  train.py   │───▶│ CreativeEnv      │◄───│  CTRSimulator   │
│  训练入口    │    │ (gymnasium.Env)  │    │  (隐藏真值模型)  │
└──────┬──────┘    └────────┬─────────┘    └─────────────────┘
       │                    │
       │  select_action()   │ obs, reward
       │  update()          │
       ▼                    ▼
┌─────────────────────────────┐    ┌──────────────────┐
│  BanditAgent (ABC)          │    │  features.py     │
│  ├─ EpsilonGreedyAgent      │    │  特征编码工具     │
│  ├─ UCBAgent                │    └──────────────────┘
│  ├─ LinUCBAgent             │
│  └─ NeuralBanditAgent       │    ┌──────────────────┐
└──────────┬──────────────────┘    │  metrics.py      │
           │                       │  regret/CTR 计算  │
           ▼                       └────────┬─────────┘
┌─────────────────────────────┐             │
│  analysis.py                │◄────────────┘
│  训练后分析 + 可视化         │───▶ visualize.py
└─────────────────────────────┘
```

---

## 2. 环境设计 — `src/stage1_creative/env.py`

### 2.1 CreativeEnv(gymnasium.Env)

```python
class CreativeEnv(gymnasium.Env):
    """广告素材选择环境。每个 step = 一次广告展示机会。"""
    metadata = {"render_modes": ["human"]}

    def __init__(self, config: dict, seed: int = 42):
        self.n_creatives = config["n_creatives"]      # 20
        self.n_regions = config["n_regions"]            # 8
        self.n_devices = config["n_devices"]            # 3
        self.n_time_slots = config["n_time_slots"]      # 4
        self.context_dim = self.n_regions + self.n_devices + self.n_time_slots + 1  # 16

        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.context_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(self.n_creatives)
        self.simulator = CTRSimulator(self.context_dim, self.n_creatives, seed)

    def reset(self, seed=None, options=None) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self._context = self._sample_context()
        self._oracle_reward = self.simulator.oracle_reward(self._context)
        return self._context, {"oracle_reward": self._oracle_reward}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        reward = self.simulator.sample_reward(self._context, action)
        ctr = self.simulator.ctr(self._context, action)
        info = {"regret": self._oracle_reward - ctr, "ctr": ctr}
        return self._context, reward, True, False, info  # terminated=True: 单步 episode

    def _sample_context(self) -> np.ndarray:
        ctx = np.zeros(self.context_dim, dtype=np.float32)
        r = self.np_random.integers(0, self.n_regions)
        d = self.np_random.integers(0, self.n_devices)
        t = self.np_random.integers(0, self.n_time_slots)
        ctx[r] = 1.0
        ctx[self.n_regions + d] = 1.0
        ctx[self.n_regions + self.n_devices + t] = 1.0
        ctx[-1] = self.np_random.uniform(0.0, 0.3)  # 历史 CTR
        return ctx
```

### 2.2 CTRSimulator

```python
class CTRSimulator:
    """隐藏权重矩阵模拟真实 CTR 分布。"""

    def __init__(self, n_features: int, n_creatives: int, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.weights = rng.standard_normal((n_features, n_creatives)) * 0.5
        self.bias = rng.standard_normal(n_creatives) * 0.3

    def ctr(self, context: np.ndarray, action: int) -> float:
        logit = context @ self.weights[:, action] + self.bias[action]
        return 1.0 / (1.0 + np.exp(-logit))

    def sample_reward(self, context: np.ndarray, action: int) -> float:
        """Bernoulli(CTR) 采样: 点击=1, 未点击=0。"""
        return float(np.random.random() < self.ctr(context, action))

    def oracle_reward(self, context: np.ndarray) -> float:
        ctrs = [self.ctr(context, a) for a in range(self.weights.shape[1])]
        return max(ctrs)
```

**设计要点**：
- CTR = sigmoid(xᵀw + b)，不同素材在不同用户群有不同真值
- 奖励为 Bernoulli 采样，符合真实 CTR 场景
- `terminated=True`：单步 episode（Bandit 设定，每次决策独立）
- oracle 仅用于离线 regret 计算，不暴露给 agent

---

## 3. Agent 接口 — `src/stage1_creative/agents.py`

### 3.1 基类

```python
class BanditAgent(ABC):
    @abstractmethod
    def select_action(self, context: np.ndarray) -> int: ...
    @abstractmethod
    def update(self, context: np.ndarray, action: int, reward: float) -> None: ...
    @abstractmethod
    def get_name(self) -> str: ...
```

### 3.2 四个实现

| 类名 | 核心数据结构 | 关键参数 | 复杂度 |
|------|------------|---------|--------|
| `EpsilonGreedyAgent` | Q 值表 `(K,)` + 计数表 | `epsilon=0.1` | O(K) |
| `UCBAgent` | 均值表 + 计数表 | `c=2.0` | O(K) |
| `LinUCBAgent` | `A[K,d,d]` + `b[K,d]` | `alpha=1.0` | O(Kd²) |
| `NeuralBanditAgent` | Ensemble MLP × M | `n_ensemble=5, lr=1e-3` | O(Md·H) |

**EpsilonGreedyAgent**：维护每个 action 的增量均值奖励。不使用 context。

**UCBAgent**：`score = mean[a] + c * sqrt(ln(t) / count[a])`。不使用 context。

**LinUCBAgent**：
- 每个 arm: `A_a = I_d`, `b_a = 0`
- θ̂_a = A_a⁻¹ b_a
- UCB_a = xᵀθ̂_a + α√(xᵀA_a⁻¹x)
- 更新: `A_a += xxᵀ`, `b_a += r·x`

**NeuralBanditAgent**：
- Ensemble of M 个 MLP: `input(16) → 64 → ReLU → 64 → ReLU → 1`
- 每个网络输入 `concat(context, action_onehot)`
- 选择: `argmax(mean_pred + beta * std_pred)` 跨 ensemble
- 更新: replay buffer (size=10000) + mini-batch SGD，每 32 步更新一次

---

## 4. 训练流程 — `src/stage1_creative/train.py`

```
1. 加载 configs/default.yaml
2. 创建 CreativeEnv(config, seed)
3. 实例化 4 个 BanditAgent
4. 循环 episodes (10000) 次:
   a. obs, info = env.reset()
   b. 对每个 agent:
      - action = agent.select_action(obs)
      - _, reward, _, _, step_info = env.step(action)
      - agent.update(obs, action, reward)
      - tracker.record(reward, oracle_reward=info["oracle_reward"])
   c. 每 eval_interval (500) 步打印进度
5. save_results() → artifacts/results/stage1/
6. plot_regret_curves() + plot_ctr_trends()
7. analyze_selection_patterns()
```

**关键**：4 个 agent 共享同一 env 实例的 reset() 上下文序列，确保公平对比。每轮先 reset 一次获取 context，然后每个 agent 各自 select_action + step。

---

## 5. 分析模块 — `src/stage1_creative/analysis.py`

```python
def analyze_selection_patterns(env, agents, n_samples=1000):
    """对每个 region 生成多个 context，统计各 agent 的选择分布。"""

def compute_oracle_policy(env, n_samples=1000):
    """蒙特卡洛估算每个 region 的最优素材映射。"""
```

### 输出图表

| 图表 | 文件 | 内容 |
|------|------|------|
| Regret 对比曲线 | `regret_curves.png` | 4 条累积 regret 曲线 |
| CTR 趋势 | `ctr_trends.png` | 滑动窗口平均 CTR |
| 选择热力图 | `selection_heatmap.png` | region × creative 选择频率 |
| Oracle 对比 | `oracle_comparison.png` | 各 region 最优 vs 实际选择 |

---

## 6. 共享模块

### `src/common/features.py`

```python
def encode_region(region_id: int, n_regions: int = 8) -> np.ndarray: ...
def encode_device(device_id: int, n_devices: int = 3) -> np.ndarray: ...
def encode_time_slot(slot_id: int, n_slots: int = 4) -> np.ndarray: ...
def build_context(region_id, device_id, slot_id, hist_ctr) -> np.ndarray: ...
```

### `src/common/metrics.py`

```python
class MetricsTracker:
    def record(self, reward: float, regret: float) -> None: ...
    def cumulative_regret(self) -> np.ndarray: ...
    def average_reward(self, window: int = 100) -> np.ndarray: ...
    def total_reward(self) -> float: ...
```

### `src/common/visualize.py`

```python
def plot_regret_curves(results: dict[str, MetricsTracker], save_path: str): ...
def plot_ctr_trends(results: dict[str, MetricsTracker], save_path: str): ...
def plot_selection_heatmap(counts: np.ndarray, regions, creatives, save_path): ...
```

---

## 7. 文件结构

```
m-agents/
├── configs/default.yaml                # 全局配置（已就绪）
├── src/
│   ├── common/
│   │   ├── features.py                 # 特征编码
│   │   ├── metrics.py                  # MetricsTracker
│   │   └── visualize.py                # 绘图工具
│   └── stage1_creative/
│       ├── env.py                      # CreativeEnv + CTRSimulator
│       ├── agents.py                   # BanditAgent ABC + 4 实现
│       ├── train.py                    # 训练入口
│       └── analysis.py                 # 训练后分析
├── artifacts/results/stage1/           # 输出图表
└── tests/test_stage1.py                # 单元测试
```

---

## 8. 关键设计决策

| 决策 | 选择 | 理由 |
|------|------|------|
| 观测空间 | 16维 Box | 地区(8)+设备(3)+时段(4)+历史CTR(1)，维度适中 |
| 动作空间 | Discrete(20) | 20个素材候选，匹配配置 |
| CTR 模型 | sigmoid(xᵀw+b) | 模拟真实非线性 CTR，可控可复现 |
| 奖励 | Bernoulli(CTR) | 0/1 点击事件，真实场景 |
| 单步 episode | terminated=True | Bandit：每次决策独立 |
| Neural Bandit | Ensemble MLP | 工程友好，不确定性估计可靠 |
| 公平对比 | 共享 context 序列 | 4 agent 看到相同用户序列 |

---

## 9. 配置参数映射

```yaml
# configs/default.yaml → stage1_creative
n_creatives: 20       → action_space, agent 初始化
n_regions: 8          → context 维度
n_devices: 3          → context 维度
n_time_slots: 4       → context 维度
episodes: 10000       → 训练循环次数
eval_interval: 500    → 日志输出间隔
epsilon: 0.1          → EpsilonGreedyAgent
ucb_c: 2.0            → UCBAgent
linucb_alpha: 1.0     → LinUCBAgent
```
