# Stage 2 调研报告：实时竞价优化 RL 算法

> 调研日期：2026-03-14
> 项目：Block Blast 智能营销系统 - 阶段2 广告实时竞价优化

---

## 1. 连续动作空间 RL 算法深度对比

### 1.1 DDPG (Deep Deterministic Policy Gradient)

**原理**：Actor-Critic 架构，Actor 输出确定性策略 μ(s)，Critic 估计 Q(s,a)。使用 target network + replay buffer 稳定训练。

**优点**：
- 首个成功用于连续动作空间的 deep RL 算法
- 确定性策略，推理时无需采样
- 计算量相对较小

**缺点**：
- Q 值高估严重（单 Critic 偏差累积）
- 探索不足：依赖 OU 噪声或高斯噪声，容易陷入局部最优
- 对超参数极其敏感（学习率、噪声规模、target 更新频率）
- 训练不稳定，不同 seed 方差大

**适用场景**：低维动作空间、奖励信号密集的简单控制任务。

---

### 1.2 TD3 (Twin Delayed DDPG)

**原理**：DDPG 的三项改进 - Twin Critic（取 min 减少高估）、Delayed Policy Update（Actor 更新频率低于 Critic）、Target Policy Smoothing（target action 加噪声）。

**优点**：
- 有效缓解 Q 值高估问题
- 比 DDPG 稳定得多，对超参数不那么敏感
- 性能在多数 MuJoCo benchmark 上优于 DDPG

**缺点**：
- 仍使用确定性策略 + 外部噪声探索，探索效率有限
- 在多模态奖励分布下容易收敛到次优
- 噪声调参仍需经验

---

### 1.3 SAC (Soft Actor-Critic)

**原理**：最大熵框架，在最大化累积奖励的同时最大化策略熵：π* = argmax Σ E[r + α·H(π)]。Actor 输出高斯分布的均值和方差。

**关键特性**：
- **自动温度调节**：α 自动学习，无需手动调探索力度
- **随机策略**：天然包含探索，无需外部噪声
- **Twin Critic**：继承 TD3 的 Q 值高估缓解
- **Off-policy**：sample-efficient，可复用历史数据

**优点**：
- 探索最充分，对新状态空间适应快
- 训练最稳定，跨 seed 方差最小
- 超参数鲁棒性最好（自动 α）
- 在 MuJoCo、Atari、机器人控制上均表现优异

**缺点**：
- 计算量略大于 TD3（需额外训练 α 和策略方差）
- 随机策略在推理时方差略大（可用均值替代）
- 最大熵目标在极端稀疏奖励场景可能过度探索

---

### 1.4 算法对比总结

| 维度 | DDPG | TD3 | SAC |
|------|------|-----|-----|
| Q 值高估 | 严重 | 缓解（Twin） | 缓解（Twin） |
| 探索机制 | 外部噪声 | 外部噪声 | 策略熵（内生） |
| 训练稳定性 | 差 | 中 | 好 |
| 超参数敏感度 | 高 | 中 | 低（自动 α）|
| Sample Efficiency | 中 | 中 | 高 |
| 推荐指数 | ★ | ★★★ | ★★★★★ |

**推荐 SAC**：竞价场景中市场价格波动大、奖励分布多模态，SAC 的最大熵探索和自动温度调节是关键优势。

---

## 2. 广告竞价 RL 建模

### 2.1 MDP 定义

**状态空间**（8 维连续）：

| 维度 | 含义 | 范围 | 说明 |
|------|------|------|------|
| 0 | 预算剩余比例 | [0,1] | remaining_budget / daily_budget |
| 1 | 当日时段 | [0,1] | current_step / total_steps |
| 2 | 最近 N 步平均 CPI | [0,1] | 归一化到 min/max bid 范围 |
| 3 | 最近 N 步平均 CTR | [0,1] | 点击率滑动均值 |
| 4 | 市场竞争度 | [0,1] | 当前时段市场价格水平 |
| 5 | 最近 N 步安装率 | [0,1] | install / impressions |
| 6 | 已消耗预算比例 | [0,1] | spent / daily_budget |
| 7 | 时间进度 | [0,1] | step / total_steps |

**动作空间**：Box(low=0, high=1, shape=(1,))，线性映射到 [min_bid, max_bid]（如 $0.1 ~ $10.0）。

**Episode**：一天 = 96 步（每步 15 分钟）。

### 2.2 竞价机制：二价拍卖模拟

```
市场价格 ~ LogNormal(μ_t, σ_t)
  μ_t = base_μ + time_factor(t) + competition_factor
  σ_t 随时段变化（高峰时段波动更大）

如果 bid >= market_price:
  赢得竞价，扣费 = market_price（二价）
  以 CTR 概率决定是否产生安装
否则:
  未赢得竞价，无花费无安装

预算耗尽 → episode 提前结束（truncated=True）
```

### 2.3 奖励设计

```
reward = installs × estimated_LTV - cost
```

- 每步计算，鼓励高 ROI 而非单纯追量
- LTV 预估值可配置（默认 $5.0）
- 预算耗尽惩罚：隐式（无法继续竞价）

---

## 3. 业界竞价优化实践

### 3.1 学术方法

| 方法 | 核心思路 | 代表工作 |
|------|---------|---------|
| 线性规划 | 预算约束下最大化点击/安装期望 | Perlich et al. (KDD 2012) |
| PID 控制 | 用 PID 控制器调整出价使 CPI 逼近目标值 | 阿里妈妈 OCPC |
| RL 竞价 | 将竞价建模为 MDP，DQN/DDPG/SAC 学策略 | Cai et al. (KDD 2017), Jin et al. (2018) |
| Model-based RL | 学市场模型辅助策略优化 | Wu et al. (AAAI 2018) |

### 3.2 工业实践

- **阿里妈妈**：DRLB (Deep RL for Bidding)，将预算分配与出价联合优化，MDP 按时段切分
- **美团**：基于 TD3 的竞价优化，双 Critic 减少高估，线上 A/B 提升 ROI 8%
- **Google DV360**：内部使用 model-based RL + 约束优化，公开信息有限
- **Meta**：Advantage-based bidding，将 value-based bidding 扩展到动态预算约束

### 3.3 关键洞察

1. **预算约束是核心难点**：纯 RL 容易在前半天花完预算，需要约束机制
2. **市场非平稳**：不同时段竞争格局变化大，模型需要快速适应
3. **模拟器质量决定上限**：离线训练效果严重依赖模拟器对真实市场的拟合度
4. **Sim-to-Real Gap**：需要 domain randomization 或 conservative RL 缓解

---

## 参考文献

1. Haarnoja, T. et al. "Soft Actor-Critic: Off-Policy Maximum Entropy Deep RL." ICML 2018.
2. Fujimoto, S. et al. "Addressing Function Approximation Error in Actor-Critic Methods." ICML 2018. (TD3)
3. Lillicrap, T.P. et al. "Continuous control with deep reinforcement learning." ICLR 2016. (DDPG)
4. Cai, H. et al. "Real-Time Bidding by Reinforcement Learning in Display Advertising." WSDM 2017.
5. Jin, J. et al. "Real-Time Bidding with Multi-Agent RL in Display Advertising." CIKM 2018.
6. Wu, D. et al. "Budget Constrained Bidding by Model-free RL in Display Advertising." AAAI 2018.

---

*报告长度：~160行 | 状态：完成 | 下一步：架构设计*
