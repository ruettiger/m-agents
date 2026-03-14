# Stage 4 调研：离线强化学习在用户留存中的应用

## 1. 业务场景

用户生命周期管理的核心问题：在正确的时间用正确的方式干预用户，防止流失、促进回流、提升 LTV。

传统方案（规则 / 监督学习）的局限：
- 规则系统无法适应用户行为变化
- 监督学习只模仿历史策略，不能超越历史最优
- 需要长期累积奖励最大化，而非单步预测

## 2. 为什么选择离线 RL

在线 RL 需要真实用户交互，代价高且风险大（错误干预 → 用户流失不可逆）。
离线 RL 从历史日志学习策略，无需在线探索：
- **数据来源**: 历史运营日志（推送/奖励/活动记录 + 用户行为反馈）
- **零风险训练**: 不与真实用户交互
- **策略评估**: 通过 OPE (Off-Policy Evaluation) 预估策略效果

## 3. 算法选择

### CQL (Conservative Q-Learning)
- 核心思想: 对未见过的 (s,a) 对施加惩罚，防止 Q 值高估
- 优点: 实现简单、稳定性好、d3rlpy 原生支持
- 适用: 离散动作空间（干预类型有限）

### BCQ (Batch-Constrained Q-Learning)
- 核心思想: 只从数据支持的动作中选择
- 优点: 约束更强，防止 OOD 动作
- 适用: 连续动作空间

### 本项目选择: CQL
- 动作空间离散（4种干预方式）
- d3rlpy DiscreteCQL 开箱即用
- 保守估计更适合用户运营场景（宁可少干预，不可过度打扰）

## 4. 状态/动作/奖励设计

| 组件 | 设计 |
|------|------|
| 状态 (6D) | 活跃度、登录间隔、游戏时长、付费历史、游戏进度、流失风险 |
| 动作 (4) | 不干预 / 推送通知 / 奖励道具 / 特惠活动 |
| 奖励 | 回流 +1, 付费 +金额, 流失 -10 |

## 5. 工具链

- **d3rlpy v2.8**: 离线 RL 库，支持 CQL/BCQ/IQL 等
- **数据格式**: MDPDataset (observations, actions, rewards, terminals)
- **训练**: DiscreteCQLConfig → fit → save
- **部署**: FastAPI 加载模型，实时推理

## 6. 参考

- Kumar et al. "Conservative Q-Learning for Offline RL" (NeurIPS 2020)
- Fujimoto et al. "Off-Policy Deep RL without Exploration" (ICML 2019)
- d3rlpy 文档: https://d3rlpy.readthedocs.io/
