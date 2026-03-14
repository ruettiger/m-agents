# 阶段3：跨渠道预算动态分配 - 设计文档

## 业务问题

总预算 $100,000，分配到 3 渠道 × 4 地区 = 12 个组合，模拟 30 天投放。
目标：最大化总安装量的 ROI，考虑各渠道的边际效益递减。

## 环境定义

### 状态空间 (38 维)
```
obs = [cpi_1, roi_1, spend_ratio_1, ..., cpi_12, roi_12, spend_ratio_12,
       budget_remaining_ratio, time_progress]
```
- CPI 归一化: cpi / 10.0, clip to [0, 1]
- ROI 归一化: roi / 5.0, clip to [0, 1]
- 消耗比例: daily_spend / (total_budget / max_steps), clip to [0, 1]

### 动作空间 (12 维连续)
```
action ∈ [0, 1]^12 → softmax 归一化 → 分配比例
daily_budget = remaining / remaining_steps
budgets_i = allocation_i × daily_budget
```

### 渠道模拟器 (ChannelSimulator)
```
installs_i = efficiency_i × budget_i^α_i × (1 + noise)
cost_i = min(budget_i, installs_i × cpi_i × random_factor)
```
参数范围：
- efficiency ∈ [0.5, 2.0]
- α ∈ [0.4, 0.8]（边际递减系数）
- base_cpi ∈ [1.0, 5.0]

### 奖励函数
```
reward = (daily_installs × LTV - daily_costs) / daily_budget × 10
LTV = $5.0
```

### 终止条件
- terminated: 预算耗尽
- truncated: 达到 30 步

## 文件结构

```
src/stage3_budget/
├── __init__.py          # (已存在)
├── env.py               # 环境 + 渠道模拟器
├── train.py             # PPO 训练脚本
├── dashboard.py         # 控制台 dashboard
└── simulator.py         # 独立模拟器对比

artifacts/
├── research/stage3_budget_allocation.md  # 调研文档
├── design/stage3_design.md               # 本文档
└── stage3_models/                        # 训练模型保存

tests/
└── test_stage3.py       # 测试用例
```

## 训练配置

从 `configs/default.yaml` 读取：
- total_budget: 100000
- channels: ["facebook", "google", "tiktok"]
- regions: ["us", "in", "br", "id"]
- total_timesteps: 200000
- algorithm: "PPO"

## 评估指标

1. **总安装量**: 30 天累计安装
2. **平均 CPI**: 总花费 / 总安装
3. **ROI**: 总安装 × LTV / 总花费
4. **预算利用率**: 总花费 / 总预算
5. **分配均匀度**: 对比均匀分配 vs RL 分配

## 对比基线

- 均匀分配: 每个渠道-地区 1/12 预算
- 效率优先: 按 efficiency/cpi 比例分配
- PPO 学习: RL 策略
