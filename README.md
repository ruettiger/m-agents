# Block Blast 智能营销系统

基于强化学习的移动游戏广告营销优化系统，覆盖从用户获取到留存的完整链路。

针对 Block Blast（DAU 4000 万休闲消除游戏，纯广告变现）场景，实现四大营销环节的 RL 优化：素材选择、实时竞价、预算分配、用户留存。

## 系统架构

```
用户获取链路:

  素材选择          实时竞价          预算分配         用户留存
  (Stage 1)        (Stage 2)        (Stage 3)        (Stage 4)
  ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐
  │ LinUCB   │    │   SAC    │    │   PPO    │    │   CQL    │
  │ Bandit   │───▶│ 连续出价  │───▶│ 12维分配  │───▶│ 离线 RL  │
  │ 20个素材  │    │ 二价拍卖  │    │ 边际递减  │    │ 4种干预  │
  └──────────┘    └──────────┘    └──────────┘    └──────────┘
       │               │               │               │
       ▼               ▼               ▼               ▼
  POST /creative  POST /bidding   POST /budget    POST /lifecycle
  /recommend      /recommend      /allocate       /recommend
```

## 四个阶段

### Stage 1：广告素材智能选择（Contextual Bandit）

为不同用户群（地区×设备×时段）选择最优广告素材，最大化点击率。

| 项目 | 说明 |
|------|------|
| 算法 | ε-Greedy、UCB、LinUCB、Neural Bandit |
| 状态 | 16 维（地区 8 + 设备 3 + 时段 4 + 历史 CTR 1） |
| 动作 | 从 20 个素材中选择 1 个 |
| 奖励 | 点击 +1 / 不点击 0 |
| 推荐 | **LinUCB**（regret 最低，CTR 74.5%） |

### Stage 2：广告实时竞价优化（Deep RL）

在广告竞价中根据实时市场状态动态调整出价，最大化 ROI。

| 项目 | 说明 |
|------|------|
| 算法 | SAC（Soft Actor-Critic） |
| 状态 | 8 维（预算比例、时间进度、CPI、CTR、竞争度等） |
| 动作 | 连续出价 $0.1 ~ $10.0 |
| 奖励 | (安装 × LTV - 花费) / 预算 × 100 |
| 环境 | 二价拍卖，LogNormal 市场价格，96 步/天 |

### Stage 3：跨渠道预算动态分配（Multi-Objective RL）

在 Facebook/Google/TikTok × 美/印/巴/印尼 12 个组合中动态分配预算。

| 项目 | 说明 |
|------|------|
| 算法 | PPO（Proximal Policy Optimization） |
| 状态 | 38 维（12 组合 × 3 指标 + 剩余预算 + 时间） |
| 动作 | 12 维连续（各组合分配比例） |
| 奖励 | (安装 × LTV - 花费) / 日预算 × 10 |
| 模型 | 边际递减：installs = efficiency × budget^α（α < 1） |

### Stage 4：用户生命周期管理（离线 RL）

从历史日志学习最优用户干预策略，防流失、促回流、提升 LTV。

| 项目 | 说明 |
|------|------|
| 算法 | CQL（Conservative Q-Learning，d3rlpy） |
| 状态 | 6 维（活跃度、登录间隔、游戏时长、付费、进度、流失风险） |
| 动作 | 不干预 / 推送通知 / 奖励道具 / 特惠活动 |
| 奖励 | 回流 +1、付费 +金额、流失 -10 |
| 特点 | 离线训练，零风险，无需在线探索 |

## 快速开始

### 环境准备

```bash
# 需要 Python 3.14+, uv
uv sync
```

### 运行测试

```bash
uv run pytest tests/ -v  # 73 个测试
```

### 训练模型

```bash
# Stage 1: 素材选择（Bandit 对比实验）
uv run python -m src.stage1_creative.train

# Stage 2: 竞价优化（SAC 训练）
uv run python -m src.stage2_bidding.train

# Stage 3: 预算分配（PPO 训练）
uv run python -m src.stage3_budget.train

# Stage 4: 离线 RL（数据生成 + CQL 训练）
uv run python -m src.stage4_lifecycle.data_pipeline
uv run python -m src.stage4_lifecycle.train
```

### 评估与分析

```bash
# Stage 1: 不同地区的最优素材分析
uv run python -m src.stage1_creative.analysis

# Stage 2: RL vs 固定出价 vs 规则出价 对比
uv run python -m src.stage2_bidding.evaluate

# Stage 3: 预算分配策略对比模拟
uv run python -m src.stage3_budget.simulator

# Stage 3: 控制台看板（逐天打印分配详情）
uv run python -m src.stage3_budget.dashboard
```

### 启动 API 服务

```bash
uv run uvicorn src.stage4_lifecycle.server:app --host 0.0.0.0 --port 8000
# API 文档: http://localhost:8000/docs
```

## 项目结构

```
m-agents/
├── configs/default.yaml          # 全局配置
├── src/
│   ├── common/                   # 共享模块
│   │   ├── features.py           #   特征编码（one-hot）
│   │   ├── metrics.py            #   指标计算（regret、CTR）
│   │   └── visualize.py          #   可视化工具
│   ├── stage1_creative/          # 阶段1：素材选择
│   │   ├── env.py                #   Gymnasium 环境
│   │   ├── agents.py             #   4 种 Bandit 算法
│   │   ├── train.py              #   训练 + 对比
│   │   └── analysis.py           #   地区分析热力图
│   ├── stage2_bidding/           # 阶段2：竞价优化
│   │   ├── env.py                #   竞价环境 + 市场模拟
│   │   ├── train.py              #   SAC 训练
│   │   ├── evaluate.py           #   策略评估 + 基线对比
│   │   └── visualize.py          #   出价曲线可视化
│   ├── stage3_budget/            # 阶段3：预算分配
│   │   ├── env.py                #   预算分配环境 + 渠道模拟
│   │   ├── train.py              #   PPO 训练
│   │   ├── dashboard.py          #   控制台看板
│   │   └── simulator.py          #   策略对比模拟器
│   └── stage4_lifecycle/         # 阶段4：用户生命周期
│       ├── data_pipeline.py      #   数据生成 / ETL
│       ├── train.py              #   CQL 离线训练
│       ├── server.py             #   FastAPI 统一 API
│       └── integration.py        #   系统整合概览
├── tests/                        # 73 个测试用例
│   ├── test_stage1.py            #   26 tests
│   ├── test_stage2.py            #   18 tests
│   ├── test_stage3.py            #   17 tests
│   └── test_stage4.py            #   12 tests
└── artifacts/                    # 项目产物
    ├── research/                 #   调研报告（×4）
    ├── design/                   #   设计文档（×4）
    ├── reviews/                  #   架构审查
    ├── test-reports/             #   测试报告（×4）
    └── decisions/                #   决策日志
```

## 技术栈

| 类别 | 工具 |
|------|------|
| 语言 | Python 3.14 |
| 包管理 | uv |
| RL 环境 | Gymnasium |
| 在线 RL | Stable-Baselines3（SAC、PPO） |
| 离线 RL | d3rlpy（CQL） |
| 深度学习 | PyTorch |
| API 服务 | FastAPI + Uvicorn |
| 数据处理 | NumPy、Pandas |
| 可视化 | Matplotlib、Plotly |
| 测试 | pytest |

## API 端点

| 端点 | 方法 | 说明 |
|------|------|------|
| `/health` | GET | 健康检查 |
| `/api/v1/creative/recommend` | POST | 素材推荐 |
| `/api/v1/lifecycle/recommend` | POST | 用户干预策略推荐 |

## 参考文献

- Kumar et al. "Conservative Q-Learning for Offline RL" (NeurIPS 2020)
- Haarnoja et al. "Soft Actor-Critic" (ICML 2018)
- Schulman et al. "Proximal Policy Optimization" (2017)
- Li et al. "A Contextual-Bandit Approach to Personalized News Article Recommendation" (WWW 2010)
