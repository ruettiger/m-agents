# Stage 4 设计文档：用户生命周期管理

## 1. 系统架构

```
历史行为日志 → 数据管线 → 离线 RL 训练 → 模型部署
                                              ↓
用户请求 → FastAPI → 模型推理 → 干预策略 → 运营系统
```

## 2. 模块划分

### 2.1 数据管线 (data_pipeline.py)
- 生成模拟历史数据（生产环境替换为真实日志 ETL）
- 输出: NPZ 格式的 MDPDataset 四元组

### 2.2 训练模块 (train.py)
- 加载数据 → 构建 MDPDataset → CQL 训练 → 保存模型
- 配置: 学习率 1e-4, batch_size 256, 10000 steps

### 2.3 服务模块 (server.py)
- FastAPI 统一 API 网关
- 端点: /api/v1/lifecycle/recommend
- 降级策略: 模型不可用时回退到规则引擎

### 2.4 集成模块 (integration.py)
- 四阶段系统概览
- 各模块 API 入口汇总

## 3. 数据格式

```python
{
    "observations": np.array (N, 6),   # float32
    "actions":      np.array (N,),     # int64, 0-3
    "rewards":      np.array (N,),     # float32
    "terminals":    np.array (N,),     # bool
}
```

## 4. 状态空间

| 维度 | 字段 | 范围 | 说明 |
|------|------|------|------|
| 0 | activity_level | [0,1] | 用户活跃度 |
| 1 | days_since_last_play | [0,1] | 登录间隔 (归一化) |
| 2 | total_playtime_hours | [0,1] | 累计游戏时长 |
| 3 | payment_history | [0,1] | 累计付费金额 |
| 4 | game_progress | [0,1] | 游戏进度 |
| 5 | churn_risk | [0,1] | 流失风险评分 |

## 5. 动作空间

| ID | 动作 | 成本 | 适用场景 |
|----|------|------|----------|
| 0 | 不干预 | 无 | 活跃用户 |
| 1 | 推送通知 | 低 | 轻度流失风险 |
| 2 | 奖励道具 | 中 | 中度流失风险 |
| 3 | 特惠活动 | 高 | 高价值高风险用户 |

## 6. 奖励函数

- 用户回流: +1.0
- 用户付费: +付费金额 (1~10)
- 用户流失: -10.0 (惩罚)
- 正常留存: +0.1

## 7. API 接口

```
POST /api/v1/lifecycle/recommend
Request:  LifecycleRequest (6 个状态字段)
Response: { action: int, action_name: str, confidence: float }
```

## 8. 部署流程

1. `python -m src.stage4_lifecycle.data_pipeline` → 生成数据
2. `python -m src.stage4_lifecycle.train` → 训练模型
3. `uvicorn src.stage4_lifecycle.server:app` → 启动服务

## 9. 监控指标

- 用户 7 日留存率
- 干预转化率（各动作）
- 用户 LTV 变化
- 流失率环比
