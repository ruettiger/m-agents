"""整合阶段 1-3 的策略概览"""


def print_system_overview():
    """打印系统整合概览"""
    print("=" * 60)
    print("Block Blast 智能营销系统 — 整合概览")
    print("=" * 60)
    print()
    print("Stage 1: 广告素材智能选择 (Contextual Bandit)")
    print("  算法: LinUCB / Neural Bandit")
    print("  输入: 用户上下文 (地区/设备/时段/历史CTR)")
    print("  输出: 最优素材 ID")
    print("  API: POST /api/v1/creative/recommend")
    print()
    print("Stage 2: 广告实时竞价优化 (SAC)")
    print("  算法: Soft Actor-Critic")
    print("  输入: 市场状态 (预算/时段/CPI/竞争度)")
    print("  输出: 最优出价金额")
    print("  API: POST /api/v1/bidding/recommend")
    print()
    print("Stage 3: 跨渠道预算分配 (PPO)")
    print("  算法: Proximal Policy Optimization")
    print("  输入: 各渠道 KPI (CPI/ROI/消耗)")
    print("  输出: 预算分配比例 (12维)")
    print("  API: POST /api/v1/budget/allocate")
    print()
    print("Stage 4: 用户生命周期管理 (离线 RL - CQL)")
    print("  算法: Conservative Q-Learning")
    print("  输入: 用户状态 (活跃度/流失风险/付费历史)")
    print("  输出: 干预策略 (不干预/推送/奖励/特惠)")
    print("  API: POST /api/v1/lifecycle/recommend")
    print()
    print("=" * 60)
    print("统一 API 服务: FastAPI @ http://localhost:8000")
    print("API 文档: http://localhost:8000/docs")
    print("=" * 60)


if __name__ == "__main__":
    print_system_overview()
