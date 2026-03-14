"""Stage 3: 独立渠道效果模拟器 - 对比不同分配策略"""

import numpy as np
import yaml

from src.stage3_budget.env import ChannelSimulator


def simulate_strategy(
    simulator: ChannelSimulator,
    allocation: np.ndarray,
    total_budget: float,
    n_days: int = 30,
    strategy_name: str = "Unknown",
) -> dict:
    """模拟给定分配策略的 30 天效果。"""
    total_installs = np.zeros(simulator.n_combos)
    total_costs = np.zeros(simulator.n_combos)
    budget_remaining = total_budget

    for day in range(n_days):
        daily_budget = budget_remaining / max(n_days - day, 1)
        budgets = allocation * daily_budget
        result = simulator.simulate_spend(budgets)
        total_installs += result["installs"]
        total_costs += result["costs"]
        budget_remaining -= result["costs"].sum()
        budget_remaining = max(0, budget_remaining)

    total_inst = total_installs.sum()
    total_cost = total_costs.sum()
    avg_cpi = total_cost / total_inst if total_inst > 0 else 0
    roi = total_inst * 5.0 / total_cost if total_cost > 0 else 0

    return {
        "name": strategy_name,
        "total_installs": total_inst,
        "total_cost": total_cost,
        "avg_cpi": avg_cpi,
        "roi": roi,
        "budget_used": total_cost / total_budget * 100,
        "per_combo_installs": total_installs,
        "per_combo_costs": total_costs,
    }


def print_result(r: dict) -> None:
    """打印模拟结果。"""
    print(f"\n{'=' * 50}")
    print(f"策略: {r['name']}")
    print(f"{'=' * 50}")
    print(f"  总安装量:   {r['total_installs']:>10,.0f}")
    print(f"  总花费:     ${r['total_cost']:>9,.0f}")
    print(f"  平均 CPI:   ${r['avg_cpi']:>9.2f}")
    print(f"  ROI:        {r['roi']:>9.2f}x")
    print(f"  预算利用率: {r['budget_used']:>9.1f}%")


def main(config_path: str = "configs/default.yaml") -> None:
    """对比均匀分配 vs 按效率分配。"""
    with open(config_path) as f:
        full_config = yaml.safe_load(f)

    config = full_config["stage3_budget"]
    seed = full_config["common"]["seed"]
    total_budget = config["total_budget"]
    n_channels = len(config["channels"])
    n_regions = len(config["regions"])
    n_combos = n_channels * n_regions

    simulator = ChannelSimulator(n_channels, n_regions, seed)

    # 策略1: 均匀分配
    uniform_alloc = np.ones(n_combos) / n_combos
    r1 = simulate_strategy(
        simulator, uniform_alloc, total_budget, strategy_name="均匀分配"
    )

    # 策略2: 按效率分配 (efficiency / base_cpi)
    # 重置随机状态以确保公平对比
    simulator2 = ChannelSimulator(n_channels, n_regions, seed)
    efficiency_score = simulator2.base_efficiency / simulator2.base_cpi
    efficiency_alloc = efficiency_score / efficiency_score.sum()
    r2 = simulate_strategy(
        simulator2, efficiency_alloc, total_budget, strategy_name="效率优先分配"
    )

    # 策略3: 按边际收益分配
    simulator3 = ChannelSimulator(n_channels, n_regions, seed)
    marginal_score = (simulator3.alpha * simulator3.base_efficiency) ** (
        1 / (1 - simulator3.alpha)
    )
    marginal_alloc = marginal_score / marginal_score.sum()
    r3 = simulate_strategy(
        simulator3, marginal_alloc, total_budget, strategy_name="边际收益最优分配"
    )

    print_result(r1)
    print_result(r2)
    print_result(r3)

    # 对比总结
    print(f"\n{'=' * 50}")
    print("对比总结")
    print(f"{'=' * 50}")
    print(f"{'策略':<20} {'安装量':>10} {'CPI':>8} {'ROI':>8}")
    print(f"{'-' * 46}")
    for r in [r1, r2, r3]:
        print(
            f"{r['name']:<20} {r['total_installs']:>10,.0f} "
            f"${r['avg_cpi']:>6.2f} {r['roi']:>7.2f}x"
        )

    # 渠道详情
    channels = config["channels"]
    regions = config["regions"]
    abbrev = {"facebook": "FB", "google": "G", "tiktok": "TT"}

    print(f"\n效率优先分配比例:")
    for i in range(n_combos):
        ch_idx = i // n_regions
        rg_idx = i % n_regions
        label = f"{abbrev.get(channels[ch_idx], channels[ch_idx])}-{regions[rg_idx].upper()}"
        print(f"  {label}: {efficiency_alloc[i] * 100:.1f}%")


if __name__ == "__main__":
    main()
