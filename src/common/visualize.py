import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 尝试设置中文字体
try:
    plt.rcParams["font.sans-serif"] = ["SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
except Exception:
    pass


def plot_regret_comparison(results: dict[str, np.ndarray], save_path: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, regrets in results.items():
        ax.plot(regrets, label=name)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Cumulative Regret")
    ax.set_title("Cumulative Regret Comparison")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved regret comparison plot to {save_path}")


def plot_heatmap(
    matrix: np.ndarray,
    x_labels: list[str],
    y_labels: list[str],
    title: str,
    save_path: str,
) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    im = ax.imshow(matrix, aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(len(x_labels)))
    ax.set_xticklabels(x_labels, rotation=45, ha="right")
    ax.set_yticks(range(len(y_labels)))
    ax.set_yticklabels(y_labels)
    ax.set_title(title)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved heatmap to {save_path}")


def plot_rolling_metric(
    results: dict[str, np.ndarray],
    metric_name: str,
    window: int,
    save_path: str,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, values in results.items():
        ax.plot(values, label=name)
    ax.set_xlabel("Episode")
    ax.set_ylabel(f"Rolling {metric_name} (window={window})")
    ax.set_title(f"Rolling {metric_name}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved rolling metric plot to {save_path}")
