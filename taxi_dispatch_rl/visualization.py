"""Plotting utilities for project outputs."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import List

_mpl_config_dir = Path(
    os.environ.get("MPLCONFIGDIR", Path(tempfile.gettempdir()) / "taxi_dispatch_rl_mplconfig")
)
_mpl_config_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_config_dir.resolve()))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from .config import (
    AREA_DISPLAY_NAMES,
    AREA_LABELS,
    AREA_TYPES,
    PERIOD_DISPLAY_NAMES,
    TIME_PERIODS,
    SimConfig,
)
from .evaluation import SummaryMetrics


AREA_COLORS = {
    "residential": "#4C78A8",
    "work": "#F58518",
    "restaurant": "#54A24B",
    "unknown": "#B8B8B8",
}


def plot_city_grid(config: SimConfig, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    area_to_index = {area: idx for idx, area in enumerate(AREA_TYPES)}
    grid = np.array([area_to_index[area] for area in config.city_layout]).reshape(
        config.grid_size,
        config.grid_size,
    )
    cmap = ListedColormap([AREA_COLORS[area] for area in AREA_TYPES])

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=len(AREA_TYPES) - 1)
    ax.set_title("City Grid Area Types")
    ax.set_xticks(np.arange(config.grid_size))
    ax.set_yticks(np.arange(config.grid_size))
    ax.set_xticks(np.arange(-0.5, config.grid_size, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, config.grid_size, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", bottom=False, left=False)

    for grid_id, area in enumerate(config.city_layout):
        row, col = config.grid_to_coord(grid_id)
        ax.text(
            col,
            row,
            f"{grid_id}\n{AREA_LABELS[area]}",
            ha="center",
            va="center",
            color="black",
            fontsize=10,
            fontweight="bold",
        )

    legend = [
        Patch(facecolor=AREA_COLORS[area], label=AREA_DISPLAY_NAMES[area])
        for area in AREA_TYPES
    ]
    ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_demand_by_period(config: SimConfig, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
    max_demand = max(config.expected_demand_grid(idx).max() for idx in range(config.num_periods))

    for period_index, ax in enumerate(axes.flat):
        period = TIME_PERIODS[period_index]
        demand = config.expected_demand_grid(period_index).reshape(
            config.grid_size,
            config.grid_size,
        )
        image = ax.imshow(demand, cmap="YlOrRd", vmin=0, vmax=max_demand)
        ax.set_title(PERIOD_DISPLAY_NAMES[period])
        ax.set_xticks(np.arange(config.grid_size))
        ax.set_yticks(np.arange(config.grid_size))
        for row in range(config.grid_size):
            for col in range(config.grid_size):
                ax.text(
                    col,
                    row,
                    f"{demand[row, col]:.1f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="black",
                )

    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.8, label="Expected Orders / Step")
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_metrics_comparison(summaries: List[SummaryMetrics], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    policies = [summary.policy for summary in summaries]
    x = np.arange(len(policies))

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.8), constrained_layout=True)

    service = np.array([summary.service_rate_mean for summary in summaries])
    service_err = np.array([summary.service_rate_std for summary in summaries])
    axes[0].bar(x, service, yerr=service_err, color="#4C78A8", capsize=4)
    axes[0].set_title("Service Rate")
    axes[0].set_ylim(0, 1)

    empty = np.array([summary.empty_rate_mean for summary in summaries])
    empty_err = np.array([summary.empty_rate_std for summary in summaries])
    axes[1].bar(x, empty, yerr=empty_err, color="#E45756", capsize=4)
    axes[1].set_title("Empty Rate")
    axes[1].set_ylim(0, 1)

    movement = np.array([summary.movement_distance_mean for summary in summaries])
    movement_err = np.array([summary.movement_distance_std for summary in summaries])
    axes[2].bar(x, movement, yerr=movement_err, color="#54A24B", capsize=4)
    axes[2].set_title("Total Movement Distance")

    profit = np.array([summary.profit_mean for summary in summaries])
    profit_err = np.array([summary.profit_std for summary in summaries])
    axes[3].bar(x, profit, yerr=profit_err, color="#72B7B2", capsize=4)
    axes[3].set_title("Profit")
    axes[3].axhline(0, color="black", linewidth=1, alpha=0.55)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(policies, rotation=25, ha="right")
        ax.grid(axis="y", alpha=0.25)

    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) < window:
        return values
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(values, kernel, mode="valid")


def plot_nstep_training_loss(
    histories: dict[int, list[float]],
    output_path: Path,
    smooth_window: int = 20,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    for n_steps, losses in histories.items():
        values = np.array(losses, dtype=float)
        if len(values) == 0:
            continue
        episodes = np.arange(1, len(values) + 1)
        ax.plot(episodes, values, alpha=0.18, linewidth=1)
        smoothed = _moving_average(values, smooth_window)
        smooth_episodes = np.arange(len(values) - len(smoothed) + 1, len(values) + 1)
        label = "Q-learning" if n_steps == 0 else f"n={n_steps}"
        ax.plot(smooth_episodes, smoothed, linewidth=2.2, label=label)
    ax.set_title("n-step SARSA Training Loss")
    ax.set_xlabel("Training Episode")
    ax.set_ylabel("Mean Squared TD Error")
    ax.grid(alpha=0.25)
    ax.legend(title="Method")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_nstep_training_reward(
    histories: dict[int, list[float]],
    output_path: Path,
    smooth_window: int = 20,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    for n_steps, rewards in histories.items():
        values = np.array(rewards, dtype=float)
        if len(values) == 0:
            continue
        smoothed = _moving_average(values, smooth_window)
        episodes = np.arange(len(values) - len(smoothed) + 1, len(values) + 1)
        label = "Q-learning" if n_steps == 0 else f"n={n_steps}"
        ax.plot(episodes, smoothed, linewidth=2.2, label=label)
    ax.set_title("n-step SARSA Training Reward")
    ax.set_xlabel("Training Episode")
    ax.set_ylabel("Episode Reward, Moving Average")
    ax.grid(alpha=0.25)
    ax.legend(title="Method")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_nstep_eval_metrics(summaries: List[SummaryMetrics], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_values = np.array([int(summary.policy.split("=")[1]) for summary in summaries])
    x = np.arange(len(n_values))

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.8), constrained_layout=True)

    service = np.array([summary.service_rate_mean for summary in summaries])
    service_err = np.array([summary.service_rate_std for summary in summaries])
    axes[0].errorbar(x, service, yerr=service_err, marker="o", linewidth=2.2, capsize=4)
    axes[0].set_title("Service Rate")
    axes[0].set_ylim(0, max(1.0, service.max() + service_err.max() + 0.05))

    empty = np.array([summary.empty_rate_mean for summary in summaries])
    empty_err = np.array([summary.empty_rate_std for summary in summaries])
    axes[1].errorbar(x, empty, yerr=empty_err, marker="o", linewidth=2.2, color="#E45756", capsize=4)
    axes[1].set_title("Empty Rate")
    axes[1].set_ylim(0, max(1.0, empty.max() + empty_err.max() + 0.05))

    movement = np.array([summary.movement_distance_mean for summary in summaries])
    movement_err = np.array([summary.movement_distance_std for summary in summaries])
    axes[2].errorbar(
        x,
        movement,
        yerr=movement_err,
        marker="o",
        linewidth=2.2,
        color="#54A24B",
        capsize=4,
    )
    axes[2].set_title("Total Movement Distance")

    profit = np.array([summary.profit_mean for summary in summaries])
    profit_err = np.array([summary.profit_std for summary in summaries])
    axes[3].errorbar(
        x,
        profit,
        yerr=profit_err,
        marker="o",
        linewidth=2.2,
        color="#72B7B2",
        capsize=4,
    )
    axes[3].set_title("Profit")
    axes[3].axhline(0, color="black", linewidth=1, alpha=0.55)

    for ax in axes:
        ax.set_xlabel("n-step")
        ax.set_xticks(x)
        ax.set_xticklabels(n_values)
        ax.grid(alpha=0.25)

    fig.savefig(output_path, dpi=180)
    plt.close(fig)
