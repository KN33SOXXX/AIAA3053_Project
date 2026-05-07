"""Rendering helpers for taxi dispatch traces."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
from PIL import Image

_mpl_config_dir = Path(
    os.environ.get("MPLCONFIGDIR", Path(tempfile.gettempdir()) / "taxi_dispatch_rl_mplconfig")
)
_mpl_config_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_config_dir.resolve()))

import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib.patches import FancyArrowPatch, Rectangle

from .config import AREA_LABELS, SimConfig
from .visualization import AREA_COLORS


def grid_center(config: SimConfig, grid: int) -> tuple[float, float]:
    row, col = config.grid_to_coord(grid)
    return float(col), float(row)


def _draw_arrow(
    ax: Any,
    config: SimConfig,
    start_grid: int,
    end_grid: int,
    color: str,
    alpha: float,
    mutation_scale: float,
) -> None:
    if start_grid == end_grid:
        return
    x0, y0 = grid_center(config, start_grid)
    x1, y1 = grid_center(config, end_grid)
    arrow = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="->",
        mutation_scale=mutation_scale,
        linewidth=1.5,
        color=color,
        alpha=alpha,
    )
    ax.add_patch(arrow)


def marker_offsets(count: int) -> list[tuple[float, float]]:
    if count <= 1:
        return [(0.0, 0.0)]
    radius = 0.2 if count <= 8 else 0.26
    return [
        (
            radius * float(np.cos(2 * np.pi * idx / count)),
            radius * float(np.sin(2 * np.pi * idx / count)),
        )
        for idx in range(count)
    ]


def render_trace_frame(
    config: SimConfig,
    trace: dict[str, Any],
    frame_index: int,
    show_dispatch_arrows: bool = True,
    show_passenger_arrows: bool = True,
) -> Image.Image:
    frame = trace["frames"][frame_index]
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_xlim(-0.5, config.grid_size - 0.5)
    ax.set_ylim(config.grid_size - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(config.grid_size))
    ax.set_yticks(np.arange(config.grid_size))
    step_label = frame.get("step_label", frame["step"])
    ax.set_title(
        f"{trace['metadata']['policy']} | step {step_label} | {frame['period_display']}\n"
        f"served={frame['served_orders']}/{frame['total_orders']} "
        f"unserved={frame['unserved_orders']} "
        f"profit=${frame['cumulative_profit']:.1f}",
        fontsize=12,
    )

    demand = frame["demand_before"]
    max_demand = max(1, max(demand))
    cmap = colormaps["YlOrRd"]
    for grid_id, area in enumerate(config.city_layout):
        row, col = config.grid_to_coord(grid_id)
        heat_color = cmap(demand[grid_id] / max_demand)
        rect = Rectangle(
            (col - 0.5, row - 0.5),
            1,
            1,
            facecolor=heat_color,
            edgecolor="white",
            linewidth=2,
            alpha=0.9,
        )
        ax.add_patch(rect)
        ax.text(
            col,
            row - 0.22,
            f"{grid_id} {AREA_LABELS[area]}",
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
        )
        ax.text(
            col,
            row + 0.18,
            f"d={demand[grid_id]}",
            ha="center",
            va="center",
            fontsize=9,
        )

    for event in frame["taxi_events"]:
        if show_dispatch_arrows:
            _draw_arrow(
                ax,
                config,
                int(event["start_grid"]),
                int(event["target_grid"]),
                color="#1F77B4",
                alpha=0.25,
                mutation_scale=9,
            )
        if show_passenger_arrows and event["pickup_success"] and event["destination_grid"] is not None:
            _draw_arrow(
                ax,
                config,
                int(event["target_grid"]),
                int(event["destination_grid"]),
                color="#D62728",
                alpha=0.38,
                mutation_scale=11,
            )

    taxi_counts: dict[int, int] = {}
    for event in frame["taxi_events"]:
        taxi_counts[int(event["start_grid"])] = taxi_counts.get(int(event["start_grid"]), 0) + 1
    for grid_id, count in taxi_counts.items():
        x, y = grid_center(config, grid_id)
        offsets = marker_offsets(count)
        ax.scatter(
            [x + offset_x for offset_x, _offset_y in offsets],
            [y + offset_y for _offset_x, offset_y in offsets],
            s=42,
            color="#111111",
            edgecolor="white",
            linewidth=0.6,
            alpha=0.9,
            zorder=5,
        )
        if count > 1:
            ax.text(
                x,
                y,
                str(count),
                color="white",
                ha="center",
                va="center",
                fontsize=8,
                fontweight="bold",
                bbox={"boxstyle": "circle,pad=0.15", "facecolor": "#111111", "edgecolor": "none"},
                zorder=6,
            )

    ax.text(
        -0.45,
        config.grid_size - 0.1,
        (
            "heatmap: avg demand | blue: phase start -> phase end | black: taxis at phase start"
            if frame.get("period_summary")
            else "heatmap: demand | blue: empty dispatch | red: passenger trip | black: taxis at step start"
        ),
        fontsize=8,
        ha="left",
        va="bottom",
    )
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=max_demand))
    sm.set_array([])
    fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04, label="Orders")
    fig.tight_layout()
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    image = Image.fromarray(rgba.copy())
    plt.close(fig)
    return image


def save_trace_json(path: Path, trace: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(trace, handle, indent=2)


def save_trace_gif(
    path: Path,
    config: SimConfig,
    trace: dict[str, Any],
    duration_ms: int = 900,
    show_dispatch_arrows: bool = True,
    show_passenger_arrows: bool = True,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    images = [
        render_trace_frame(
            config=config,
            trace=trace,
            frame_index=idx,
            show_dispatch_arrows=show_dispatch_arrows,
            show_passenger_arrows=show_passenger_arrows,
        )
        for idx in range(len(trace["frames"]))
    ]
    if not images:
        raise ValueError("cannot export GIF with no frames")
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
