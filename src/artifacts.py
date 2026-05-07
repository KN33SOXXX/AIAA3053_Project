"""Policy artifact persistence for trained dispatch policies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .config import SimConfig

ARTIFACT_VERSION = 1


def build_policy_metadata(config: SimConfig, n_steps: int, seed: int) -> dict[str, Any]:
    return {
        "artifact_version": ARTIFACT_VERSION,
        "n_steps": int(n_steps),
        "seed": int(seed),
        "grid_size": config.grid_size,
        "num_taxis": config.num_taxis,
        "episode_steps": config.episode_steps,
        "steps_per_period": config.steps_per_period,
        "demand_std": config.demand_std,
        "fare_per_order": config.economy.fare_per_order,
        "fuel_cost_per_distance": config.economy.fuel_cost_per_distance,
        "daily_rental_cost": config.economy.daily_rental_cost,
    }


def save_policy_artifacts(
    path: Path,
    sarsa_q_table: np.ndarray,
    q_learning_q_table: np.ndarray,
    config: SimConfig,
    n_steps: int,
    seed: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = build_policy_metadata(config=config, n_steps=n_steps, seed=seed)
    np.savez_compressed(
        path,
        sarsa_q_table=sarsa_q_table,
        q_learning_q_table=q_learning_q_table,
        metadata_json=np.array(json.dumps(metadata, sort_keys=True)),
    )


def load_policy_artifacts(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"policy artifact not found: {path}")
    with np.load(path) as data:
        metadata = json.loads(str(data["metadata_json"].item()))
        return {
            "metadata": metadata,
            "sarsa_q_table": data["sarsa_q_table"].copy(),
            "q_learning_q_table": data["q_learning_q_table"].copy(),
        }

