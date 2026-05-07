"""Dispatch policies and baselines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .config import SimConfig


class DispatchPolicy(Protocol):
    name: str

    def select_actions(self, states: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        ...


@dataclass
class RandomDispatchPolicy:
    config: SimConfig
    name: str = "Random Dispatch"

    def select_actions(self, states: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return rng.integers(0, self.config.num_grids, size=len(states), dtype=int)


@dataclass
class StayPolicy:
    name: str = "Stay"

    def select_actions(self, states: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        del rng
        return states[:, 1].astype(int)


@dataclass
class GreedyDemandPolicy:
    config: SimConfig
    name: str = "Greedy Demand"

    def select_actions(self, states: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        del rng
        actions = np.zeros(len(states), dtype=int)
        for idx, (period_index, current_grid) in enumerate(states):
            expected = self.config.expected_demand_grid(int(period_index))
            max_demand = expected.max()
            candidates = np.flatnonzero(np.isclose(expected, max_demand))
            distances = np.array([self.config.distance(int(current_grid), int(grid)) for grid in candidates])
            actions[idx] = int(candidates[np.argmin(distances)])
        return actions


@dataclass
class QGreedyPolicy:
    q_table: np.ndarray
    name: str = "n-step SARSA"

    def select_actions(self, states: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        actions = np.zeros(len(states), dtype=int)
        for idx, (period_index, grid) in enumerate(states):
            values = self.q_table[int(period_index), int(grid)]
            best_value = values.max()
            best_actions = np.flatnonzero(np.isclose(values, best_value))
            actions[idx] = int(rng.choice(best_actions))
        return actions

