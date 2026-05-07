"""Evaluation helpers for taxi dispatch policies."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List
import csv

import numpy as np

from .config import SimConfig
from .environment import TaxiEnv
from .policies import DispatchPolicy


@dataclass
class EpisodeMetrics:
    policy: str
    seed: int
    num_taxis: int = 20
    total_orders: int = 0
    served_orders: int = 0
    unserved_orders: int = 0
    no_pickup_dispatches: int = 0
    vehicle_dispatches: int = 0
    dispatch_distance: float = 0.0
    passenger_distance: float = 0.0
    fare_per_order: float = 40.0
    fuel_cost_per_distance: float = 1.0
    daily_rental_cost: float = 40.0

    @property
    def service_rate(self) -> float:
        return self.served_orders / self.total_orders if self.total_orders else 0.0

    @property
    def empty_rate(self) -> float:
        return self.no_pickup_dispatches / self.vehicle_dispatches if self.vehicle_dispatches else 0.0

    @property
    def total_movement_distance(self) -> float:
        return self.dispatch_distance + self.passenger_distance

    @property
    def revenue(self) -> float:
        return self.served_orders * self.fare_per_order

    @property
    def fuel_cost(self) -> float:
        return self.total_movement_distance * self.fuel_cost_per_distance

    @property
    def profit(self) -> float:
        return self.revenue - self.fuel_cost - (self.daily_rental_cost * self.num_taxis)


@dataclass
class SummaryMetrics:
    policy: str
    service_rate_mean: float
    service_rate_std: float
    empty_rate_mean: float
    empty_rate_std: float
    movement_distance_mean: float
    movement_distance_std: float
    dispatch_distance_mean: float
    dispatch_distance_std: float
    passenger_distance_mean: float
    passenger_distance_std: float
    profit_mean: float
    profit_std: float
    served_orders_mean: float
    total_orders_mean: float


def run_episode(
    config: SimConfig,
    policy: DispatchPolicy,
    seed: int,
    num_taxis: int = 20,
) -> EpisodeMetrics:
    env = TaxiEnv(config=config, seed=seed)
    rng = np.random.default_rng(seed + 10_000)
    env.reset(seed=seed)
    metrics = EpisodeMetrics(
        policy=policy.name,
        seed=seed,
        fare_per_order=config.economy.fare_per_order,
        fuel_cost_per_distance=config.economy.fuel_cost_per_distance,
        daily_rental_cost=config.economy.daily_rental_cost,
        num_taxis=config.num_taxis,
    )

    while not env.done:
        states = env.get_states()
        actions = policy.select_actions(states, rng)
        step = env.step(actions)
        metrics.total_orders += step.total_orders
        metrics.served_orders += step.served_orders
        metrics.unserved_orders += step.unserved_orders
        metrics.no_pickup_dispatches += step.no_pickup_dispatches
        metrics.vehicle_dispatches += config.num_taxis
        metrics.dispatch_distance += step.dispatch_distance
        metrics.passenger_distance += step.passenger_distance

    return metrics


def evaluate_policy(
    config: SimConfig,
    policy: DispatchPolicy,
    seeds: Iterable[int],
) -> List[EpisodeMetrics]:
    return [run_episode(config=config, policy=policy, seed=int(seed)) for seed in seeds]


def summarize_metrics(policy_name: str, episodes: List[EpisodeMetrics]) -> SummaryMetrics:
    service_rates = np.array([episode.service_rate for episode in episodes], dtype=float)
    empty_rates = np.array([episode.empty_rate for episode in episodes], dtype=float)
    movement = np.array([episode.total_movement_distance for episode in episodes], dtype=float)
    dispatch = np.array([episode.dispatch_distance for episode in episodes], dtype=float)
    passenger = np.array([episode.passenger_distance for episode in episodes], dtype=float)
    profit = np.array([episode.profit for episode in episodes], dtype=float)
    served = np.array([episode.served_orders for episode in episodes], dtype=float)
    total = np.array([episode.total_orders for episode in episodes], dtype=float)
    return SummaryMetrics(
        policy=policy_name,
        service_rate_mean=float(service_rates.mean()),
        service_rate_std=float(service_rates.std(ddof=0)),
        empty_rate_mean=float(empty_rates.mean()),
        empty_rate_std=float(empty_rates.std(ddof=0)),
        movement_distance_mean=float(movement.mean()),
        movement_distance_std=float(movement.std(ddof=0)),
        dispatch_distance_mean=float(dispatch.mean()),
        dispatch_distance_std=float(dispatch.std(ddof=0)),
        passenger_distance_mean=float(passenger.mean()),
        passenger_distance_std=float(passenger.std(ddof=0)),
        profit_mean=float(profit.mean()),
        profit_std=float(profit.std(ddof=0)),
        served_orders_mean=float(served.mean()),
        total_orders_mean=float(total.mean()),
    )


def write_results_csv(path: Path, summaries: List[SummaryMetrics]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(SummaryMetrics.__dataclass_fields__.keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for summary in summaries:
            writer.writerow(summary.__dict__)
