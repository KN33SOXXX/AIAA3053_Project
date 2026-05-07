"""Taxi dispatch environment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np

from .config import AREA_TYPES, TIME_PERIODS, SimConfig


@dataclass
class TaxiEvent:
    taxi_id: int
    start_grid: int
    target_grid: int
    pickup_success: bool
    destination_grid: int | None
    end_grid: int
    empty_distance: float
    passenger_distance: float
    reward: float


@dataclass
class StepResult:
    rewards: np.ndarray
    total_orders: int
    served_orders: int
    unserved_orders: int
    no_pickup_dispatches: int
    dispatch_distance: float
    passenger_distance: float
    demand_before_service: np.ndarray
    demand_after_service: np.ndarray
    taxi_events: list[TaxiEvent]


class TaxiEnv:
    """Discrete 5x5 taxi dispatch environment.

    A vehicle observes only the current time-period index and its current grid.
    Actions are dispatch target grid IDs. After a successful pickup, the vehicle
    is moved directly to the sampled destination and waits there.
    """

    def __init__(self, config: SimConfig, seed: int | None = None) -> None:
        config.validate()
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.time_step = 0
        self.vehicle_positions = np.zeros(self.config.num_taxis, dtype=int)
        coords = np.array([self.config.grid_to_coord(grid) for grid in range(self.config.num_grids)])
        self._distance_matrix = (
            np.square(coords[:, None, 0] - coords[None, :, 0])
            + np.square(coords[:, None, 1] - coords[None, :, 1])
        ).astype(float)
        self._distance_matrix = np.sqrt(self._distance_matrix)
        self._demand_means = np.vstack(
            [self.config.expected_demand_grid(period_idx) for period_idx in range(self.config.num_periods)]
        )
        self._area_grids = {
            area: np.array(self.config.grids_for_area(area), dtype=int)
            for area in AREA_TYPES
        }
        self._destination_probs = np.zeros(
            (self.config.num_periods, self.config.num_grids, len(AREA_TYPES)),
            dtype=float,
        )
        for period_idx, period in enumerate(TIME_PERIODS):
            for grid, origin_area in enumerate(self.config.city_layout):
                probs_by_area = self.config.destination_probabilities[period][origin_area]
                self._destination_probs[period_idx, grid] = [
                    probs_by_area[area] for area in AREA_TYPES
                ]

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.time_step = 0
        self.vehicle_positions = self.rng.integers(
            low=0,
            high=self.config.num_grids,
            size=self.config.num_taxis,
            dtype=int,
        )
        return self.get_states()

    @property
    def done(self) -> bool:
        return self.time_step >= self.config.episode_steps

    @property
    def current_period_index(self) -> int:
        return (self.time_step // self.config.steps_per_period) % len(TIME_PERIODS)

    @property
    def current_period(self) -> str:
        return TIME_PERIODS[self.current_period_index]

    def get_states(self) -> np.ndarray:
        period = self.current_period_index
        return np.column_stack(
            (
                np.full(self.config.num_taxis, period, dtype=int),
                self.vehicle_positions.copy(),
            )
        )

    def generate_demand(self) -> np.ndarray:
        means = self._demand_means[self.current_period_index]
        demand = means + self.config.demand_std * self.rng.standard_normal(size=means.shape)
        return np.maximum(0, np.rint(demand).astype(int))

    def sample_destination(self, origin_grid: int) -> int:
        destination_area_idx = int(
            self.rng.choice(len(AREA_TYPES), p=self._destination_probs[self.current_period_index, origin_grid])
        )
        destination_area = AREA_TYPES[destination_area_idx]
        candidates = self._area_grids[destination_area]
        if len(candidates) == 0:
            raise RuntimeError(f"no grids configured for destination area {destination_area}")
        return int(self.rng.choice(candidates))

    def step(self, actions: Sequence[int]) -> StepResult:
        if self.done:
            raise RuntimeError("cannot call step() after episode is done")
        if len(actions) != self.config.num_taxis:
            raise ValueError("one action is required per taxi")

        demand = self.generate_demand()
        demand_before = demand.copy()
        rental_share = (
            self.config.economy.daily_rental_cost
            / self.config.episode_steps
            # / self.config.num_taxis
        )
        rewards = np.full(self.config.num_taxis, -rental_share, dtype=float)
        served_orders = 0
        no_pickup_dispatches = 0
        dispatch_distance = 0.0
        passenger_distance = 0.0
        taxi_events: list[TaxiEvent] = []
        next_positions = self.vehicle_positions.copy()

        for taxi_idx, raw_action in enumerate(actions):
            target_grid = int(raw_action)
            if target_grid < 0 or target_grid >= self.config.num_grids:
                raise ValueError(f"invalid dispatch target grid: {target_grid}")

            start_grid = int(self.vehicle_positions[taxi_idx])
            empty_distance = float(self._distance_matrix[start_grid, target_grid])
            dispatch_distance += empty_distance
            rewards[taxi_idx] -= self.config.economy.fuel_cost_per_distance * empty_distance
            pickup_success = False
            destination: int | None = None
            taxi_passenger_distance = 0.0

            if demand[target_grid] > 0:
                demand[target_grid] -= 1
                served_orders += 1
                destination = self.sample_destination(target_grid)
                trip_distance = float(self._distance_matrix[target_grid, destination])
                passenger_distance += trip_distance
                taxi_passenger_distance = trip_distance
                next_positions[taxi_idx] = destination
                rewards[taxi_idx] += self.config.economy.fare_per_order
                rewards[taxi_idx] -= self.config.economy.fuel_cost_per_distance * trip_distance
                pickup_success = True
            else:
                no_pickup_dispatches += 1
                next_positions[taxi_idx] = target_grid

            taxi_events.append(
                TaxiEvent(
                    taxi_id=taxi_idx,
                    start_grid=start_grid,
                    target_grid=target_grid,
                    pickup_success=pickup_success,
                    destination_grid=destination,
                    end_grid=int(next_positions[taxi_idx]),
                    empty_distance=empty_distance,
                    passenger_distance=taxi_passenger_distance,
                    reward=float(rewards[taxi_idx]),
                )
            )

        unserved_orders = int(demand.sum())

        self.vehicle_positions = next_positions
        self.time_step += 1

        return StepResult(
            rewards=rewards,
            total_orders=int(demand_before.sum()),
            served_orders=int(served_orders),
            unserved_orders=unserved_orders,
            no_pickup_dispatches=int(no_pickup_dispatches),
            dispatch_distance=float(dispatch_distance),
            passenger_distance=float(passenger_distance),
            demand_before_service=demand_before,
            demand_after_service=demand.copy(),
            taxi_events=taxi_events,
        )

    def rollout_step_data(self, actions: Sequence[int]) -> Tuple[np.ndarray, StepResult, np.ndarray]:
        states = self.get_states()
        result = self.step(actions)
        next_states = self.get_states() if not self.done else np.empty((0, 2), dtype=int)
        return states, result, next_states
