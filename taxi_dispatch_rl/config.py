"""Shared configuration for the taxi dispatch project."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, Tuple

import numpy as np

AreaType = str
TimePeriod = str

AREA_TYPES: Tuple[AreaType, ...] = (
    "residential",
    "work",
    "restaurant",
    "unknown",
)

TIME_PERIODS: Tuple[TimePeriod, ...] = (
    "morning_peak",
    "lunch",
    "evening_peak",
    "dinner",
)

AREA_LABELS = {
    "residential": "R",
    "work": "W",
    "restaurant": "F",
    "unknown": "U",
}

AREA_DISPLAY_NAMES = {
    "residential": "Residential",
    "work": "Work",
    "restaurant": "Restaurant",
    "unknown": "Unknown",
}

PERIOD_DISPLAY_NAMES = {
    "morning_peak": "Morning Peak",
    "lunch": "Lunch",
    "evening_peak": "Evening Peak",
    "dinner": "Dinner",
}


def default_city_layout() -> Tuple[AreaType, ...]:
    """Return a 5x5 layout flattened row-major.

    Unknown areas intentionally form the majority: 14 of 25 grids.
    """

    return (
        "unknown",
        "residential",
        "residential",
        "unknown",
        "unknown",
        "unknown",
        "residential",
        "unknown",
        "work",
        "work",
        "restaurant",
        "unknown",
        "unknown",
        "work",
        "unknown",
        "restaurant",
        "unknown",
        "work",
        "unknown",
        "unknown",
        "unknown",
        "restaurant",
        "residential",
        "unknown",
        "unknown",
    )


def default_demand_means() -> Dict[TimePeriod, Dict[AreaType, float]]:
    """Mean order counts per grid per step.

    Morning and evening peaks both have high demand in work zones, with
    different mean distributions as required by the project statement.
    With the default 5x5 layout, each period sums to about 20 expected orders
    citywide, matching the default taxi count.
    """

    return {
        "morning_peak": {
            "residential": 3.5,
            "work": 0.1,
            "restaurant": 1.4,
            "unknown": 0.1,
        },
        "lunch": {
            "residential": 1.08,
            "work": 1.4,
            "restaurant": 2.9,
            "unknown": 0.1,
        },
        "evening_peak": {
            "residential": 0.7,
            "work": 3.12,
            "restaurant": 1.1,
            "unknown": 0.1,
        },
        "dinner": {
            "residential": 0.9,
            "work": 1.5,
            "restaurant": 3.0,
            "unknown": 0.1,
        },
    }


def default_destination_probabilities() -> Dict[TimePeriod, Dict[AreaType, Dict[AreaType, float]]]:
    """Destination area-type probabilities by time period and origin type."""

    return {
        "morning_peak": {
            "residential": {"residential": 0.0, "work": 0.9, "restaurant": 0.1, "unknown": 0.0},
            "work": {"residential": 0.2, "work": 0.5, "restaurant": 0.2, "unknown": 0.1},
            "restaurant": {"residential": 0.4, "work": 0.4, "restaurant": 0.1, "unknown": 0.1},
            "unknown": {"residential": 0.3, "work": 0.5, "restaurant": 0.1, "unknown": 0.1},
        },
        "lunch": {
            "residential": {"residential": 0.2, "work": 0.2, "restaurant": 0.5, "unknown": 0.1},
            "work": {"residential": 0.05, "work": 0.15, "restaurant": 0.75, "unknown": 0.05},
            "restaurant": {"residential": 0.2, "work": 0.55, "restaurant": 0.15, "unknown": 0.1},
            "unknown": {"residential": 0.2, "work": 0.3, "restaurant": 0.4, "unknown": 0.1},
        },
        "evening_peak": {
            "residential": {"residential": 0.4, "work": 0.3, "restaurant": 0.2, "unknown": 0.1},
            "work": {"residential": 0.75, "work": 0.05, "restaurant": 0.15, "unknown": 0.05},
            "restaurant": {"residential": 0.45, "work": 0.3, "restaurant": 0.15, "unknown": 0.1},
            "unknown": {"residential": 0.45, "work": 0.25, "restaurant": 0.2, "unknown": 0.1},
        },
        "dinner": {
            "residential": {"residential": 0.25, "work": 0.1, "restaurant": 0.55, "unknown": 0.1},
            "work": {"residential": 0.25, "work": 0.1, "restaurant": 0.55, "unknown": 0.1},
            "restaurant": {"residential": 0.55, "work": 0.15, "restaurant": 0.2, "unknown": 0.1},
            "unknown": {"residential": 0.3, "work": 0.15, "restaurant": 0.45, "unknown": 0.1},
        },
    }


@dataclass(frozen=True)
class RewardConfig:
    service_reward: float = 10.0
    empty_distance_penalty: float = 0.35
    unserved_order_penalty: float = 0.15


@dataclass(frozen=True)
class EconomyConfig:
    fare_per_order: float = 40.0
    fuel_cost_per_distance: float = 1.0
    daily_rental_cost: float = 40.0


@dataclass(frozen=True)
class SimConfig:
    grid_size: int = 5
    num_taxis: int = 20
    episode_steps: int = 96
    steps_per_period: int = 24
    demand_std: float = 1.0
    match_total_demand_to_taxis: bool = False
    reward: RewardConfig = field(default_factory=RewardConfig)
    economy: EconomyConfig = field(default_factory=EconomyConfig)
    city_layout: Tuple[AreaType, ...] = field(default_factory=default_city_layout)
    demand_means: Dict[TimePeriod, Dict[AreaType, float]] = field(default_factory=default_demand_means)
    destination_probabilities: Dict[TimePeriod, Dict[AreaType, Dict[AreaType, float]]] = field(
        default_factory=default_destination_probabilities
    )

    @property
    def num_grids(self) -> int:
        return self.grid_size * self.grid_size

    @property
    def num_periods(self) -> int:
        return len(TIME_PERIODS)

    def with_overrides(self, **kwargs: object) -> "SimConfig":
        return replace(self, **kwargs)

    def validate(self) -> None:
        if len(self.city_layout) != self.num_grids:
            raise ValueError("city_layout length must equal grid_size * grid_size")
        unknown_count = sum(area == "unknown" for area in self.city_layout)
        if unknown_count <= self.num_grids // 2:
            raise ValueError("unknown areas must be the majority of the city grid")
        for area in self.city_layout:
            if area not in AREA_TYPES:
                raise ValueError(f"unknown area type in city_layout: {area}")
        for period in TIME_PERIODS:
            if period not in self.demand_means:
                raise ValueError(f"missing demand means for period: {period}")
            if period not in self.destination_probabilities:
                raise ValueError(f"missing destination probabilities for period: {period}")
            for area in AREA_TYPES:
                if area not in self.demand_means[period]:
                    raise ValueError(f"missing demand mean for {period}/{area}")
                if self.demand_means[period][area] < 0:
                    raise ValueError(f"demand mean must be non-negative for {period}/{area}")
                probs = self.destination_probabilities[period].get(area)
                if probs is None:
                    raise ValueError(f"missing destination probabilities for {period}/{area}")
                total = sum(probs.get(dest_area, 0.0) for dest_area in AREA_TYPES)
                if not np.isclose(total, 1.0):
                    raise ValueError(f"destination probabilities for {period}/{area} sum to {total}")
                for dest_area, prob in probs.items():
                    if dest_area not in AREA_TYPES:
                        raise ValueError(f"unknown destination area type: {dest_area}")
                    if prob < 0:
                        raise ValueError("destination probabilities must be non-negative")

    def grid_to_coord(self, grid: int) -> Tuple[int, int]:
        return divmod(int(grid), self.grid_size)

    def distance(self, src: int, dst: int) -> float:
        src_row, src_col = self.grid_to_coord(src)
        dst_row, dst_col = self.grid_to_coord(dst)
        return float(np.hypot(src_row - dst_row, src_col - dst_col))

    def grids_for_area(self, area_type: AreaType) -> Tuple[int, ...]:
        return tuple(idx for idx, area in enumerate(self.city_layout) if area == area_type)

    def raw_expected_demand_grid(self, period_index: int) -> np.ndarray:
        period = TIME_PERIODS[period_index]
        return np.array(
            [self.demand_means[period][area] for area in self.city_layout],
            dtype=float,
        )

    def expected_demand_grid(self, period_index: int) -> np.ndarray:
        means = self.raw_expected_demand_grid(period_index)
        if not self.match_total_demand_to_taxis:
            return means
        total = float(means.sum())
        if total <= 0:
            return means
        return means * (self.num_taxis / total)
