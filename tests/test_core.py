from __future__ import annotations

import unittest

import numpy as np

from taxi_dispatch_rl.config import AREA_TYPES, TIME_PERIODS, SimConfig, default_demand_means
from taxi_dispatch_rl.environment import TaxiEnv
from taxi_dispatch_rl.sarsa import NStepSarsaAgent, SarsaConfig


class CoreBehaviorTests(unittest.TestCase):
    def test_demand_is_non_negative(self) -> None:
        env = TaxiEnv(SimConfig(demand_std=0.35), seed=1)
        env.reset(seed=1)
        for _ in range(20):
            demand = env.generate_demand()
            self.assertTrue(np.all(demand >= 0))
            self.assertTrue(np.issubdtype(demand.dtype, np.integer))

    def test_default_expected_demand_total_is_config_controlled(self) -> None:
        config = SimConfig(num_taxis=20)
        for period_index in range(config.num_periods):
            self.assertAlmostEqual(float(config.expected_demand_grid(period_index).sum()), 20.0, delta=0.1)

        larger_config = SimConfig(num_taxis=37)
        for period_index in range(larger_config.num_periods):
            self.assertAlmostEqual(float(larger_config.expected_demand_grid(period_index).sum()), 20.0, delta=0.1)

    def test_optional_demand_normalization_can_still_match_taxi_count(self) -> None:
        config = SimConfig(num_taxis=37, match_total_demand_to_taxis=True)
        for period_index in range(config.num_periods):
            self.assertAlmostEqual(float(config.expected_demand_grid(period_index).sum()), 37.0)

    def test_destinations_match_configured_area_types(self) -> None:
        env = TaxiEnv(SimConfig(), seed=2)
        env.reset(seed=2)
        for period_index, _period in enumerate(TIME_PERIODS):
            env.time_step = period_index * env.config.steps_per_period
            for origin_grid in range(env.config.num_grids):
                for _ in range(10):
                    destination = env.sample_destination(origin_grid)
                    self.assertIn(env.config.city_layout[destination], AREA_TYPES)

    def test_vehicle_stops_at_order_destination(self) -> None:
        means = default_demand_means()
        for period in means.values():
            for area in period:
                period[area] = 5.0
        config = SimConfig(
            num_taxis=1,
            episode_steps=1,
            demand_std=0.0,
            demand_means=means,
            match_total_demand_to_taxis=False,
        )
        env = TaxiEnv(config, seed=3)
        env.reset(seed=3)
        action = np.array([0])
        step = env.step(action)
        self.assertEqual(step.served_orders, 1)
        self.assertNotEqual(env.vehicle_positions[0], action[0] if step.passenger_distance > 0 else -1)

    def test_step_reward_matches_profit_contribution(self) -> None:
        means = default_demand_means()
        for period in means.values():
            for area in period:
                period[area] = 5.0
        config = SimConfig(
            num_taxis=1,
            episode_steps=4,
            demand_std=0.0,
            demand_means=means,
            match_total_demand_to_taxis=False,
        )
        env = TaxiEnv(config, seed=33)
        env.reset(seed=33)

        step = env.step(np.array([0]))

        expected_reward = (
            config.economy.fare_per_order * step.served_orders
            - config.economy.fuel_cost_per_distance
            * (step.dispatch_distance + step.passenger_distance)
            - config.economy.daily_rental_cost / config.episode_steps * config.num_taxis 
        )
        self.assertAlmostEqual(float(step.rewards.sum()), expected_reward)

    def test_sarsa_q_table_shape(self) -> None:
        config = SimConfig(num_taxis=2, episode_steps=4, steps_per_period=1)
        agent = NStepSarsaAgent(config, SarsaConfig(train_episodes=1), seed=4)
        self.assertEqual(agent.q_table.shape, (4, 25, 25))

    def test_distance_uses_euclidean_geometry(self) -> None:
        config = SimConfig()
        self.assertAlmostEqual(config.distance(0, 6), 2**0.5)
        self.assertAlmostEqual(config.distance(0, 24), (4**2 + 4**2) ** 0.5)


if __name__ == "__main__":
    unittest.main()
