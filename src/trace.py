"""Rollout tracing for dispatch visualization."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from .artifacts import load_policy_artifacts
from .config import AREA_DISPLAY_NAMES, PERIOD_DISPLAY_NAMES, TIME_PERIODS, SimConfig
from .environment import TaxiEnv
from .policies import GreedyDemandPolicy, QGreedyPolicy, RandomDispatchPolicy, StayPolicy

PolicyName = str


def build_policy(
    policy_name: PolicyName,
    config: SimConfig,
    model_path: Path,
) -> object:
    normalized = policy_name.lower().replace("-", "").replace("_", "")
    if normalized in {"random", "randomdispatch"}:
        return RandomDispatchPolicy(config=config)
    if normalized == "stay":
        return StayPolicy()
    if normalized in {"greedy", "greedydemand"}:
        return GreedyDemandPolicy(config=config)
    artifacts = load_policy_artifacts(model_path)
    if normalized in {"sarsa", "nstepsarsa"}:
        return QGreedyPolicy(q_table=artifacts["sarsa_q_table"], name="SARSA")
    if normalized in {"qlearning", "q"}:
        return QGreedyPolicy(q_table=artifacts["q_learning_q_table"], name="Q-learning")
    raise ValueError(f"unsupported policy: {policy_name}")


def run_policy_trace(
    config: SimConfig,
    policy_name: PolicyName,
    model_path: Path = Path("outputs/policies.npz"),
    seed: int = 42,
    steps: int | None = None,
) -> dict[str, Any]:
    policy = build_policy(policy_name=policy_name, config=config, model_path=model_path)
    env = TaxiEnv(config=config, seed=seed)
    env.reset(seed=seed)
    policy_rng = np.random.default_rng(seed + 50_000)
    max_steps = min(steps if steps is not None else config.episode_steps, config.episode_steps)

    frames: list[dict[str, Any]] = []
    cumulative_profit = 0.0
    cumulative_served = 0
    cumulative_orders = 0
    cumulative_movement = 0.0

    for step_index in range(max_steps):
        if env.done:
            break
        states = env.get_states()
        period_index = env.current_period_index
        actions = policy.select_actions(states, policy_rng)
        result = env.step(actions)
        step_profit = float(result.rewards.sum())
        movement = result.dispatch_distance + result.passenger_distance

        cumulative_profit += step_profit
        cumulative_served += result.served_orders
        cumulative_orders += result.total_orders
        cumulative_movement += movement

        frames.append(
            {
                "step": step_index,
                "period": TIME_PERIODS[period_index],
                "period_display": PERIOD_DISPLAY_NAMES[TIME_PERIODS[period_index]],
                "demand_before": result.demand_before_service.astype(int).tolist(),
                "demand_after": result.demand_after_service.astype(int).tolist(),
                "taxi_events": [asdict(event) for event in result.taxi_events],
                "served_orders": result.served_orders,
                "total_orders": result.total_orders,
                "unserved_orders": result.unserved_orders,
                "empty_dispatches": result.no_pickup_dispatches,
                "dispatch_distance": result.dispatch_distance,
                "passenger_distance": result.passenger_distance,
                "movement_distance": movement,
                "step_profit": step_profit,
                "cumulative_profit": cumulative_profit,
                "cumulative_served": cumulative_served,
                "cumulative_orders": cumulative_orders,
                "cumulative_movement": cumulative_movement,
            }
        )

    return {
        "metadata": {
            "policy": policy_name,
            "seed": seed,
            "steps": len(frames),
            "grid_size": config.grid_size,
            "num_taxis": config.num_taxis,
            "area_display_names": AREA_DISPLAY_NAMES,
            "city_layout": list(config.city_layout),
        },
        "frames": frames,
        "summary": {
            "cumulative_profit": cumulative_profit,
            "cumulative_served": cumulative_served,
            "cumulative_orders": cumulative_orders,
            "cumulative_movement": cumulative_movement,
            "service_rate": cumulative_served / cumulative_orders if cumulative_orders else 0.0,
        },
    }

