"""Tabular n-step SARSA implementation."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import SimConfig
from .environment import TaxiEnv


@dataclass
class SarsaConfig:
    n_steps: int = 4
    alpha: float = 0.05
    gamma: float = 0.95
    epsilon_start: float = 0.2
    epsilon_end: float = 0.01
    train_episodes: int = 3000
    enable_convergence: bool = True
    min_train_episodes: int = 1000
    convergence_window: int = 100
    convergence_tolerance: float = 0.001
    convergence_patience: int = 5
    convergence_eval_episodes: int = 20
    convergence_eval_seed: int = 90_000


@dataclass
class TrainingHistory:
    episode_td_loss: list[float] = field(default_factory=list)
    episode_reward: list[float] = field(default_factory=list)
    evaluation_episode: list[int] = field(default_factory=list)
    evaluation_profit: list[float] = field(default_factory=list)
    best_evaluation_profit: float | None = None
    no_improvement_evaluations: int = 0
    converged_episode: int | None = None
    stopped_reason: str = "max_episodes"


def select_greedy_actions(q_table: np.ndarray, states: np.ndarray) -> np.ndarray:
    q_values = q_table[states[:, 0], states[:, 1]]
    return np.argmax(q_values, axis=1).astype(int)


def evaluate_greedy_profit(
    sim_config: SimConfig,
    q_table: np.ndarray,
    seeds: np.ndarray,
) -> float:
    episode_profits = []
    for seed in seeds:
        env = TaxiEnv(config=sim_config, seed=int(seed))
        env.reset(seed=int(seed))
        profit = 0.0
        while not env.done:
            actions = select_greedy_actions(q_table, env.get_states())
            step = env.step(actions)
            profit += float(step.rewards.sum())
        episode_profits.append(profit)
    return float(np.mean(episode_profits)) if episode_profits else 0.0


def should_stop_by_evaluation_profit(
    history: TrainingHistory,
    config: SarsaConfig,
    sim_config: SimConfig,
    q_table: np.ndarray,
) -> bool:
    episodes_done = len(history.episode_reward)
    if not config.enable_convergence:
        return False
    if episodes_done < config.min_train_episodes:
        return False
    if config.convergence_window <= 0 or config.convergence_patience <= 0:
        return False
    if config.convergence_eval_episodes <= 0:
        return False
    if episodes_done % config.convergence_window != 0:
        return False

    seeds = np.arange(
        config.convergence_eval_seed,
        config.convergence_eval_seed + config.convergence_eval_episodes,
    )
    profit = evaluate_greedy_profit(sim_config=sim_config, q_table=q_table, seeds=seeds)
    history.evaluation_episode.append(episodes_done)
    history.evaluation_profit.append(profit)

    best = history.best_evaluation_profit
    if best is None:
        history.best_evaluation_profit = profit
        history.no_improvement_evaluations = 0
        return False

    tolerance = abs(best) * config.convergence_tolerance
    if profit > best + tolerance:
        history.best_evaluation_profit = profit
        history.no_improvement_evaluations = 0
        return False

    history.no_improvement_evaluations += 1
    return history.no_improvement_evaluations >= config.convergence_patience


class NStepSarsaAgent:
    def __init__(self, sim_config: SimConfig, sarsa_config: SarsaConfig, seed: int = 0) -> None:
        self.sim_config = sim_config
        self.sarsa_config = sarsa_config
        self.rng = np.random.default_rng(seed)
        self.q_table = np.zeros(
            (
                sim_config.num_periods,
                sim_config.num_grids,
                sim_config.num_grids,
            ),
            dtype=float,
        )
        self.training_history = TrainingHistory()

    def epsilon_for_episode(self, episode: int) -> float:
        if self.sarsa_config.train_episodes <= 1:
            return self.sarsa_config.epsilon_end
        progress = episode / (self.sarsa_config.train_episodes - 1)
        return (
            self.sarsa_config.epsilon_start
            + progress * (self.sarsa_config.epsilon_end - self.sarsa_config.epsilon_start)
        )

    def select_action(self, state: np.ndarray, epsilon: float) -> int:
        if self.rng.random() < epsilon:
            return int(self.rng.integers(0, self.sim_config.num_grids))
        period_index, grid = int(state[0]), int(state[1])
        values = self.q_table[period_index, grid]
        best_value = values.max()
        best_actions = np.flatnonzero(np.isclose(values, best_value))
        return int(self.rng.choice(best_actions))

    def select_actions(self, states: np.ndarray, epsilon: float) -> np.ndarray:
        q_values = self.q_table[states[:, 0], states[:, 1]]
        tie_break_noise = self.rng.random(q_values.shape) * 1e-9
        greedy_actions = np.argmax(q_values + tie_break_noise, axis=1).astype(int)
        explore_mask = self.rng.random(len(states)) < epsilon
        if np.any(explore_mask):
            greedy_actions[explore_mask] = self.rng.integers(
                0,
                self.sim_config.num_grids,
                size=int(explore_mask.sum()),
            )
        return greedy_actions

    def train(self, seed: int = 0) -> np.ndarray:
        self.training_history = TrainingHistory()
        for episode in range(self.sarsa_config.train_episodes):
            env = TaxiEnv(config=self.sim_config, seed=seed + episode)
            states = env.reset(seed=seed + episode)
            epsilon = self.epsilon_for_episode(episode)
            state_history = np.empty(
                (self.sim_config.episode_steps, self.sim_config.num_taxis, 2),
                dtype=int,
            )
            action_history = np.empty(
                (self.sim_config.episode_steps, self.sim_config.num_taxis),
                dtype=int,
            )
            reward_history = np.empty(
                (self.sim_config.episode_steps, self.sim_config.num_taxis),
                dtype=float,
            )
            step_idx = 0

            while not env.done:
                actions = self.select_actions(states, epsilon)
                step = env.step(actions)
                state_history[step_idx] = states
                action_history[step_idx] = actions
                reward_history[step_idx] = step.rewards
                step_idx += 1
                states = env.get_states() if not env.done else np.empty((0, 2), dtype=int)

            episode_loss_sum = 0.0
            episode_loss_count = 0
            for taxi_idx in range(self.sim_config.num_taxis):
                loss_sum, loss_count = self._update_from_trajectory(
                    states=state_history[:step_idx, taxi_idx],
                    actions=action_history[:step_idx, taxi_idx],
                    rewards=reward_history[:step_idx, taxi_idx],
                )
                episode_loss_sum += loss_sum
                episode_loss_count += loss_count

            self.training_history.episode_td_loss.append(
                episode_loss_sum / episode_loss_count if episode_loss_count else 0.0
            )
            self.training_history.episode_reward.append(float(reward_history[:step_idx].sum()))

            if should_stop_by_evaluation_profit(
                history=self.training_history,
                config=self.sarsa_config,
                sim_config=self.sim_config,
                q_table=self.q_table,
            ):
                self.training_history.converged_episode = episode + 1
                self.training_history.stopped_reason = "eval_profit_converged"
                break

        return self.q_table

    def _update_from_trajectory(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
    ) -> tuple[float, int]:
        horizon = len(rewards)
        n_steps = self.sarsa_config.n_steps
        gamma = self.sarsa_config.gamma
        squared_td_error_sum = 0.0
        update_count = 0

        for t in range(horizon):
            end = min(t + n_steps, horizon)
            discounted_return = 0.0
            for k in range(t, end):
                discounted_return += (gamma ** (k - t)) * rewards[k]
            if t + n_steps < horizon:
                bootstrap_state = states[t + n_steps]
                bootstrap_action = actions[t + n_steps]
                discounted_return += (gamma**n_steps) * self.q_table[
                    int(bootstrap_state[0]),
                    int(bootstrap_state[1]),
                    int(bootstrap_action),
                ]

            period_index, grid = int(states[t, 0]), int(states[t, 1])
            action = int(actions[t])
            current = self.q_table[period_index, grid, action]
            td_error = discounted_return - current
            self.q_table[period_index, grid, action] = current + self.sarsa_config.alpha * (
                td_error
            )
            squared_td_error_sum += float(td_error * td_error)
            update_count += 1

        return squared_td_error_sum, update_count
