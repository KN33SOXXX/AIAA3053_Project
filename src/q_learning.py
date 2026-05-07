"""Tabular Q-learning implementation."""

from __future__ import annotations

import numpy as np

from .config import SimConfig
from .environment import TaxiEnv
from .sarsa import SarsaConfig, TrainingHistory, should_stop_by_evaluation_profit


class QLearningAgent:
    def __init__(self, sim_config: SimConfig, config: SarsaConfig, seed: int = 0) -> None:
        self.sim_config = sim_config
        self.config = config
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
        if self.config.train_episodes <= 1:
            return self.config.epsilon_end
        progress = episode / (self.config.train_episodes - 1)
        return self.config.epsilon_start + progress * (
            self.config.epsilon_end - self.config.epsilon_start
        )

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
        for episode in range(self.config.train_episodes):
            env = TaxiEnv(config=self.sim_config, seed=seed + episode)
            states = env.reset(seed=seed + episode)
            epsilon = self.epsilon_for_episode(episode)
            episode_reward = 0.0
            squared_td_error_sum = 0.0
            update_count = 0

            while not env.done:
                actions = self.select_actions(states, epsilon)
                step = env.step(actions)
                next_states = env.get_states() if not env.done else None
                episode_reward += float(step.rewards.sum())

                for taxi_idx, reward in enumerate(step.rewards):
                    period_index, grid = int(states[taxi_idx, 0]), int(states[taxi_idx, 1])
                    action = int(actions[taxi_idx])
                    current = self.q_table[period_index, grid, action]
                    if next_states is None:
                        target = float(reward)
                    else:
                        next_period, next_grid = int(next_states[taxi_idx, 0]), int(next_states[taxi_idx, 1])
                        target = float(reward) + self.config.gamma * float(
                            self.q_table[next_period, next_grid].max()
                        )
                    td_error = target - current
                    self.q_table[period_index, grid, action] = current + self.config.alpha * td_error
                    squared_td_error_sum += float(td_error * td_error)
                    update_count += 1

                states = next_states if next_states is not None else np.empty((0, 2), dtype=int)

            self.training_history.episode_td_loss.append(
                squared_td_error_sum / update_count if update_count else 0.0
            )
            self.training_history.episode_reward.append(episode_reward)

            if should_stop_by_evaluation_profit(
                history=self.training_history,
                config=self.config,
                sim_config=self.sim_config,
                q_table=self.q_table,
            ):
                self.training_history.converged_episode = episode + 1
                self.training_history.stopped_reason = "eval_profit_converged"
                break

        return self.q_table
