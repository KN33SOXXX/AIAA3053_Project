from __future__ import annotations

import unittest

from taxi_dispatch_rl.config import SimConfig
from taxi_dispatch_rl.q_learning import QLearningAgent
from taxi_dispatch_rl.sarsa import SarsaConfig


class QLearningTests(unittest.TestCase):
    def test_q_learning_trains_and_records_history(self) -> None:
        config = SimConfig(num_taxis=2, episode_steps=4, steps_per_period=1)
        train_config = SarsaConfig(train_episodes=3, enable_convergence=False)
        agent = QLearningAgent(config, train_config, seed=10)

        q_table = agent.train(seed=100)

        self.assertEqual(q_table.shape, (4, 25, 25))
        self.assertEqual(len(agent.training_history.episode_td_loss), 3)
        self.assertEqual(len(agent.training_history.episode_reward), 3)
        self.assertTrue(all(loss >= 0 for loss in agent.training_history.episode_td_loss))


if __name__ == "__main__":
    unittest.main()
