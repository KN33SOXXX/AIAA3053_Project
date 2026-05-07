from __future__ import annotations

import unittest

from taxi_dispatch_rl.config import SimConfig
from taxi_dispatch_rl.sarsa import NStepSarsaAgent, SarsaConfig


class SarsaHistoryTests(unittest.TestCase):
    def test_training_history_records_one_loss_per_episode(self) -> None:
        config = SimConfig(num_taxis=2, episode_steps=4, steps_per_period=1)
        sarsa_config = SarsaConfig(train_episodes=3, n_steps=2)
        agent = NStepSarsaAgent(config, sarsa_config, seed=5)

        q_table = agent.train(seed=50)

        self.assertEqual(q_table.shape, (4, 25, 25))
        self.assertEqual(len(agent.training_history.episode_td_loss), 3)
        self.assertEqual(len(agent.training_history.episode_reward), 3)
        self.assertTrue(all(loss >= 0 for loss in agent.training_history.episode_td_loss))
        self.assertEqual(agent.training_history.stopped_reason, "max_episodes")


if __name__ == "__main__":
    unittest.main()
