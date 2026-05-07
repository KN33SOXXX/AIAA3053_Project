from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from taxi_dispatch_rl.artifacts import load_policy_artifacts, save_policy_artifacts
from taxi_dispatch_rl.config import SimConfig


class ArtifactTests(unittest.TestCase):
    def test_policy_artifacts_round_trip(self) -> None:
        config = SimConfig(num_taxis=2, episode_steps=3)
        sarsa_q = np.ones((4, 25, 25), dtype=float)
        q_learning_q = np.full((4, 25, 25), 2.0, dtype=float)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "policies.npz"
            save_policy_artifacts(
                path,
                sarsa_q_table=sarsa_q,
                q_learning_q_table=q_learning_q,
                config=config,
                n_steps=1,
                seed=7,
            )
            loaded = load_policy_artifacts(path)

        self.assertEqual(loaded["sarsa_q_table"].shape, (4, 25, 25))
        self.assertEqual(loaded["q_learning_q_table"].shape, (4, 25, 25))
        self.assertEqual(loaded["metadata"]["n_steps"], 1)
        self.assertEqual(loaded["metadata"]["seed"], 7)


if __name__ == "__main__":
    unittest.main()

