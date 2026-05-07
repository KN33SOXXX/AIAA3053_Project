from __future__ import annotations

import unittest

import numpy as np

from taxi_dispatch_rl.config import SimConfig
from taxi_dispatch_rl.trace import run_policy_trace


class TraceTests(unittest.TestCase):
    def test_trace_rollout_has_valid_demands_and_events(self) -> None:
        config = SimConfig(num_taxis=3, episode_steps=2, steps_per_period=1)
        trace = run_policy_trace(config=config, policy_name="stay", seed=11, steps=2)

        self.assertEqual(len(trace["frames"]), 2)
        for frame in trace["frames"]:
            self.assertEqual(len(frame["taxi_events"]), 3)
            demand = np.array(frame["demand_before"])
            self.assertTrue(np.issubdtype(demand.dtype, np.integer))
            for event in frame["taxi_events"]:
                for key in ("start_grid", "target_grid", "end_grid"):
                    self.assertGreaterEqual(event[key], 0)
                    self.assertLess(event[key], config.num_grids)
                if event["destination_grid"] is not None:
                    self.assertGreaterEqual(event["destination_grid"], 0)
                    self.assertLess(event["destination_grid"], config.num_grids)

    def test_one_step_per_period_trace_order(self) -> None:
        config = SimConfig(num_taxis=3, episode_steps=4, steps_per_period=1)
        trace = run_policy_trace(config=config, policy_name="stay", seed=12, steps=4)

        self.assertEqual(
            [frame["period"] for frame in trace["frames"]],
            ["morning_peak", "lunch", "evening_peak", "dinner"],
        )
        self.assertEqual([frame["step"] for frame in trace["frames"]], [0, 1, 2, 3])


if __name__ == "__main__":
    unittest.main()
