# Project Structure

The repository is organized so the research code can be installed, tested, and run from a fresh clone.

```text
taxi_dispatch_rl/
  artifacts.py           Save and load trained Q-table artifacts
  config.py              City layout, demand model, reward/economy settings
  dispatch_viz.py        Trace rendering and GIF export helpers
  environment.py         Taxi dispatch simulator
  evaluation.py          Episode rollout and metric aggregation
  experiment.py          Main SARSA vs Q-learning experiment CLI
  export_dispatch_gif.py GIF export CLI
  nstep_finetune.py      SARSA n-step sensitivity CLI
  policies.py            Baselines and greedy Q-table policy
  q_learning.py          Q-learning agent
  sarsa.py               n-step SARSA agent and convergence logic
  streamlit_app.py       Interactive visualization demo
  trace.py               Policy rollout tracing
  visualization.py       Static plots for reports

tests/                   Unit tests
scripts/                 Optional maintenance scripts with path/to/your/... placeholders
docs/                    Reproduction and maintenance docs
```

Root-level files such as `main.py`, `run_nstep_finetune.py`, `export_dispatch_gif.py`, and `app.py` are compatibility wrappers. The implementation lives inside `taxi_dispatch_rl/`.
