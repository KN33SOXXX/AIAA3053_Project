# Taxi Dispatch Reinforcement Learning

This repository contains a reproducible tabular reinforcement learning project for a 5x5 taxi dispatch environment. It compares random dispatch, stay, greedy-demand dispatch, n-step SARSA, and Q-learning under the same demand model, reward definition, and evaluation seeds.

## Repository Layout

```text
taxi_dispatch_rl/        Python package with environment, policies, training, evaluation, and visualization code
tests/                   Unit tests for core environment behavior, artifacts, tracing, SARSA, and Q-learning
scripts/                 Optional maintenance scripts; local paths are placeholders such as path/to/your/...
docs/                    Reproduction and project documentation
main.py                  Backward-compatible wrapper for the main experiment
run_nstep_finetune.py    Backward-compatible wrapper for n-step sensitivity experiments
export_dispatch_gif.py   Backward-compatible wrapper for GIF exports
app.py                   Backward-compatible wrapper for the Streamlit demo
```

Generated experiment files are written to ignored directories such as `outputs/`, `finetune/`, and `visualizations/`.

## Installation

Use Python 3.10 or newer.

```bash
git clone https://github.com/KN33SOXXX/AIAA3053_Project.git
cd AIAA3053_Project
conda create -n aiaa3053-rl python=3.11 -y
conda activate aiaa3053-rl
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

For a minimal install without test tooling:

```bash
python -m pip install -r requirements.txt
```

## Quick Reproduction

Run the main experiment with the default deterministic seed:

```bash
python main.py --n-steps 1 --output-dir outputs
```

The installed console command is equivalent:

```bash
taxi-dispatch-run --n-steps 1 --output-dir outputs
```

Useful options:

```bash
python main.py \
  --seed 7 \
  --n-steps 1 \
  --num-taxis 20 \
  --train-episodes 3000 \
  --eval-episodes 100 \
  --output-dir path/to/your/outputs
```

`--train-episodes` is the maximum number of RL training episodes. By default, SARSA and Q-learning use periodic greedy-policy evaluation and stop early after `--convergence-patience` checks without meaningful profit improvement. Add `--fixed-train-episodes` to force the exact episode count.

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for the full reproduction protocol.

## Outputs

The main experiment writes:

- `city_grid.png`: city area-type layout.
- `demand_by_period.png`: expected demand heatmaps for the four time periods.
- `metrics_comparison.png`: service rate, empty rate, movement distance, and profit comparison.
- `results.csv`: mean and standard deviation metrics across evaluation episodes.
- `training_history.csv`: per-episode TD loss, training reward, and periodic evaluation profit.
- `training_loss.png`: training TD loss curves.
- `training_reward.png`: training reward curves.
- `policies.npz`: saved SARSA and Q-learning Q-tables for visualization.

## Visualization

Export a rollout GIF:

```bash
python export_dispatch_gif.py \
  --policy sarsa \
  --model path/to/your/outputs/policies.npz \
  --seed 42 \
  --steps 96 \
  --output path/to/your/visualizations/sarsa_dispatch.gif
```

Supported policies are `sarsa`, `qlearning`, `random`, `stay`, and `greedy`.

Run the Streamlit demo after generating `outputs/policies.npz`:

```bash
streamlit run app.py
```

## n-step Sensitivity

Run the SARSA `n` sweep:

```bash
python run_nstep_finetune.py --output-dir finetune
```

The default sweep is `n=1,2,3,4,5,6`; the best value by mean evaluation profit is written to `finetune/best_n.txt`.

## Environment and Metrics

- City: 5x5 grid with residential, work, restaurant, and unknown areas.
- Time periods: morning peak, lunch, evening peak, dinner.
- Episode: one simulated day, 96 dispatch steps, 15 minutes per step.
- Vehicle state: current time period and current grid.
- Action: dispatch target grid.
- Movement distance: Euclidean distance, `sqrt(dx^2 + dy^2)`.
- Service rate: served orders / generated orders.
- Empty rate: taxi dispatches without successful pickup / taxi dispatches.
- Profit: `40 * served_orders - movement_distance - 40`, where one episode is one day.

Training reward is aligned with final profit:

```text
40 * served_orders - 1 * movement_distance - 40 / episode_steps
```

Across one full episode, taxi rewards sum to:

```text
40 * served_orders - movement_distance - 40 * num_taxis
```

## Tests

```bash
python -m pytest
```

or, without installing `pytest`:

```bash
python -m unittest discover -s tests
```
