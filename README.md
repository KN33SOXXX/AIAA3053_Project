# Taxi Dispatch Reinforcement Learning Project

This project simulates a 5x5 taxi dispatch system and compares:

- Random Dispatch
- Stay baseline
- Greedy-demand baseline
- n-step SARSA
- Q-learning

Each taxi only observes the current time period and its current grid. Actions are dispatch target grids. If a taxi receives an order, it moves directly to the sampled destination and waits there for the next dispatch decision.

## Environment

- City: 5x5 grid with residential, work, restaurant, and unknown areas.
- Time periods: morning peak, lunch, evening peak, dinner.
- Episode steps: 96 steps per day (episode), representing 15-minute intervals (1440 min / 96 = 15 min).
- Demand: sampled per grid as `mean + standard_normal_noise`. The sampled result is rounded to an integer and clipped at zero.
- Demand scale: controlled directly in `src/config.py`. The default demand means sum to about 20 expected citywide orders per step, matching the default `num_taxis=20`.
- Destination: sampled by origin area type and time period, then uniformly sampled among grids of the destination area type.
- Vehicle state: current time period and current grid only.
- Action: dispatch target grid.
- Movement distance: Euclidean distance, `sqrt(dx^2 + dy^2)`.

## Algorithms

Baselines:

- Random Dispatch: each taxi randomly chooses a target grid.
- Stay: each taxi stays in its current grid.
- Greedy-demand: each taxi moves to the closest grid among grids with highest expected demand for the current period.

Reinforcement learning:

- n-step SARSA: on-policy tabular control. It updates from the actual epsilon-greedy trajectory and uses the sampled action after `n` steps for bootstrapping.
- Q-learning: off-policy tabular control. It uses epsilon-greedy for exploration but bootstraps with `max_a Q(s, a)`.

Training reward is aligned with final profit:

```text
40 * served_orders - 1 * movement_distance - 40 / episode_steps
```

Across one full episode, the sum of taxi rewards equals:

```text
40 * served_orders - movement_distance - 40 * num_taxis
```

## Run

```bash
python main.py --n-steps 1
```

Useful options:

```bash
python main.py --n-steps 1 --train-episodes 1200 --eval-episodes 100 --num-taxis 20
```

`--train-episodes` is the maximum number of RL training episodes. By default,
SARSA and Q-learning stop early using periodic greedy-policy evaluation:
every `--convergence-window` episodes, the current greedy policy is evaluated
on fixed seeds, and training stops after `--convergence-patience` consecutive
checks without meaningful profit improvement. Use `--fixed-train-episodes` to
force the exact episode count.

## Outputs

The script writes these files to `outputs/`:

- `city_grid.png`: city area-type layout.
- `demand_by_period.png`: expected demand heatmaps for the four periods.
- `metrics_comparison.png`: service rate, empty rate, movement distance, and profit comparison.
- `results.csv`: mean and standard deviation metrics across evaluation episodes.
- `training_history.csv`: per-episode TD loss, training reward, and periodic evaluation profit for SARSA and Q-learning.
- `training_loss.png`: training TD loss curves.
- `training_reward.png`: training reward curves.
- `policies.npz`: saved SARSA and Q-learning Q-tables used by the visualization tools.

## Visualization

Export a rollout GIF:

```bash
python export_dispatch_gif.py --policy sarsa --model outputs/policies.npz --seed 42 --steps 96 --output visualizations/sarsa_dispatch.gif
```

Supported GIF policies are `sarsa`, `qlearning`, `random`, `stay`, and `greedy`.

For a compact four-frame demo with one actual decision step per period:

```bash
python export_dispatch_gif.py --policy sarsa --one-step-per-period --output visualizations/sarsa_episode_1_one_step_per_period.gif
```

Run the online demo:

```bash
streamlit run app.py
```

The Streamlit demo loads `outputs/policies.npz`, replays one episode with the
selected policy, and shows the taxi movements, dispatch arrows, passenger trips,
step metrics, cumulative metrics, and the final experiment comparison table.
If `outputs/policies.npz` is missing, run:

```bash
python main.py --n-steps 1
```

## n-step Finetune Experiment

Run the sensitivity experiment for different SARSA `n` values:

```bash
python run_nstep_finetune.py
```

The default sweep is `n=1,2,3,4,5,6`; the best value is selected by evaluation
profit and written to `finetune/best_n.txt`.

This writes results to `finetune/`:

- `nstep_training_history.csv`: per-episode TD loss, training reward, and periodic evaluation profit for each `n`.
- `nstep_eval_results.csv`: evaluation metrics for each `n`.
- `nstep_training_summary.csv`: convergence status and final training stats.
- `best_n.txt`: best `n` by mean evaluation profit.
- `nstep_training_loss.png`: mean squared TD error curves.
- `nstep_training_reward.png`: training reward curves.
- `nstep_eval_metrics.png`: service rate, empty rate, movement distance, and profit by `n`.

## Metrics

- Service rate: served orders / total generated orders.
- Empty rate: taxi dispatches without successful pickup / total taxi dispatches.
- Movement distance: Euclidean dispatch distance + Euclidean passenger-carrying distance.
- Profit: `40 * served_orders - 1 * movement_distance - 40`, where one episode is one day.
