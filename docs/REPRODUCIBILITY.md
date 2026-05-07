# Reproducibility Guide

This guide describes how to reproduce the taxi dispatch reinforcement learning experiments from a fresh checkout. All paths below are relative to the repository unless they explicitly use a placeholder such as `path/to/your/...`.

## 1. Environment

Use Python 3.10 or newer.

```bash
git clone https://github.com/KN33SOXXX/AIAA3053_Project.git
cd AIAA3053_Project
conda create -n aiaa3053-rl python=3.11 -y
conda activate aiaa3053-rl
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

If you only need to run the experiments and not the tests:

```bash
python -m pip install -r requirements.txt
```

## 2. Verify the Code

```bash
python -m pytest
```

Equivalent standard-library command:

```bash
python -m unittest discover -s tests
```

## 3. Main Experiment

Run the default experiment:

```bash
python main.py --n-steps 1 --output-dir outputs
```

For a fully explicit run:

```bash
python main.py \
  --seed 7 \
  --num-taxis 20 \
  --episode-steps 96 \
  --steps-per-period 24 \
  --n-steps 1 \
  --train-episodes 3000 \
  --min-train-episodes 1000 \
  --convergence-window 100 \
  --convergence-tolerance 0.001 \
  --convergence-patience 5 \
  --convergence-eval-episodes 20 \
  --eval-episodes 100 \
  --output-dir path/to/your/outputs
```

To force the exact training length, add:

```bash
--fixed-train-episodes
```

Expected main outputs:

- `path/to/your/outputs/results.csv`
- `path/to/your/outputs/training_history.csv`
- `path/to/your/outputs/policies.npz`
- `path/to/your/outputs/city_grid.png`
- `path/to/your/outputs/demand_by_period.png`
- `path/to/your/outputs/metrics_comparison.png`
- `path/to/your/outputs/training_loss.png`
- `path/to/your/outputs/training_reward.png`

## 4. n-step Sensitivity Experiment

```bash
python run_nstep_finetune.py \
  --seed 7 \
  --n-values 1 2 3 4 5 6 \
  --num-taxis 20 \
  --episode-steps 96 \
  --steps-per-period 24 \
  --train-episodes 1500 \
  --eval-episodes 100 \
  --output-dir path/to/your/finetune
```

Expected sensitivity outputs:

- `path/to/your/finetune/nstep_training_history.csv`
- `path/to/your/finetune/nstep_eval_results.csv`
- `path/to/your/finetune/nstep_training_summary.csv`
- `path/to/your/finetune/best_n.txt`
- `path/to/your/finetune/nstep_training_loss.png`
- `path/to/your/finetune/nstep_training_reward.png`
- `path/to/your/finetune/nstep_eval_metrics.png`

## 5. Visualization

Generate the policy artifact first:

```bash
python main.py --n-steps 1 --output-dir outputs
```

Then export a GIF:

```bash
python export_dispatch_gif.py \
  --policy sarsa \
  --model path/to/your/outputs/policies.npz \
  --seed 42 \
  --steps 96 \
  --output path/to/your/visualizations/sarsa_dispatch.gif
```

For a compact one-frame-per-period visualization:

```bash
python export_dispatch_gif.py \
  --policy sarsa \
  --one-step-per-period \
  --summary-frames \
  --model path/to/your/outputs/policies.npz \
  --output path/to/your/visualizations/sarsa_period_summary.gif
```

Run the Streamlit demo:

```bash
streamlit run app.py
```

## 6. Determinism Notes

- `--seed` controls training, policy evaluation seed ranges, and generated policy artifacts.
- Evaluation uses deterministic seed sequences derived from `--seed`.
- Generated images may differ slightly across Matplotlib or operating-system font backends, but CSV metrics should be reproducible for the same Python and dependency versions.
- Experiment artifacts are intentionally ignored by git. Commit only source code, configuration, tests, and documentation unless a generated artifact is explicitly needed for a report.
