"""Run taxi dispatch experiments."""

from __future__ import annotations

import argparse
from pathlib import Path
import csv

import numpy as np

from taxi_dispatch_rl.artifacts import save_policy_artifacts
from taxi_dispatch_rl.config import SimConfig
from taxi_dispatch_rl.evaluation import evaluate_policy, summarize_metrics, write_results_csv
from taxi_dispatch_rl.policies import GreedyDemandPolicy, QGreedyPolicy, RandomDispatchPolicy, StayPolicy
from taxi_dispatch_rl.q_learning import QLearningAgent
from taxi_dispatch_rl.sarsa import NStepSarsaAgent, SarsaConfig
from taxi_dispatch_rl.visualization import (
    plot_city_grid,
    plot_demand_by_period,
    plot_metrics_comparison,
    plot_nstep_training_loss,
    plot_nstep_training_reward,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Taxi dispatch n-step SARSA experiment")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--num-taxis", type=int, default=20)
    parser.add_argument("--episode-steps", type=int, default=96)
    parser.add_argument("--steps-per-period", type=int, default=24)
    parser.add_argument("--n-steps", type=int, default=4)
    parser.add_argument("--train-episodes", type=int, default=3000, help="maximum RL train episodes")
    parser.add_argument("--fixed-train-episodes", action="store_true")
    parser.add_argument("--min-train-episodes", type=int, default=1000)
    parser.add_argument("--convergence-window", type=int, default=100, help="episodes between greedy profit evaluations")
    parser.add_argument("--convergence-tolerance", type=float, default=0.001)
    parser.add_argument("--convergence-patience", type=int, default=5)
    parser.add_argument("--convergence-eval-episodes", type=int, default=20)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    return parser.parse_args()


def write_training_history(
    path: Path,
    rows: list[dict[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "algorithm",
                "n_steps",
                "episode",
                "td_loss",
                "episode_reward",
                "evaluation_profit",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def build_training_rows(
    algorithm: str,
    n_steps: int | str,
    losses: list[float],
    rewards: list[float],
    evaluation_episodes: list[int],
    evaluation_profits: list[float],
) -> list[dict[str, object]]:
    eval_by_episode = dict(zip(evaluation_episodes, evaluation_profits))
    return [
        {
            "algorithm": algorithm,
            "n_steps": n_steps,
            "episode": episode_idx,
            "td_loss": loss,
            "episode_reward": reward,
            "evaluation_profit": eval_by_episode.get(episode_idx, ""),
        }
        for episode_idx, (loss, reward) in enumerate(zip(losses, rewards), start=1)
    ]


def main() -> None:
    args = parse_args()
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    sim_config = SimConfig(
        num_taxis=args.num_taxis,
        episode_steps=args.episode_steps,
        steps_per_period=args.steps_per_period,
    )
    sim_config.validate()

    sarsa_config = SarsaConfig(
        n_steps=args.n_steps,
        train_episodes=args.train_episodes,
        enable_convergence=not args.fixed_train_episodes,
        min_train_episodes=args.min_train_episodes,
        convergence_window=args.convergence_window,
        convergence_tolerance=args.convergence_tolerance,
        convergence_patience=args.convergence_patience,
        convergence_eval_episodes=args.convergence_eval_episodes,
    )
    sarsa_agent = NStepSarsaAgent(sim_config=sim_config, sarsa_config=sarsa_config, seed=args.seed)
    sarsa_q_table = sarsa_agent.train(seed=args.seed * 1000)

    q_learning_agent = QLearningAgent(
        sim_config=sim_config,
        config=sarsa_config,
        seed=args.seed + 1_000,
    )
    q_learning_q_table = q_learning_agent.train(seed=args.seed * 2000)
    save_policy_artifacts(
        output_dir / "policies.npz",
        sarsa_q_table=sarsa_q_table,
        q_learning_q_table=q_learning_q_table,
        config=sim_config,
        n_steps=args.n_steps,
        seed=args.seed,
    )

    policies = [
        RandomDispatchPolicy(config=sim_config),
        StayPolicy(),
        GreedyDemandPolicy(config=sim_config),
        QGreedyPolicy(q_table=sarsa_q_table, name=f"n-step SARSA (n={args.n_steps})"),
        QGreedyPolicy(q_table=q_learning_q_table, name="Q-learning"),
    ]

    eval_seeds = np.arange(args.seed * 10_000, args.seed * 10_000 + args.eval_episodes)
    summaries = []
    for policy in policies:
        episodes = evaluate_policy(config=sim_config, policy=policy, seeds=eval_seeds)
        summaries.append(summarize_metrics(policy.name, episodes))

    write_results_csv(output_dir / "results.csv", summaries)
    training_rows = []
    training_rows.extend(
        build_training_rows(
            "n-step SARSA",
            args.n_steps,
            sarsa_agent.training_history.episode_td_loss,
            sarsa_agent.training_history.episode_reward,
            sarsa_agent.training_history.evaluation_episode,
            sarsa_agent.training_history.evaluation_profit,
        )
    )
    training_rows.extend(
        build_training_rows(
            "Q-learning",
            "1-step max",
            q_learning_agent.training_history.episode_td_loss,
            q_learning_agent.training_history.episode_reward,
            q_learning_agent.training_history.evaluation_episode,
            q_learning_agent.training_history.evaluation_profit,
        )
    )
    write_training_history(output_dir / "training_history.csv", training_rows)
    plot_city_grid(sim_config, output_dir / "city_grid.png")
    plot_demand_by_period(sim_config, output_dir / "demand_by_period.png")
    plot_metrics_comparison(summaries, output_dir / "metrics_comparison.png")
    plot_nstep_training_loss(
        {
            args.n_steps: sarsa_agent.training_history.episode_td_loss,
            0: q_learning_agent.training_history.episode_td_loss,
        },
        output_dir / "training_loss.png",
    )
    plot_nstep_training_reward(
        {
            args.n_steps: sarsa_agent.training_history.episode_reward,
            0: q_learning_agent.training_history.episode_reward,
        },
        output_dir / "training_reward.png",
    )

    print("Policy comparison")
    print("-----------------")
    print(
        f"SARSA n={args.n_steps}, trained_episodes={len(sarsa_agent.training_history.episode_reward)}, "
        f"stop={sarsa_agent.training_history.stopped_reason}, "
        f"best_eval_profit=${sarsa_agent.training_history.best_evaluation_profit or 0:.1f}"
    )
    print(
        f"Q-learning, trained_episodes={len(q_learning_agent.training_history.episode_reward)}, "
        f"stop={q_learning_agent.training_history.stopped_reason}, "
        f"best_eval_profit=${q_learning_agent.training_history.best_evaluation_profit or 0:.1f}"
    )
    for summary in summaries:
        print(
            f"{summary.policy:16s} "
            f"service_rate={summary.service_rate_mean:.3f}±{summary.service_rate_std:.3f} "
            f"empty_rate={summary.empty_rate_mean:.3f}±{summary.empty_rate_std:.3f} "
            f"movement={summary.movement_distance_mean:.1f}±{summary.movement_distance_std:.1f} "
            f"profit=${summary.profit_mean:.1f}±{summary.profit_std:.1f}"
        )
    print(f"\nWrote outputs to {output_dir.resolve()}")
    print(f"Saved policy artifact to {(output_dir / 'policies.npz').resolve()}")


if __name__ == "__main__":
    main()
