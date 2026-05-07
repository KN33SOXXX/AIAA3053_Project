"""Run an n-step sensitivity experiment for SARSA."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from taxi_dispatch_rl.config import SimConfig
from taxi_dispatch_rl.evaluation import evaluate_policy, summarize_metrics, write_results_csv
from taxi_dispatch_rl.policies import QGreedyPolicy
from taxi_dispatch_rl.sarsa import NStepSarsaAgent, SarsaConfig
from taxi_dispatch_rl.visualization import (
    plot_nstep_eval_metrics,
    plot_nstep_training_loss,
    plot_nstep_training_reward,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare different n values for n-step SARSA")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--n-values", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    parser.add_argument("--num-taxis", type=int, default=20)
    parser.add_argument("--episode-steps", type=int, default=96)
    parser.add_argument("--steps-per-period", type=int, default=24)
    parser.add_argument("--train-episodes", type=int, default=1500, help="maximum train episodes per n")
    parser.add_argument("--fixed-train-episodes", action="store_true")
    parser.add_argument("--min-train-episodes", type=int, default=1000)
    parser.add_argument("--convergence-window", type=int, default=100, help="episodes between greedy profit evaluations")
    parser.add_argument("--convergence-tolerance", type=float, default=0.001)
    parser.add_argument("--convergence-patience", type=int, default=5)
    parser.add_argument("--convergence-eval-episodes", type=int, default=20)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--epsilon-start", type=float, default=0.2)
    parser.add_argument("--epsilon-end", type=float, default=0.02)
    parser.add_argument("--output-dir", type=Path, default=Path("finetune"))
    return parser.parse_args()


def write_training_history(
    path: Path,
    loss_histories: dict[int, list[float]],
    reward_histories: dict[int, list[float]],
    eval_episode_histories: dict[int, list[int]],
    eval_profit_histories: dict[int, list[float]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["n_steps", "episode", "td_loss", "episode_reward", "evaluation_profit"],
        )
        writer.writeheader()
        for n_steps, losses in loss_histories.items():
            rewards = reward_histories[n_steps]
            eval_by_episode = dict(
                zip(eval_episode_histories[n_steps], eval_profit_histories[n_steps])
            )
            for episode_idx, (loss, reward) in enumerate(zip(losses, rewards), start=1):
                writer.writerow(
                    {
                        "n_steps": n_steps,
                        "episode": episode_idx,
                        "td_loss": loss,
                        "episode_reward": reward,
                        "evaluation_profit": eval_by_episode.get(episode_idx, ""),
                    }
                )


def write_training_summary(
    path: Path,
    rows: list[dict[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "n_steps",
        "trained_episodes",
        "stopped_reason",
        "final_td_loss",
        "final_episode_reward",
        "best_evaluation_profit",
        "evaluation_checks",
        "profit_mean",
        "service_rate_mean",
        "empty_rate_mean",
        "movement_distance_mean",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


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

    loss_histories: dict[int, list[float]] = {}
    reward_histories: dict[int, list[float]] = {}
    eval_episode_histories: dict[int, list[int]] = {}
    eval_profit_histories: dict[int, list[float]] = {}
    summaries = []
    summary_rows: list[dict[str, object]] = []

    eval_seeds = np.arange(args.seed * 10_000, args.seed * 10_000 + args.eval_episodes)
    for n_steps in args.n_values:
        sarsa_config = SarsaConfig(
            n_steps=n_steps,
            alpha=args.alpha,
            gamma=args.gamma,
            epsilon_start=args.epsilon_start,
            epsilon_end=args.epsilon_end,
            train_episodes=args.train_episodes,
            enable_convergence=not args.fixed_train_episodes,
            min_train_episodes=args.min_train_episodes,
            convergence_window=args.convergence_window,
            convergence_tolerance=args.convergence_tolerance,
            convergence_patience=args.convergence_patience,
            convergence_eval_episodes=args.convergence_eval_episodes,
        )
        agent = NStepSarsaAgent(
            sim_config=sim_config,
            sarsa_config=sarsa_config,
            seed=args.seed + n_steps,
        )
        q_table = agent.train(seed=args.seed * 1000 + n_steps * 100)
        loss_histories[n_steps] = agent.training_history.episode_td_loss
        reward_histories[n_steps] = agent.training_history.episode_reward
        eval_episode_histories[n_steps] = agent.training_history.evaluation_episode
        eval_profit_histories[n_steps] = agent.training_history.evaluation_profit

        policy = QGreedyPolicy(q_table=q_table, name=f"n={n_steps}")
        episodes = evaluate_policy(config=sim_config, policy=policy, seeds=eval_seeds)
        summaries.append(summarize_metrics(policy.name, episodes))
        summary_rows.append(
            {
                "n_steps": n_steps,
                "trained_episodes": len(agent.training_history.episode_reward),
                "stopped_reason": agent.training_history.stopped_reason,
                "final_td_loss": loss_histories[n_steps][-1],
                "final_episode_reward": reward_histories[n_steps][-1],
                "best_evaluation_profit": agent.training_history.best_evaluation_profit,
                "evaluation_checks": len(agent.training_history.evaluation_profit),
                "profit_mean": summaries[-1].profit_mean,
                "service_rate_mean": summaries[-1].service_rate_mean,
                "empty_rate_mean": summaries[-1].empty_rate_mean,
                "movement_distance_mean": summaries[-1].movement_distance_mean,
            }
        )

        print(
            f"n={n_steps:<2d} "
            f"episodes={len(agent.training_history.episode_reward):<4d} "
            f"stop={agent.training_history.stopped_reason:12s} "
            f"best_eval=${agent.training_history.best_evaluation_profit or 0:.1f} "
            f"service_rate={summaries[-1].service_rate_mean:.3f} "
            f"empty_rate={summaries[-1].empty_rate_mean:.3f} "
            f"movement={summaries[-1].movement_distance_mean:.1f} "
            f"profit=${summaries[-1].profit_mean:.1f} "
            f"final_loss={loss_histories[n_steps][-1]:.3f}"
        )

    write_training_history(
        output_dir / "nstep_training_history.csv",
        loss_histories=loss_histories,
        reward_histories=reward_histories,
        eval_episode_histories=eval_episode_histories,
        eval_profit_histories=eval_profit_histories,
    )
    write_results_csv(output_dir / "nstep_eval_results.csv", summaries)
    write_training_summary(output_dir / "nstep_training_summary.csv", summary_rows)
    plot_nstep_training_loss(loss_histories, output_dir / "nstep_training_loss.png")
    plot_nstep_training_reward(reward_histories, output_dir / "nstep_training_reward.png")
    plot_nstep_eval_metrics(summaries, output_dir / "nstep_eval_metrics.png")

    best_summary = max(summaries, key=lambda summary: summary.profit_mean)
    best_n = int(best_summary.policy.split("=")[1])
    with (output_dir / "best_n.txt").open("w", encoding="utf-8") as handle:
        handle.write(f"{best_n}\n")
    print(f"Best n by profit: n={best_n} profit=${best_summary.profit_mean:.1f}")

    print(f"\nWrote n-step finetune outputs to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
