"""Export a taxi dispatch rollout as an animated GIF."""

from __future__ import annotations

import argparse
from pathlib import Path

from taxi_dispatch_rl.config import SimConfig
from taxi_dispatch_rl.dispatch_viz import save_trace_gif, save_trace_json
from taxi_dispatch_rl.trace import run_policy_trace


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export taxi dispatch visualization GIF")
    parser.add_argument(
        "--policy",
        choices=["sarsa", "qlearning", "random", "stay", "greedy"],
        default="sarsa",
    )
    parser.add_argument("--model", type=Path, default=Path("outputs/policies.npz"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument(
        "--one-step-per-period",
        action="store_true",
        help="Run a 4-step episode: one real environment step per time period.",
    )
    parser.add_argument(
        "--summary-frames",
        action="store_true",
        help="Keep one frame per time period: morning, lunch, evening, dinner.",
    )
    parser.add_argument("--duration-ms", type=int, default=900)
    parser.add_argument("--output", type=Path, default=Path("visualizations/sarsa_dispatch.gif"))
    parser.add_argument("--trace-output", type=Path, default=None)
    parser.add_argument("--hide-dispatch-arrows", action="store_true")
    parser.add_argument("--hide-passenger-arrows", action="store_true")
    return parser.parse_args()


def keep_period_summary_frames(trace: dict) -> dict:
    period_order = ["morning_peak", "lunch", "evening_peak", "dinner"]
    frames = []
    for period in period_order:
        period_frames = [frame for frame in trace["frames"] if frame["period"] == period]
        if period_frames:
            first_frame = period_frames[0]
            last_frame = period_frames[-1]
            taxi_events = []
            taxi_ids = sorted({event["taxi_id"] for frame in period_frames for event in frame["taxi_events"]})
            for taxi_id in taxi_ids:
                taxi_period_events = [
                    event
                    for frame in period_frames
                    for event in frame["taxi_events"]
                    if event["taxi_id"] == taxi_id
                ]
                first_event = taxi_period_events[0]
                last_event = taxi_period_events[-1]
                taxi_events.append(
                    {
                        "taxi_id": taxi_id,
                        "start_grid": first_event["start_grid"],
                        "target_grid": last_event["end_grid"],
                        "pickup_success": any(event["pickup_success"] for event in taxi_period_events),
                        "destination_grid": None,
                        "end_grid": last_event["end_grid"],
                        "empty_distance": sum(event["empty_distance"] for event in taxi_period_events),
                        "passenger_distance": sum(event["passenger_distance"] for event in taxi_period_events),
                        "reward": sum(event["reward"] for event in taxi_period_events),
                    }
                )

            demand_average = [
                round(sum(frame["demand_before"][grid] for frame in period_frames) / len(period_frames))
                for grid in range(len(first_frame["demand_before"]))
            ]
            step_profit = sum(frame["step_profit"] for frame in period_frames)
            movement_distance = sum(frame["movement_distance"] for frame in period_frames)
            dispatch_distance = sum(frame["dispatch_distance"] for frame in period_frames)
            passenger_distance = sum(frame["passenger_distance"] for frame in period_frames)
            served_orders = sum(frame["served_orders"] for frame in period_frames)
            total_orders = sum(frame["total_orders"] for frame in period_frames)
            unserved_orders = sum(frame["unserved_orders"] for frame in period_frames)
            empty_dispatches = sum(frame["empty_dispatches"] for frame in period_frames)

            frames.append(
                {
                    "step": first_frame["step"],
                    "step_label": f"{first_frame['step']}-{last_frame['step']}",
                    "period": first_frame["period"],
                    "period_display": first_frame["period_display"],
                    "demand_before": demand_average,
                    "demand_after": last_frame["demand_after"],
                    "taxi_events": taxi_events,
                    "served_orders": served_orders,
                    "total_orders": total_orders,
                    "unserved_orders": unserved_orders,
                    "empty_dispatches": empty_dispatches,
                    "dispatch_distance": dispatch_distance,
                    "passenger_distance": passenger_distance,
                    "movement_distance": movement_distance,
                    "step_profit": step_profit,
                    "cumulative_profit": last_frame["cumulative_profit"],
                    "cumulative_served": last_frame["cumulative_served"],
                    "cumulative_orders": last_frame["cumulative_orders"],
                    "cumulative_movement": last_frame["cumulative_movement"],
                    "period_summary": True,
                }
            )
    summary = dict(trace)
    summary["frames"] = frames
    summary["metadata"] = dict(trace["metadata"])
    summary["metadata"]["steps"] = len(frames)
    summary["metadata"]["summary_frames"] = True
    return summary


def main() -> None:
    args = parse_args()
    config = SimConfig(episode_steps=4, steps_per_period=1) if args.one_step_per_period else SimConfig()
    steps = 4 if args.one_step_per_period else args.steps
    try:
        trace = run_policy_trace(
            config=config,
            policy_name=args.policy,
            model_path=args.model,
            seed=args.seed,
            steps=steps,
        )
    except FileNotFoundError as exc:
        raise SystemExit(
            f"{exc}\nRun `python main.py --n-steps 1` first to generate outputs/policies.npz."
        ) from exc

    if args.summary_frames:
        trace = keep_period_summary_frames(trace)

    save_trace_gif(
        path=args.output,
        config=config,
        trace=trace,
        duration_ms=args.duration_ms,
        show_dispatch_arrows=not args.hide_dispatch_arrows,
        show_passenger_arrows=not args.hide_passenger_arrows,
    )
    if args.trace_output is not None:
        save_trace_json(args.trace_output, trace)
    print(f"Wrote GIF to {args.output.resolve()}")
    if args.trace_output is not None:
        print(f"Wrote trace JSON to {args.trace_output.resolve()}")


if __name__ == "__main__":
    main()
