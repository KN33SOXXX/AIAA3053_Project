"""Streamlit demo for taxi dispatch rollouts."""

from __future__ import annotations

import csv
import time
from pathlib import Path

import streamlit as st

from taxi_dispatch_rl.config import SimConfig
from taxi_dispatch_rl.dispatch_viz import render_trace_frame
from taxi_dispatch_rl.trace import run_policy_trace

MODEL_PATH = Path("outputs/policies.npz")
RESULTS_PATH = Path("outputs/results.csv")


def load_results() -> list[dict[str, str]]:
    if not RESULTS_PATH.exists():
        return []
    with RESULTS_PATH.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


@st.cache_data(show_spinner=False)
def cached_trace(policy: str, seed: int, steps: int, one_step_per_period: bool) -> dict:
    config = SimConfig(episode_steps=4, steps_per_period=1) if one_step_per_period else SimConfig()
    return run_policy_trace(
        config=config,
        policy_name=policy,
        model_path=MODEL_PATH,
        seed=seed,
        steps=steps,
    )


def main() -> None:
    st.set_page_config(page_title="Taxi Dispatch Demo", layout="wide")
    st.title("Taxi Dispatch Policy Demo")

    if not MODEL_PATH.exists():
        st.error("Missing outputs/policies.npz.")
        st.code("python main.py --n-steps 1", language="bash")
        return

    policy = st.sidebar.selectbox(
        "Policy",
        ["sarsa", "qlearning", "random", "stay", "greedy"],
        index=0,
    )
    seed = st.sidebar.number_input("Seed", min_value=0, value=42, step=1)
    one_step_per_period = st.sidebar.checkbox("One real step per period", value=False)
    max_steps = 4 if one_step_per_period else 96
    default_steps = 4 if one_step_per_period else 96
    steps = st.sidebar.slider("Trace steps", min_value=1, max_value=max_steps, value=default_steps)
    speed = st.sidebar.slider("Playback speed, seconds/frame", 0.1, 2.0, 0.5, 0.1)
    show_dispatch = st.sidebar.checkbox("Show dispatch arrows", value=True)
    show_passenger = st.sidebar.checkbox("Show passenger arrows", value=True)

    trace = cached_trace(policy, int(seed), int(steps), bool(one_step_per_period))
    max_frame = max(0, len(trace["frames"]) - 1)
    frame_index = st.sidebar.slider("Step", min_value=0, max_value=max_frame, value=0)
    autoplay = st.sidebar.button("Auto play once")

    left, right = st.columns([2, 1])
    image_slot = left.empty()
    metrics_slot = right.empty()

    def show_frame(idx: int) -> None:
        image = render_trace_frame(
            config=SimConfig(episode_steps=4, steps_per_period=1) if one_step_per_period else SimConfig(),
            trace=trace,
            frame_index=idx,
            show_dispatch_arrows=show_dispatch,
            show_passenger_arrows=show_passenger,
        )
        frame = trace["frames"][idx]
        image_slot.image(image, use_container_width=True)
        metrics_slot.metric("Cumulative profit", f"${frame['cumulative_profit']:.1f}")
        metrics_slot.write(
            {
                "period": frame["period_display"],
                "served_orders": frame["served_orders"],
                "total_orders": frame["total_orders"],
                "unserved_orders": frame["unserved_orders"],
                "empty_dispatches": frame["empty_dispatches"],
                "movement_distance": round(frame["movement_distance"], 2),
                "step_profit": round(frame["step_profit"], 2),
            }
        )

    if autoplay:
        for idx in range(len(trace["frames"])):
            show_frame(idx)
            time.sleep(float(speed))
    else:
        show_frame(frame_index)

    st.subheader("Cumulative Metrics")
    chart_rows = [
        {
            "step": frame["step"],
            "profit": frame["cumulative_profit"],
            "served": frame["cumulative_served"],
            "movement": frame["cumulative_movement"],
        }
        for frame in trace["frames"]
    ]
    st.line_chart(chart_rows, x="step", y=["profit", "served", "movement"])

    results = load_results()
    if results:
        st.subheader("Final Experiment Results")
        st.dataframe(results, use_container_width=True)


if __name__ == "__main__":
    main()
