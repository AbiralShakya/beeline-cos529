"""Beeline: trajectory retiming, critic gating, and Reflow utilities for flow VLAs."""

from __future__ import annotations

from beeline.critic_gate import compute_wr_auc, evaluate_critic_gate
from beeline.retime import (
    audit_gripper_flips,
    beeline_piecewise_retime,
    naive_gripper_clamp,
    raw_path_fast,
    straight_orig_dur,
    unclamped_chord,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "audit_gripper_flips",
    "beeline_piecewise_retime",
    "compute_wr_auc",
    "evaluate_critic_gate",
    "naive_gripper_clamp",
    "raw_path_fast",
    "reflow_interpolate",
    "reflow_velocity_loss",
    "sample_reflow_times",
    "straight_orig_dur",
    "unclamped_chord",
]


def __getattr__(name: str):
    if name in {"sample_reflow_times", "reflow_interpolate", "reflow_velocity_loss"}:
        from beeline import reflow

        return getattr(reflow, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
