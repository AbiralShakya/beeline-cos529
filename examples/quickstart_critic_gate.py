#!/usr/bin/env python3
"""CPU quickstart (<5s): piecewise arm+gripper retiming & Q-minus-V critic gating.

NOTE: This standalone example uses SYNTHETIC trajectories and SYNTHETIC
mixed-episode critic scores calibrated to reproduce the exact summary metrics
published in the paper (Close vs. Pick-Occlusion). No simulator or GPU required.
"""

from __future__ import annotations

import math

import numpy as np

from beeline.critic_gate import evaluate_critic_gate
from beeline.retime import (
    audit_gripper_flips,
    beeline_piecewise_retime,
    naive_gripper_clamp,
)


def demo_piecewise_retiming() -> None:
    print("=" * 72)
    print("1. Piecewise Arm+Gripper Retiming (Algorithm 1) vs. Naive Gripper Clamp")
    print("=" * 72)

    # Synthetic 8-DoF articulated-closing rollout (7 arm joints + gripper in [0, 255]):
    # - Steps 0..12: slow meandering approach (0.32 rad net) with gripper open (0)
    # - Step 12: gripper closes (255), with a 1-step sensor chatter glitch at step 13
    # - Steps 12..24: slow push-to-close (0.32 rad net) with gripper closed (255)
    t_len = 25
    q = np.zeros((t_len, 8), dtype=np.float32)
    for t in range(13):
        q[t, 0] = 0.32 * (t / 12.0)
        q[t, 1] = 0.06 * math.sin(math.pi * t / 12.0)  # lateral wander
        q[t, 7] = 0.0
    for t in range(12, t_len):
        q[t, 0] = 0.32 + 0.32 * ((t - 12) / 12.0)
        q[t, 1] = 0.04 * math.sin(math.pi * (t - 12) / 12.0)
        q[t, 7] = 255.0
    q[13, 7] = 0.0  # 1-step chatter glitch right after flip
    st = q.copy()

    audit = audit_gripper_flips([q], [0], lookahead=24, thresh=64.0)
    print(
        f"Gripper audit (H=24): flip_fraction={audit['flip_fraction']:.2f}, "
        f"open->close={audit['n_open_to_close']}, multi_crossing={audit['n_multi_crossing']}, "
        f"median_first_flip_dt={audit['median_first_flip_dt']}"
    )

    naive = naive_gripper_clamp(q, st, t0=0, lookahead=24, v_max=0.085, out_len=16)
    pw = beeline_piecewise_retime(q, st, t0=0, lookahead=24, v_max=0.085, out_len=16, min_seg=2)

    # Count hover dead-time steps before the flip in each method (arm movement < 1e-4 while open).
    naive_arm_steps = np.max(np.abs(np.diff(np.vstack([st[0:1, :7], naive[:, :7]]), axis=0)), axis=1)
    pw_arm_steps = np.max(np.abs(np.diff(np.vstack([st[0:1, :7], pw[:, :7]]), axis=0)), axis=1)
    naive_hover = int(np.sum((naive[:, 7] < 128.0) & (naive_arm_steps < 1e-4)))
    pw_hover = int(np.sum((pw[:, 7] < 128.0) & (pw_arm_steps < 1e-4)))

    print("\nStep | Naive Clamp (q0, grip) | Piecewise Sync (q0, grip)")
    print("-" * 58)
    for j in range(14):
        print(
            f"  {j:2d} | ({naive[j, 0]:.3f}, {naive[j, 7]:5.1f})        | "
            f"({pw[j, 0]:.3f}, {pw[j, 7]:5.1f})"
        )
    print(
        f"\nPre-flip hover dead-time steps: naive={naive_hover} (hover-and-kink), "
        f"piecewise={pw_hover} (synchronous flip at step 4, glitch merged)."
    )


def _synthetic_audit_data(
    n_mixed_groups: int,
    target_wr_q: float,
    target_wr_v: float,
    target_wr_shuf: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic synthetic mixed-episode predictions calibrated to target WR-AUCs."""
    templates = {
        4: [1.0, 0.9, 0.2, 0.1],  # group AUC = 1.00
        3: [1.0, 0.4, 0.6, 0.1],  # group AUC = 0.75
        2: [1.0, 0.1, 0.6, 0.4],  # group AUC = 0.50
        1: [0.6, 0.1, 1.0, 0.4],  # group AUC = 0.25
        0: [0.2, 0.1, 1.0, 0.9],  # group AUC = 0.00
    }

    def build_scores(target_mean: float) -> np.ndarray:
        quarters = int(round(target_mean * n_mixed_groups * 4))
        bins = [0] * n_mixed_groups
        i = 0
        while quarters > 0:
            if bins[i] < 4:
                bins[i] += 1
                quarters -= 1
            i = (i + 1) % n_mixed_groups
        vals: list[float] = []
        for b in bins:
            vals.extend(templates[b])
        return np.array(vals, dtype=np.float64)

    q = build_scores(target_wr_q)
    v = build_scores(target_wr_v)
    shuf = build_scores(target_wr_shuf)
    y = np.tile([1, 1, 0, 0], n_mixed_groups).astype(np.int64)
    g = np.repeat([f"ep_{i:03d}" for i in range(n_mixed_groups)], 4)
    return q, v, shuf, y, g


def demo_critic_gate() -> None:
    print("\n" + "=" * 72)
    print("2. Empirical Q-minus-V Critic Gate [SYNTHETIC DEMO calibrated to paper]")
    print("=" * 72)

    # Calibrated to published Table 4 / occ_test68_digest.json summary metrics:
    # - Close:          WR-AUC(Q)=0.733, WR-AUC(V)=0.519, Shuf=0.504 -> Bo16 +18.5 pp
    # - Pick-Occlusion: WR-AUC(Q)=0.682, WR-AUC(V)=0.677, Shuf=0.577 -> Bo16 -11.8 pp
    scenarios = [
        ("Articulated Close (calibrated: Q=0.733, V=0.519, shuf=0.504)", 71, 0.733, 0.519, 0.504),
        (
            "Pick-Occlusion    (calibrated: Q=0.682, V=0.677, shuf=0.577)",
            55,
            37.5 / 55.0,
            37.25 / 55.0,
            31.75 / 55.0,
        ),
    ]

    for title, n_grp, t_q, t_v, t_s in scenarios:
        q, v, shuf, y, g = _synthetic_audit_data(n_grp, t_q, t_v, t_s)
        verdict = evaluate_critic_gate(q, v, shuf, y, g, min_margin=0.05, max_shuf_wr_auc=0.55)
        print(f"\n[{title}]")
        print(
            f"  Verdict: {verdict['verdict']} | "
            f"WR-AUC(Q)={verdict['wr_auc_q']:.3f} | "
            f"WR-AUC(V)={verdict['wr_auc_v']:.3f} | "
            f"Delta(Q-V)={verdict['delta_q_minus_v']:+.3f} | "
            f"WR-AUC(shuf)={verdict['wr_auc_shuffled']:.3f}"
        )
        for reason in verdict["reasons"]:
            print(f"  Reason:  {reason}")


if __name__ == "__main__":
    demo_piecewise_retiming()
    demo_critic_gate()
