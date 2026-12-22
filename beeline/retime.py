"""Trajectory retiming, chord straightening, and gripper-flip auditing for flow VLAs.

Implements Algorithm 1 (joint piecewise arm+gripper retiming) and the controlled
mechanism ablations from:
    Abiral Shakya and Mihika Tiwari,
    "Beeline: Autonomous Generalization and Gated Critic Search for Flow VLAs" (2026).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np


def _validate_traj_inputs(
    q_traj: np.ndarray,
    st_traj: np.ndarray,
    t0: int,
    lookahead: int,
    out_len: int,
    v_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    q = np.asarray(q_traj)
    st = np.asarray(st_traj)
    if q.ndim != 2 or q.shape[0] == 0 or q.shape[1] < 2:
        raise ValueError(f"q_traj must have shape (T, D) with T>=1, D>=2; got {q.shape}")
    arm_dim = q.shape[1] - 1
    if st.ndim != 2 or st.shape[0] == 0 or st.shape[1] < arm_dim:
        raise ValueError(
            f"st_traj must have shape (T_st, >= {arm_dim}) with T_st>=1; got {st.shape}"
        )
    if t0 < 0:
        raise ValueError(f"t0 must be non-negative; got {t0}")
    if lookahead < 0:
        raise ValueError(f"lookahead must be non-negative; got {lookahead}")
    if out_len < 1:
        raise ValueError(f"out_len must be >= 1; got {out_len}")
    if v_max is not None and v_max <= 0.0:
        raise ValueError(f"v_max must be > 0; got {v_max}")
    return q, st, arm_dim


def _raw_window(q: np.ndarray, t0: int, out_len: int) -> np.ndarray:
    t_len = q.shape[0]
    idxs = [min(t0 + j, t_len - 1) for j in range(out_len)]
    return q[idxs].copy().astype(np.float32)


def beeline_piecewise_retime(
    q_traj: np.ndarray,
    st_traj: np.ndarray,
    t0: int,
    lookahead: int = 24,
    v_max: float = 0.085,
    out_len: int = 16,
    min_seg: int = 2,
    gripper_scale: float = 255.0,
) -> np.ndarray:
    """Joint piecewise arm+gripper retiming (Algorithm 1).

    Partitions ``[t0, min(t0 + lookahead, T - 1)]`` at binary gripper transitions,
    suppressing chatter shorter than ``min_seg`` steps, straightens each
    constant-gripper arm segment at per-step L_inf speed cap ``v_max``, and advances
    the gripper channel synchronously so it flips on the exact step the arm reaches
    each transition waypoint.

    Args:
        q_traj: Executed joint+gripper trajectory of shape ``(T, D)``, where the
            first ``D - 1`` columns are arm joints and the last column is the
            gripper command in ``[0, gripper_scale]``.
        st_traj: Proprioceptive state trajectory of shape ``(T_st, >= D - 1)``.
        t0: Replanning start index.
        lookahead: Forward horizon ``H`` in steps (default ``24``).
        v_max: Per-step L_inf joint speed cap in rad/step (default ``0.085``).
        out_len: Output chunk length ``L`` (default ``16``).
        min_seg: Minimum run length before a transition is registered (default ``2``).
        gripper_scale: Full-scale closed gripper value; use ``255.0`` for DROID /
            MolmoBot or ``1.0`` for unit-normalized grippers.

    Returns:
        Retimed chunk of shape ``(out_len, D)`` with dtype ``float32``.
    """
    q, st, arm_dim = _validate_traj_inputs(q_traj, st_traj, t0, lookahead, out_len, v_max=v_max)
    if min_seg < 1:
        raise ValueError(f"min_seg must be >= 1; got {min_seg}")
    if gripper_scale <= 0.0:
        raise ValueError(f"gripper_scale must be > 0; got {gripper_scale}")

    t_len = q.shape[0]
    t_end = min(t0 + lookahead, t_len - 1)
    q0 = st[min(t0, st.shape[0] - 1), :arm_dim].astype(np.float64)
    if t_end <= t0:
        return np.repeat(q[min(t0, t_len - 1)][None, :], out_len, axis=0).astype(np.float32)

    # Exact scale-equivariant threshold: equals 128.0 when gripper_scale == 255.0.
    thresh = (128.0 / 255.0) * float(gripper_scale)
    g_high = float(gripper_scale)
    g_seq = q[t0 : t_end + 1, arm_dim].astype(np.float64)
    b_seq = (g_seq > thresh).astype(np.int32)

    segs: list[tuple[int, float]] = []
    cur_start = 0
    for k in range(1, len(b_seq)):
        if b_seq[k] != b_seq[cur_start] and (k - cur_start) >= min_seg:
            segs.append((k, g_high if b_seq[cur_start] == 1 else 0.0))
            cur_start = k
    segs.append((len(b_seq) - 1, g_high if b_seq[cur_start] == 1 else 0.0))

    arm_steps: list[np.ndarray] = []
    grip_steps: list[float] = []
    p_prev = q0
    for rel_end, g_val in segs:
        p_tgt = q[t0 + rel_end, :arm_dim].astype(np.float64)
        dq = p_tgt - p_prev
        d_inf = float(np.max(np.abs(dq)))
        n_st = max(1, int(math.ceil(d_inf / v_max))) if d_inf >= 1e-4 else 1
        for s in range(1, n_st + 1):
            frac = float(s) / float(n_st)
            arm_steps.append((p_prev + frac * dq).astype(np.float32))
            grip_steps.append(g_val)
        p_prev = p_tgt

    out = np.zeros((out_len, arm_dim + 1), dtype=np.float32)
    for j in range(out_len):
        idx = min(j, len(arm_steps) - 1)
        out[j, :arm_dim] = arm_steps[idx]
        out[j, arm_dim] = grip_steps[idx]
    return out


def unclamped_chord(
    q_traj: np.ndarray,
    st_traj: np.ndarray,
    t0: int,
    lookahead: int = 24,
    v_max: float = 0.085,
    out_len: int = 16,
) -> np.ndarray:
    """Un-clamped linear arm chord from ``q0`` to ``q[t_end]`` at speed ``v_max``.

    Matches the ``fc_beeline_sl_ref`` reference arm: replaces the arm dimensions
    with a straight chord at L_inf speed ``v_max`` while keeping the raw gripper
    channel unchanged.
    """
    q, st, arm_dim = _validate_traj_inputs(q_traj, st_traj, t0, lookahead, out_len, v_max=v_max)
    raw = _raw_window(q, t0, out_len)
    q0 = st[min(t0, st.shape[0] - 1), :arm_dim].astype(np.float64)
    t_end = min(t0 + lookahead, q.shape[0] - 1)
    dq = q[t_end, :arm_dim].astype(np.float64) - q0
    dist_inf = float(np.max(np.abs(dq)))
    if dist_inf < 1e-4:
        return raw
    sn = max(1.0, dist_inf / v_max)
    out = raw.copy()
    for j in range(out_len):
        out[j, :arm_dim] = (q0 + min(1.0, float(j + 1) / sn) * dq).astype(np.float32)
    return out


def straight_orig_dur(
    q_traj: np.ndarray,
    st_traj: np.ndarray,
    t0: int,
    lookahead: int = 24,
    out_len: int = 16,
) -> np.ndarray:
    """Straight linear arm chord at the original window duration (zero speedup).

    Matches the ``fc_straight_orig_dur`` mechanism ablation: isolates path
    geometry without accelerating execution speed.
    """
    q, st, arm_dim = _validate_traj_inputs(q_traj, st_traj, t0, lookahead, out_len)
    raw = _raw_window(q, t0, out_len)
    q0 = st[min(t0, st.shape[0] - 1), :arm_dim].astype(np.float64)
    t_end = min(t0 + lookahead, q.shape[0] - 1)
    dq = q[t_end, :arm_dim].astype(np.float64) - q0
    dist_inf = float(np.max(np.abs(dq)))
    if dist_inf < 1e-4:
        return raw
    orig_dur = max(1.0, float(t_end - t0))
    out = raw.copy()
    for j in range(out_len):
        out[j, :arm_dim] = (q0 + min(1.0, float(j + 1) / orig_dur) * dq).astype(np.float32)
    return out


def raw_path_fast(
    q_traj: np.ndarray,
    st_traj: np.ndarray,
    t0: int,
    lookahead: int = 24,
    v_max: float = 0.085,
    out_len: int = 16,
) -> np.ndarray:
    """Reparameterize the exact raw arm polyline at L_inf arc-length speed ``v_max``.

    Matches the ``fc_raw_path_fast`` mechanism ablation: isolates execution speed
    while preserving the exact unstraightened joint polyline.
    """
    q, st, arm_dim = _validate_traj_inputs(q_traj, st_traj, t0, lookahead, out_len, v_max=v_max)
    raw = _raw_window(q, t0, out_len)
    q0 = st[min(t0, st.shape[0] - 1), :arm_dim].astype(np.float64)
    t_end = min(t0 + lookahead, q.shape[0] - 1)
    pts = np.vstack([q0[None], q[t0 : t_end + 1, :arm_dim].astype(np.float64)])
    d_seg = np.max(np.abs(np.diff(pts, axis=0)), axis=1)
    cum_s = np.concatenate([[0.0], np.cumsum(d_seg)])
    total_arc = float(cum_s[-1])
    if total_arc < 1e-4:
        return raw
    out = raw.copy()
    for j in range(out_len):
        s_tgt = min(total_arc, float(j + 1) * v_max)
        k = max(0, min(int(np.searchsorted(cum_s, s_tgt, side="right")) - 1, len(pts) - 2))
        seg_len = float(cum_s[k + 1] - cum_s[k])
        frac = 0.0 if seg_len < 1e-9 else max(0.0, min(1.0, (s_tgt - float(cum_s[k])) / seg_len))
        out[j, :arm_dim] = ((1.0 - frac) * pts[k] + frac * pts[k + 1]).astype(np.float32)
    return out


def naive_gripper_clamp(
    q_traj: np.ndarray,
    st_traj: np.ndarray,
    t0: int,
    lookahead: int = 24,
    v_max: float = 0.085,
    out_len: int = 16,
    thresh: float = 64.0,
) -> np.ndarray:
    """Naive first-flip gripper clamp (``fc_old_gripsafe`` baseline).

    Clamps ``t_end`` to the first step where ``|g[t] - g[t0]| > thresh``,
    straightens ``[t0, t_end]`` at ``v_max`` without retiming the gripper, and
    leaves steps ``t0 + j > t_end`` on the raw trajectory. Included to reproduce
    and inspect the hover-and-kink artifact fixed by :func:`beeline_piecewise_retime`.
    """
    q, st, arm_dim = _validate_traj_inputs(q_traj, st_traj, t0, lookahead, out_len, v_max=v_max)
    raw = _raw_window(q, t0, out_len)
    q0 = st[min(t0, st.shape[0] - 1), :arm_dim].astype(np.float64)
    t_end = min(t0 + lookahead, q.shape[0] - 1)
    g0 = float(q[min(t0, q.shape[0] - 1), arm_dim])
    for ti in range(t0 + 1, t_end + 1):
        if abs(float(q[ti, arm_dim]) - g0) > thresh:
            t_end = ti
            break
    dq = q[t_end, :arm_dim].astype(np.float64) - q0
    dist_inf = float(np.max(np.abs(dq)))
    if dist_inf < 1e-4:
        return raw
    sn = max(1.0, dist_inf / v_max)
    out = raw.copy()
    for j in range(out_len):
        if t0 + j <= t_end:
            out[j, :arm_dim] = (q0 + min(1.0, float(j + 1) / sn) * dq).astype(np.float32)
    return out


def audit_gripper_flips(
    q_trajs: Sequence[np.ndarray],
    t0s: Sequence[int | Iterable[int]],
    lookahead: int = 24,
    thresh: float = 64.0,
) -> dict[str, Any]:
    """Audit mid-window gripper transitions across replanning chunks.

    For each chunk window ``[t0, min(t0 + lookahead, T - 1)]``, detects whether
    the gripper channel crosses ``thresh`` relative to ``g[t0]``, classifies the
    first crossing direction (``open -> close`` when increasing, ``close -> open``
    when decreasing), counts multi-crossing chunks (``>= 2`` hysteresis crossings),
    and computes the median first-flip offset ``dt``.

    Args:
        q_trajs: Sequence of trajectories, each of shape ``(T_i, D)`` with
            gripper in column ``-1``.
        t0s: Either one start index ``int`` per trajectory in ``q_trajs``, or a
            sequence of start-index iterables (multiple replan steps per trajectory).
        lookahead: Forward window length ``H`` (default ``24``).
        thresh: Absolute gripper change threshold (default ``64.0`` for ``[0, 255]``;
            use ``64.0 / 255.0`` or ``0.25`` for ``[0, 1]``).

    Returns:
        Dictionary with keys ``n_chunks``, ``n_flipping``, ``flip_fraction``,
        ``n_open_to_close``, ``n_close_to_open``, ``n_multi_crossing``, and
        ``median_first_flip_dt``.
    """
    if len(q_trajs) != len(t0s):
        raise ValueError(f"q_trajs ({len(q_trajs)}) and t0s ({len(t0s)}) must have the same length")
    if lookahead < 0:
        raise ValueError(f"lookahead must be >= 0; got {lookahead}")
    if thresh < 0.0:
        raise ValueError(f"thresh must be >= 0; got {thresh}")

    n_chunks = 0
    n_flipping = 0
    n_open_to_close = 0
    n_close_to_open = 0
    n_multi_crossing = 0
    first_dts: list[int] = []

    for q_arr, t0_entry in zip(q_trajs, t0s):
        q = np.asarray(q_arr)
        if q.ndim != 2 or q.shape[0] == 0 or q.shape[1] < 2:
            raise ValueError(f"Each trajectory must have shape (T, D) with T>=1, D>=2; got {q.shape}")
        if isinstance(t0_entry, (int, np.integer)):
            starts = [int(t0_entry)]
        else:
            starts = [int(t) for t in t0_entry]

        t_len = q.shape[0]
        for t0 in starts:
            if t0 < 0 or t0 >= t_len:
                raise ValueError(f"t0={t0} out of bounds for trajectory of length {t_len}")
            n_chunks += 1
            t_end = min(t0 + lookahead, t_len - 1)
            g = q[t0 : t_end + 1, -1].astype(np.float64)
            if len(g) <= 1:
                continue

            # Hysteresis crossing counter: first flip uses |g[dt] - g[0]| > thresh;
            # subsequent crossings require reversing by > thresh from the running extremum.
            n_cross = 0
            first_dt: int | None = None
            first_dir = 0
            direction = 0
            anchor = float(g[0])

            for dt in range(1, len(g)):
                val = float(g[dt])
                if direction == 0:
                    diff = val - anchor
                    if abs(diff) > thresh:
                        n_cross = 1
                        first_dt = dt
                        direction = 1 if diff > 0.0 else -1
                        first_dir = direction
                        anchor = val
                elif direction == 1:
                    if val > anchor:
                        anchor = val
                    elif (anchor - val) > thresh:
                        n_cross += 1
                        direction = -1
                        anchor = val
                else:
                    if val < anchor:
                        anchor = val
                    elif (val - anchor) > thresh:
                        n_cross += 1
                        direction = 1
                        anchor = val

            if n_cross >= 1:
                n_flipping += 1
                assert first_dt is not None
                first_dts.append(first_dt)
                if first_dir > 0:
                    n_open_to_close += 1
                else:
                    n_close_to_open += 1
                if n_cross >= 2:
                    n_multi_crossing += 1

    return {
        "n_chunks": n_chunks,
        "n_flipping": n_flipping,
        "flip_fraction": float(n_flipping / n_chunks) if n_chunks > 0 else 0.0,
        "n_open_to_close": n_open_to_close,
        "n_close_to_open": n_close_to_open,
        "n_multi_crossing": n_multi_crossing,
        "median_first_flip_dt": float(np.median(first_dts)) if first_dts else None,
    }
