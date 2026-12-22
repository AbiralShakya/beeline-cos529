"""Unit tests for beeline.retime, beeline.critic_gate, and beeline.reflow."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest

import beeline
from beeline.critic_gate import compute_wr_auc, evaluate_critic_gate, main as gate_cli_main
from beeline.retime import (
    audit_gripper_flips,
    beeline_piecewise_retime,
    naive_gripper_clamp,
    raw_path_fast,
    straight_orig_dur,
    unclamped_chord,
)


def _make_calibrated_groups(
    group_aucs: list[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct mixed 4-element groups whose exact per-group ROC-AUC equals group_aucs.

    Supports any value in {0.0, 0.25, 0.5, 0.75, 1.0} with 2 positives and 2 negatives
    per group (each positive/negative pair contributes 0.25 to ROC-AUC).
    """
    score_templates = {
        1.0: [1.0, 0.9, 0.2, 0.1],   # 4/4 pairs correct
        0.75: [1.0, 0.4, 0.6, 0.1],  # 3/4 pairs correct
        0.5: [1.0, 0.1, 0.6, 0.4],   # 2/4 pairs correct
        0.25: [0.6, 0.1, 1.0, 0.4],  # 1/4 pairs correct
        0.0: [0.2, 0.1, 1.0, 0.9],   # 0/4 pairs correct
    }
    scores: list[float] = []
    labels: list[int] = []
    groups: list[str] = []
    for gi, target_auc in enumerate(group_aucs):
        scores.extend(score_templates[target_auc])
        labels.extend([1, 1, 0, 0])
        groups.extend([f"ep_{gi:03d}"] * 4)
    return np.array(scores, dtype=np.float64), np.array(labels, dtype=np.int64), np.array(groups)


def _group_aucs_for_mean(n_groups: int, target_mean: float) -> list[float]:
    """Choose n_groups values in {0.0, 0.25, 0.5, 0.75, 1.0} matching target_mean closely."""
    total_quarters = int(round(target_mean * n_groups * 4))
    out = [0] * n_groups
    idx = 0
    while total_quarters > 0:
        if out[idx] < 4:
            out[idx] += 1
            total_quarters -= 1
        idx = (idx + 1) % n_groups
    return [q / 4.0 for q in out]


# ---------------------------------------------------------------------------
# beeline.retime tests
# ---------------------------------------------------------------------------


def test_piecewise_retime_zero_hover_and_synchronous_flip():
    """Arm reaches flip waypoint in 4 steps with zero hover and flips gripper on step 5."""
    t_len = 25
    q = np.zeros((t_len, 8), dtype=np.float32)
    st = np.zeros((t_len, 8), dtype=np.float32)

    # Segment 1 (t=0..12): slow approach with open gripper (0), net displacement 0.32 rad on joint 0
    # At v_max=0.085, ceil(0.32 / 0.085) = 4 steps cleanly without float boundary ambiguity.
    for t in range(13):
        q[t, 0] = 0.32 * (t / 12.0)
        q[t, 1] = 0.05 * math.sin(math.pi * t / 12.0)  # wandering detour
        q[t, 7] = 0.0
    # Segment 2 (t=12..24): closed gripper (255), push another 0.32 rad -> 4 steps
    for t in range(12, t_len):
        q[t, 0] = 0.32 + 0.32 * ((t - 12) / 12.0)
        q[t, 7] = 255.0
    st[:] = q

    pw = beeline_piecewise_retime(q, st, t0=0, lookahead=24, v_max=0.085, out_len=16)
    old = naive_gripper_clamp(q, st, t0=0, lookahead=24, v_max=0.085, out_len=16)

    assert pw.shape == (16, 8)
    assert pw.dtype == np.float32

    # Segment 1 takes exactly 4 steps (indices 0..3) with open gripper 0.0.
    np.testing.assert_allclose(pw[:4, 7], 0.0)
    np.testing.assert_allclose(pw[3, 0], 0.32, atol=1e-5)
    # Zero hover: step index 4 IMMEDIATELY begins segment 2 with closed gripper 255.0.
    assert pw[4, 7] == 255.0
    assert pw[4, 0] > 0.32 + 0.075
    # Segment 2 reaches final waypoint 0.64 at step index 7 and holds thereafter.
    np.testing.assert_allclose(pw[7, 0], 0.64, atol=1e-5)
    np.testing.assert_allclose(pw[4:, 7], 255.0)
    # Wandering detour on joint 1 is straightened out completely.
    np.testing.assert_allclose(pw[:, 1], 0.0, atol=1e-6)

    # Contrast with naive_gripper_clamp: it reaches 0.32 at step index 3, then hovers
    # at 0.32 across steps 4..11 while waiting for the un-retimed gripper flip at t=12!
    np.testing.assert_allclose(old[3:12, 0], 0.32, atol=1e-5)
    np.testing.assert_allclose(old[3:12, 7], 0.0)


def test_piecewise_retime_merges_single_step_chatter_glitch():
    """A 1-step bounce right after a flip is suppressed by min_seg=2."""
    t_len = 20
    q = np.zeros((t_len, 8), dtype=np.float32)
    for t in range(t_len):
        q[t, 0] = 0.04 * t
    # Flip at k=4, 1-step chatter back to 0 at k=5, then stay closed (255) for k>=6.
    q[4:, 7] = 255.0
    q[5, 7] = 0.0
    st = q.copy()

    out_merged = beeline_piecewise_retime(
        q, st, t0=0, lookahead=19, v_max=0.085, out_len=16, min_seg=2
    )
    # Count gripper transitions in output: should be exactly 1 (0 -> 255), never bouncing back.
    transitions_merged = int(np.sum(np.diff((out_merged[:, 7] > 128.0).astype(int)) != 0))
    assert transitions_merged == 1

    # With min_seg=1, the 1-step chatter creates extra back-and-forth transitions.
    out_unmerged = beeline_piecewise_retime(
        q, st, t0=0, lookahead=19, v_max=0.085, out_len=16, min_seg=1
    )
    transitions_unmerged = int(np.sum(np.diff((out_unmerged[:, 7] > 128.0).astype(int)) != 0))
    assert transitions_unmerged == 3


def test_piecewise_retime_unit_and_255_scale_equivalence():
    """gripper_scale=1.0 produces the exact same arm motion and 1/255-scaled gripper."""
    rng = np.random.default_rng(42)
    t_len = 30
    q_255 = np.zeros((t_len, 8), dtype=np.float32)
    q_255[:, :7] = np.cumsum(rng.normal(0.0, 0.03, size=(t_len, 7)), axis=0).astype(np.float32)
    q_255[:8, 7] = 10.0
    q_255[8:18, 7] = 245.0
    q_255[18:, 7] = 5.0
    st = q_255.copy()

    q_unit = q_255.copy()
    q_unit[:, 7] /= 255.0

    out_255 = beeline_piecewise_retime(q_255, st, t0=0, lookahead=24, v_max=0.085, gripper_scale=255.0)
    out_unit = beeline_piecewise_retime(q_unit, st, t0=0, lookahead=24, v_max=0.085, gripper_scale=1.0)

    np.testing.assert_allclose(out_unit[:, :7], out_255[:, :7], atol=1e-6)
    np.testing.assert_allclose(out_unit[:, 7] * 255.0, out_255[:, 7], atol=1e-6)


def test_constant_gripper_matches_unclamped_chord():
    """With constant gripper and integer d_inf / v_max, piecewise matches unclamped_chord."""
    t_len = 25
    q = np.zeros((t_len, 8), dtype=np.float32)
    # End displacement = 6 * 0.085 = 0.51 on joint 0, 0.255 on joint 2; wandering middle.
    for t in range(t_len):
        frac = t / (t_len - 1)
        q[t, 0] = 0.51 * frac
        q[t, 1] = 0.08 * math.sin(2.0 * math.pi * frac)
        q[t, 2] = 0.255 * frac
        q[t, 7] = 0.0
    st = q.copy()

    pw = beeline_piecewise_retime(q, st, t0=0, lookahead=24, v_max=0.085, out_len=16)
    chord = unclamped_chord(q, st, t0=0, lookahead=24, v_max=0.085, out_len=16)

    np.testing.assert_allclose(pw[:, :7], chord[:, :7], atol=1e-5)
    np.testing.assert_allclose(pw[:, 7], 0.0)


def test_mechanism_ablation_helpers():
    """raw_path_fast preserves raw polyline at v_max; straight_orig_dur keeps original speed."""
    t_len = 25
    q = np.zeros((t_len, 8), dtype=np.float32)
    # L-shaped polyline: move +0.24 on joint 0 (t=0..12), then +0.24 on joint 1 (t=12..24).
    for t in range(13):
        q[t, 0] = 0.24 * (t / 12.0)
    for t in range(12, t_len):
        q[t, 0] = 0.24
        q[t, 1] = 0.24 * ((t - 12) / 12.0)
    st = q.copy()

    rpf = raw_path_fast(q, st, t0=0, lookahead=24, v_max=0.08, out_len=16)
    # Reaches corner (0.24, 0.0) at step index 2 (3 * 0.08 = 0.24), then moves along joint 1.
    np.testing.assert_allclose(rpf[2, :2], [0.24, 0.0], atol=1e-5)
    np.testing.assert_allclose(rpf[5, :2], [0.24, 0.24], atol=1e-5)
    # Per-step L_inf never exceeds v_max.
    steps = np.vstack([st[0:1, :7], rpf[:, :7]])
    assert float(np.max(np.abs(np.diff(steps, axis=0)))) <= 0.08 + 1e-5

    sod = straight_orig_dur(q, st, t0=0, lookahead=24, out_len=16)
    # Diagonal chord from (0,0) to (0.24,0.24) over 24 steps -> 0.01 per step on both joints.
    np.testing.assert_allclose(sod[0, :2], [0.01, 0.01], atol=1e-6)
    np.testing.assert_allclose(sod[15, :2], [0.16, 0.16], atol=1e-6)


def test_audit_gripper_flips_exact_counts():
    """audit_gripper_flips counts open->close, close->open, multi-crossings, and median dt."""
    # Chunk 0: no flip (flat 0)
    q0 = np.zeros((30, 8), dtype=np.float32)
    # Chunk 1: smooth ramp open->close at dt=4 (single crossing, NOT multi-crossing)
    q1 = np.zeros((30, 8), dtype=np.float32)
    q1[4, 7] = 80.0
    q1[5, 7] = 170.0
    q1[6:, 7] = 255.0
    # Chunk 2: close->open at dt=10
    q2 = np.zeros((30, 8), dtype=np.float32)
    q2[:10, 7] = 255.0
    q2[10:, 7] = 0.0
    # Chunk 3: open->close at dt=6, then back close->open at dt=14 (multi-crossing!)
    q3 = np.zeros((30, 8), dtype=np.float32)
    q3[6:14, 7] = 255.0
    q3[14:, 7] = 0.0

    report = audit_gripper_flips([q0, q1, q2, q3], [0, 0, 0, 0], lookahead=24, thresh=64.0)
    assert report["n_chunks"] == 4
    assert report["n_flipping"] == 3
    assert report["flip_fraction"] == pytest.approx(0.75)
    assert report["n_open_to_close"] == 2
    assert report["n_close_to_open"] == 1
    assert report["n_multi_crossing"] == 1
    # First flip dts are [4, 10, 6] -> median is 6.0.
    assert report["median_first_flip_dt"] == pytest.approx(6.0)

    # Also verify nested t0 lists per trajectory.
    report_nested = audit_gripper_flips([q3], [[0, 10]], lookahead=24, thresh=64.0)
    assert report_nested["n_chunks"] == 2
    assert report_nested["n_flipping"] == 2
    assert report_nested["n_open_to_close"] == 1
    assert report_nested["n_close_to_open"] == 1


# ---------------------------------------------------------------------------
# beeline.critic_gate tests
# ---------------------------------------------------------------------------


def test_compute_wr_auc_exact_and_skips_unmixed():
    """WR-AUC averages per-group ROC-AUC over mixed groups only, with exact tie handling."""
    # Group A (mixed): perfect ranking -> AUC 1.0
    # Group B (mixed): tied scores -> AUC 0.5
    # Group C (all wins): skipped
    scores = [0.9, 0.1, 0.5, 0.5, 0.8, 0.2]
    labels = [1, 0, 1, 0, 1, 1]
    groups = ["A", "A", "B", "B", "C", "C"]
    assert compute_wr_auc(scores, labels, groups) == pytest.approx(0.75)


def test_critic_gate_passes_close_like_and_fails_pick_occlusion_like():
    """Gate PASSES Close-like (0.733, 0.519, 0.504) and FAILS Pick-Occ-like (0.682, 0.677, 0.577)."""
    # Close-like calibration (71 mixed groups matching Table 4 of paper)
    n_close = 71
    q_close, y_close, g_close = _make_calibrated_groups(_group_aucs_for_mean(n_close, 0.733))
    v_close, _, _ = _make_calibrated_groups(_group_aucs_for_mean(n_close, 0.519))
    shuf_close, _, _ = _make_calibrated_groups(_group_aucs_for_mean(n_close, 0.504))

    res_close = evaluate_critic_gate(q_close, v_close, shuf_close, y_close, g_close)
    assert res_close["verdict"] == "PASS"
    assert res_close["passed"] is True
    assert res_close["n_mixed_groups"] == n_close
    assert res_close["wr_auc_q"] == pytest.approx(0.733, abs=0.005)
    assert res_close["wr_auc_v"] == pytest.approx(0.519, abs=0.005)
    assert res_close["wr_auc_shuffled"] == pytest.approx(0.504, abs=0.005)
    assert res_close["delta_q_minus_v"] > 0.20
    assert res_close["reasons"] == []

    # Pick-Occlusion-like calibration (55 mixed groups matching occ_test68_digest.json)
    # 37.5 / 55 = 0.681818..., 37.25 / 55 = 0.677272..., 31.75 / 55 = 0.577272...
    n_occ = 55
    q_occ, y_occ, g_occ = _make_calibrated_groups(_group_aucs_for_mean(n_occ, 37.5 / 55.0))
    v_occ, _, _ = _make_calibrated_groups(_group_aucs_for_mean(n_occ, 37.25 / 55.0))
    shuf_occ, _, _ = _make_calibrated_groups(_group_aucs_for_mean(n_occ, 31.75 / 55.0))

    res_occ = evaluate_critic_gate(q_occ, v_occ, shuf_occ, y_occ, g_occ)
    assert res_occ["verdict"] == "FAIL"
    assert res_occ["passed"] is False
    assert res_occ["wr_auc_q"] == pytest.approx(37.5 / 55.0, abs=1e-9)
    assert res_occ["wr_auc_v"] == pytest.approx(37.25 / 55.0, abs=1e-9)
    assert res_occ["wr_auc_shuffled"] == pytest.approx(31.75 / 55.0, abs=1e-9)
    assert res_occ["delta_q_minus_v"] == pytest.approx(0.25 / 55.0, abs=1e-9)
    # Both failure conditions triggered: tiny Q-V margin AND high shuffled WR-AUC.
    assert len(res_occ["reasons"]) == 2


def test_critic_gate_cli_csv_and_jsonl(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    """CLI beeline-gate parses both CSV and JSONL and honors --json and --strict."""
    q_c, y_c, g_c = _make_calibrated_groups(_group_aucs_for_mean(20, 0.75))
    v_c, _, _ = _make_calibrated_groups(_group_aucs_for_mean(20, 0.50))
    s_c, _, _ = _make_calibrated_groups(_group_aucs_for_mean(20, 0.50))

    csv_path = tmp_path / "close_audit.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["q_score", "v_score", "q_shuffled_score", "label", "group_id"]
        )
        writer.writeheader()
        for qv, vv, sv, yv, gv in zip(q_c, v_c, s_c, y_c, g_c):
            writer.writerow(
                {
                    "q_score": qv,
                    "v_score": vv,
                    "q_shuffled_score": sv,
                    "label": int(yv),
                    "group_id": gv,
                }
            )

    rc = gate_cli_main([str(csv_path), "--json", "--strict"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdict"] == "PASS"

    # Failing JSONL
    jsonl_path = tmp_path / "occ_audit.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for qv, vv, sv, yv, gv in zip(q_c, q_c, q_c, y_c, g_c):
            f.write(
                json.dumps(
                    {
                        "q_score": float(qv),
                        "v_score": float(vv),
                        "q_shuffled_score": float(sv),
                        "label": int(yv),
                        "group_id": str(gv),
                    }
                )
                + "\n"
            )

    rc_fail = gate_cli_main([str(jsonl_path), "--json", "--strict"])
    assert rc_fail == 1
    payload_fail = json.loads(capsys.readouterr().out)
    assert payload_fail["verdict"] == "FAIL"


# ---------------------------------------------------------------------------
# beeline.reflow tests (optional torch extra)
# ---------------------------------------------------------------------------


def test_reflow_both_sign_conventions_and_action_dims():
    """sample_reflow_times and reflow_velocity_loss match MolmoBot and pi0.5 conventions."""
    torch = pytest.importorskip("torch")
    from beeline.reflow import reflow_interpolate, reflow_velocity_loss, sample_reflow_times

    gen = torch.Generator().manual_seed(123)
    t_mb = sample_reflow_times(2000, device="cpu", t_noise_is_one=False, generator=gen)
    assert t_mb.shape == (2000,)
    assert float(t_mb.min()) >= 0.0 and float(t_mb.max()) <= 1.0
    frac_grid_mb = float(((t_mb == 0.0) | (t_mb == 0.5)).float().mean())
    assert 0.45 <= frac_grid_mb <= 0.55

    t_pi = sample_reflow_times(2000, device="cpu", t_noise_is_one=True, generator=gen)
    frac_grid_pi = float(((t_pi == 1.0) | (t_pi == 0.5)).float().mean())
    assert 0.45 <= frac_grid_pi <= 0.55

    # Check interpolation endpoints under both sign conventions.
    z = torch.randn(4, 16, 32, generator=gen)
    a_hat = torch.randn(4, 16, 32, generator=gen)
    t0 = torch.zeros(4)
    t1 = torch.ones(4)
    assert torch.allclose(reflow_interpolate(z, a_hat, t0, t_noise_is_one=False), z)
    assert torch.allclose(reflow_interpolate(z, a_hat, t1, t_noise_is_one=False), a_hat)
    assert torch.allclose(reflow_interpolate(z, a_hat, t1, t_noise_is_one=True), z)
    assert torch.allclose(reflow_interpolate(z, a_hat, t0, t_noise_is_one=True), a_hat)

    # MolmoBot (t: 0 -> 1, target u = a_hat - z)
    loss_mb_exact = reflow_velocity_loss(a_hat - z, z, a_hat, t_noise_is_one=False)
    loss_mb_wrong = reflow_velocity_loss(z - a_hat, z, a_hat, t_noise_is_one=False)
    assert float(loss_mb_exact) == pytest.approx(0.0, abs=1e-7)
    assert float(loss_mb_wrong) > 1.0

    # pi0.5 (t: 1 -> 0, target u = z - a_hat)
    loss_pi_exact = reflow_velocity_loss(z - a_hat, z, a_hat, t_noise_is_one=True)
    loss_pi_wrong = reflow_velocity_loss(a_hat - z, z, a_hat, t_noise_is_one=True)
    assert float(loss_pi_exact) == pytest.approx(0.0, abs=1e-7)
    assert float(loss_pi_wrong) > 1.0

    # action_dims slicing ignores corrupted padding channels (e.g. pi0.5 32-dim padded vector).
    pred_padded = (z - a_hat).clone()
    pred_padded[..., 8:] = 999.0
    loss_sliced = reflow_velocity_loss(pred_padded, z, a_hat, t_noise_is_one=True, action_dims=8)
    assert float(loss_sliced) == pytest.approx(0.0, abs=1e-7)

    # Lazy re-export through top-level package works too.
    assert beeline.reflow_velocity_loss is reflow_velocity_loss
