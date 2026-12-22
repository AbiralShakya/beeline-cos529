# Beeline

**Piecewise arm+gripper retiming, $Q - V$ critic gating, and one-pass Reflow for flow-matching VLAs.**

Companion code and diagnostic package for *"Beeline: Autonomous Generalization and Gated Critic Search for Flow VLAs"* (Abiral Shakya & Mihika Tiwari, Princeton University, 2026).

<p align="center">
  <img src="assets/beeline_3way_cl_te_h66_ep1183.gif" alt="Paired 3-way MuJoCo rollout on unseen ProcTHOR house cl_te_h66_ep1183" width="90%">
</p>

*Paired MuJoCo rollouts from the identical start on unseen ProcTHOR house `cl_te_h66_ep1183` ("close the dark gray refrigerator"). Left: Frozen 4B MolmoBot-DROID stalls and fails (`25.6%` on `test45`, `102 ms` at `N=10`). Center: Frozen + `0.42 ms` critic Bo16 (`0` weight updates) closes in `63` steps (`52.6%` `test45`, `54.2%` `obja40`). Right: Beeline R2 (`N=1` Reflow) + Bo16 closes in `18` steps (`69.3%` `test45`, `69.2%` at `550/hr` on untouched `obja40`).*

<p align="center">
  <img src="assets/fig10_four_regime_laws.png" alt="Four-regime empirical laws across Close, obja40, VLM caching, and critic gating" width="95%">
</p>

## Installation

Core trajectory retiming (`beeline.retime`) and critic gating (`beeline.critic_gate`, CLI `beeline-gate`) depend only on `numpy` and `scikit-learn`:

```bash
pip install "git+https://github.com/AbiralShakya/beeline-cos529.git"
# With optional PyTorch helpers (beeline.reflow):
pip install "beeline-vla[torch] @ git+https://github.com/AbiralShakya/beeline-cos529.git"
```

## 5-Line Quickstart

```python
from beeline import beeline_piecewise_retime, audit_gripper_flips, evaluate_critic_gate

chunk = beeline_piecewise_retime(q_traj, st_traj, t0=0, lookahead=24, v_max=0.085, gripper_scale=255.0)
flips = audit_gripper_flips([q_traj], [0], lookahead=24, thresh=64.0)
verdict = evaluate_critic_gate(q_scores, v_scores, q_shuffled_scores, labels, group_ids)
assert verdict["verdict"] == "PASS", verdict["reasons"]
```

Or gate a logged CSV/JSONL rollout file directly from the terminal:

```bash
beeline-gate eval_rollouts.csv --min-margin 0.05 --max-shuf-wr-auc 0.55 --strict
```

Run the self-contained CPU demo (`<5s`, synthetic data calibrated to the published Close vs. Pick-Occlusion summary metrics):

```bash
python3 examples/quickstart_critic_gate.py
```

## Verified Results: Articulated Closing (`test45` & Zero-Touch `obja40`)

Evaluated on 4B MolmoBot-DROID in MuJoCo (MolmoSpaces) with zero-overlap house splits, 3 paired seeds, full CPU caching of VLM contexts, and `10,000`-resample paired house-cluster bootstrap (`test45`: 45 ProcTHOR-10k houses; `obja40`: 40 untouched `procthor-objaverse-val` houses).

| Method | Split | $N$ | Succ (%) | Win Steps | Succ/hr | Paired $\Delta$ (95% CI) |
|---|---|---:|---:|---:|---:|---|
| Frozen (`T=1.0` / `T=1.35`) | `test45` | 10 | 25.6 / 34.1 | 58.6 / 62.0 | 113 / 155 | — / `+8.5` [`+3.7, +13.3`] |
| Frozen + Rand16 / Critic Bo16 (`T=1.35`, 0 wt. upd.) | `test45` | 10 | 34.1 / **52.6** | 56.2 / 51.9 | 155 / 274 | `+18.5` vs Rand16 ($p < 10^{-4}$) |
| Raw RFT (R1, 341 wins) | `test45` | 10 | 29.6 | 60.1 | 130 | `+4.1` vs Frozen ($p = 0.11$) |
| Full-cache `old_gripsafe` (hover-and-kink) | `test45` | 10 | 36.3 | 52.3 | 177 | `+6.7` vs Raw RFT ($p = 0.022$) |
| Full-cache `straight_orig_dur` (geometry only) | `test45` | 10 | 39.3 | 61.2 | 187 | `+9.6` vs Raw RFT ($p = 0.0032$) |
| Full-cache `raw_path_fast` (speed only) | `test45` | 10 | 44.8 | 52.6 | 228 | `+15.2` vs Raw RFT ($p < 10^{-4}$) |
| Full-cache `piecewise_gripsafe` (**Algorithm 1**) | `test45` | 10 | **45.9** | 47.4 | 233 | `+16.3` vs Raw RFT; `+9.6` vs `old_gripsafe` ($p = 0.029$) |
| Full-cache `beeline_sl_ref` (unclamped chord) | `test45` | 10 | **50.4** | 49.4 | 261 | `+20.7` vs Raw RFT ($p < 10^{-4}$) |
| R2 Beeline-SL (`873` wins) | `test45` | 10 | 61.9 | 40.8 | 388 | `+36.3` vs Frozen ($p < 10^{-4}$) |
| R2 Unrectified Euler `N=1` / Reflow `N=1` | `test45` | 1 | 51.1 / 58.9 | 35.1 / 35.5 | 284 / 367 | `-7.8` Euler vs Reflow |
| R2 Reflow `N=1` + Bo16 (`M=1` / `M=4` async VLM) | `test45` | 1 | **69.3 / 71.1** | 37.5 / 38.4 | 495 / **511** | `+43.7 / +45.6` vs Frozen ($p < 10^{-4}$) |
| Frozen (`T=1.0` / `T=1.35`) / Raw RFT R1 | `obja40` | 10 | 37.5 / 46.7 / 37.1 | 48.2 / 55.2 / 51.7 | 168 / 227 / 171 | Raw RFT: `-0.4` ($p = 0.97$) |
| R1 `piecewise_gripsafe` / R1 Beeline-SL / R2 SL | `obja40` | 10 | 55.4 / 59.2 / 65.0 | 44.6 / 51.1 / 36.8 | 314 / 340 / 455 | `+18.3` to `+27.9` vs Raw RFT ($p < 10^{-4}$) |
| R2 Unrectified Euler `N=1` + Bo16 (`T=1.35`) | `obja40` | 1 | 56.3 | 32.3 | 346 | `-12.9` vs Reflow+Bo16 ($p = 0.041$) |
| **R2 Reflow `N=1` + Bo16 (`T=1.35`)** | `obja40` | **1** | **69.2** | **27.6** | **550** | **`+31.7` vs `T=1.0`** ($p < 10^{-4}$) |

## Honest Negative Results and Failure Boundaries

Every lever in Beeline is **regime-dependent** and flips negative outside non-reactive contact pushing. Do not apply retiming, VLM caching, or Best-of-$K$ search without running the empirical diagnostics first.

| Regime / Split | Intervention | Measured Result | Paired $\Delta$ ($p$-value) | Root Cause / Gate |
|---|---|---|---|---|
| `pick_occlusion` (`test68`, 68 houses, 2 seeds) | VLM caching `M = 2 / 4 / 8 / inf` | `40.4% / 25.7% / 8.8% / 5.9%` (vs `56.6%` at `M=1`) | `-16.2` to `-50.7 pp` ($p < 10^{-4}$) | Visually reactive grasping requires per-tick visual feedback |
| `pick_occlusion` (`test68`) | `raw_path_fast` / `piecewise_sl` / `grpo_piecewise` | `40.5% / 46.3% / 36.0%` (vs `57.4%` Raw RFT) | `-16.9 / -11.0 / -21.3 pp` ($p \le 0.035$) | Compressing approach segments overshoots narrow grasp apertures |
| `pick_occlusion` (`test68`) | `N=1` Euler / Reflow | `33.8% / 36.0%` (vs `46.3%` `N=10`) | `-12.5 / -10.3 pp` ($p \le 0.041$) | Single-step integration loses fine grasp precision |
| `pick_occlusion` (`test68`) | Frozen + Critic Bo16 (`T=1.35`) | `37.5%` (vs `49.3%` Rand16) | `-11.8 pp` ($p = 0.0042$) | **Caught by gate:** `WR-AUC(Q)=0.682` vs `V=0.677` (`+0.005`), shuf `0.577` |
| Multi-stage PnP (`test55`, 55 houses, 2 seeds) | R2 full-cache Raw / Piecewise / Old-GS | `11.8% / 13.2% / 16.8%` (Frozen `5.0%`) | `+1.4 / +5.0 pp` vs Raw ($p \ge 0.23$) | Sparse signal; camera-only critic at chance (`0.544` vs `0.553` shuf) |
| Multi-stage PnP (`test55`) | One-sided NPO failure repulsion | `5.0%` | Collapsed to Frozen | Negative repulsion unstable in low-win regimes |
| Saturated Pick (`val_dev64`, 64 houses) | 3.5M spatial+Wrist-FK critic; Flow-DPO; paired LoRAs | Critic `0.597 < 0.630` base; DPO `85.5% -> 49.0%`; LoRAs flat (`65–70%` vs `67.2%`) | Null / negative | Continuation physics stochasticity accounts for `26.2%` fail rescue |

**Simulation-only scope:** All evaluations are in MuJoCo (MolmoSpaces) on 4B MolmoBot-DROID. Sim-to-real transfer, compliant contact, and tactile sensing are untested.

## Repository Layout

- `beeline/retime.py` — `beeline_piecewise_retime` (Algorithm 1), `unclamped_chord`, `raw_path_fast`, `straight_orig_dur`, `naive_gripper_clamp`, and `audit_gripper_flips`.
- `beeline/critic_gate.py` — `compute_wr_auc`, `evaluate_critic_gate`, and the `beeline-gate` CLI.
- `beeline/reflow.py` — optional PyTorch helpers `sample_reflow_times`, `reflow_interpolate`, and `reflow_velocity_loss` supporting both MolmoBot (`t: 0 -> 1`, `u = a - z`) and $\pi_{0.5}$ (`t: 1 -> 0`, `u = z - a`).
- `examples/quickstart_critic_gate.py` — `<5s` CPU demo of piecewise sync vs. hover-and-kink and Close vs. Pick-Occlusion critic gating.
- `REPRODUCE.md` — exact mapping from paper tables/figures to code, splits, and hyperparameters.
- `MODEL_CARD.md` & `DATASET_CARD.md` — Hugging Face model and dataset card drafts (`AbiralS/beeline-molmobot-loras`, `AbiralS/beeline-molmospaces-rollouts`).

## Citation

```bibtex
@misc{shakya2026beeline,
  title         = {Beeline: Autonomous Generalization and Gated Critic Search for Flow VLAs},
  author        = {Abiral Shakya and Mihika Tiwari},
  year          = {2026},
  institution   = {Princeton University},
  url           = {https://github.com/AbiralShakya/beeline-cos529}
}
```

## License

Licensed under the [Apache License 2.0](LICENSE).
