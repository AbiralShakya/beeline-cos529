# Reproducing Paper Results (`Beeline: Autonomous Generalization and Gated Critic Search for Flow VLAs`)

This document maps every headline number in **Table 1**, **Table 2**, **Table 4**, and **Figure 2 (`fig10_four_regime_laws.png`)** of the paper to the exact algorithm, hyperparameters, zero-overlap house splits, and statistical protocol implemented in this repository.

## 1. Shared Backbone, LoRA, and Compute Hygiene

All experiments evaluate the publicly released 4B **MolmoBot-DROID** checkpoint (frozen Qwen3 + SigLIP2 vision-language backbone with a 36-layer DiT flow action expert) inside MuJoCo-based MolmoSpaces.

| Setting | Value |
|---|---|
| Trainable adapter | Rank-16 LoRA (`r=16`, `alpha=32`, `15.04M` params, `58 MB`) on DiT linear projections |
| Frozen components | 4B Qwen3 + SigLIP2 VLM backbone |
| Optimizer | AdamW, `lr=1e-4`, `weight_decay=1e-4`, `batch_size=16`, gradient clip `1.0` |
| Anchor regularization | Velocity KL penalty `kl_reg=0.05` against frozen base velocity (`lora.scale = 0`) |
| Full-cache hygiene | Precompute all 36-layer VLM contexts **once** in CPU RAM (`1,455` Close R1 chunks; `1,122` PnP R2 chunks; `220–300 GB` RAM) before LoRA training. Eliminates rolling-pool overfitting (`130` steps on a `256`-chunk slice depressed an earlier pooled Close reference by `9.3 pp`: `41.1%` vs `50.4%`). |
| Action retiming parameters | `lookahead=24`, `v_max=0.085` rad/step (`L_inf`), `out_len=16`, `min_seg=2`, `gripper_scale=255.0` |
| One-pass Reflow | Deterministic `10`-step ODE teacher pairs `(z, a_hat(z))`, `800` student steps, `50%` 2-step Euler grid `{0.0, 0.5}` + `50%` `U(0, 1)` (`beeline.reflow`) |
| Critic architecture | `2.1M`-parameter 2-layer cross-attention critic `Q(ctx_last, q0, a_{0:15})` trained on **unstraightened** rollout chunks (BCE + within-episode Bradley–Terry loss); matched state-only baseline `V(ctx_last, q0)` |
| Statistical protocol | `10,000`-resample paired house-cluster bootstrap for all deltas, 95% CIs, and two-sided $p$-values |

## 2. Zero-Overlap House Splits

Every split enforces strict `0%` house overlap between data collection, LoRA training, critic validation, and test evaluation:

| Regime / Split | Benchmark | Train Houses | Locked Test Houses | Paired Eval Seeds |
|---|---|---:|---:|---:|
| Articulated closing (`test45`) | `FrankaCloseHardBench` | 80 (249 eps) | **45** (78 eps/seed) | 3 (`234` eps/arm) |
| Zero-touch OOD closing (`obja40`) | `procthor-objaverse-val` | 0 (zero-touch) | **40** (41 eps/seed) | 3 (`123` eps/arm) |
| Multi-stage PnP (`test55`) | `FrankaPickandPlaceDroidMiniBench` | 122 | **55** (61 eps/seed) | 2 (`122` eps/arm) |
| Occluded picking (`test68`) | `FrankaPickDroidDataGenConfig` (occlusion) | 120 (480 rollouts) | **68** | 2 |
| Saturated picking (`val_dev64`) | `FrankaPickDroid` | — | **64** dev (+128 final) | 3 (`144` eps/seed) |

## 3. Mapping Table 1 & Figure 2(a–b): Articulated Closing (`test45` and `obja40`)

All Round-1 full-cache mechanism arms train for `1,820` steps (`bs=16`, `lr=1e-4`, `kl_reg=0.05`, `seed=20261217`) on the exact same `341` winning rollouts (`1,455` chunks, zero extra rollouts), differing **only** in the chunk target transform in `beeline.retime`:

| Paper Row / Panel | Code Function (`beeline`) | `test45` Succ (%) | `test45` Steps | `obja40` Succ (%) | `obja40` Steps |
|---|---|---:|---:|---:|---:|
| Frozen (`T=1.0` / `T=1.35`) | Base MolmoBot (`N=10`) | 25.6 / 34.1 | 58.6 / 62.0 | 37.5 / 46.7 | 48.2 / 55.2 |
| Raw RFT (R1, 341w) | Unmodified raw chunks | 29.6 | 60.1 | 37.1 | 51.7 |
| Full-cache `old_gripsafe` | `naive_gripper_clamp(..., thresh=64.0)` | 36.3 | 52.3 | — | — |
| Full-cache `straight_orig_dur` | `straight_orig_dur(..., lookahead=24)` | 39.3 | 61.2 | — | — |
| Full-cache `raw_path_fast` | `raw_path_fast(..., lookahead=24, v_max=0.085)` | 44.8 | 52.6 | — | — |
| Full-cache `piecewise_gripsafe` (Alg. 1) | `beeline_piecewise_retime(..., lookahead=24, v_max=0.085, min_seg=2)` | **45.9** | 47.4 | **55.4** | 44.6 |
| Full-cache `sl_ref` (unclamped chord) | `unclamped_chord(..., lookahead=24, v_max=0.085)` | **50.4** | 49.4 | **59.2** | 51.1 |
| R2 Beeline-SL (`N=10`, 873w) | Round-2 `unclamped_chord` distillation | 61.9 | 40.8 | 65.0 | 36.8 |
| R2 Unrectified Euler `N=1` (`K=1` / Bo16) | Base R2 LoRA with `N=1` Euler | 51.1 / — | 35.1 / — | 55.8 / 56.3 | 35.7 / 32.3 |
| R2 Reflow `N=1` (`K=1` / Bo16 `T=1.35`) | `sample_reflow_times` + `reflow_velocity_loss(..., t_noise_is_one=False)` | 58.9 / **69.3** | 35.5 / 37.5 | — / **69.2** | — / **27.6** |
| Frozen + Critic Bo16 (`T=1.35`, 0 wt. upd.) | Critic passing `evaluate_critic_gate` (`K=16`) | **52.6** | 51.9 | **54.2** | 43.1 |

Key paired bootstrap checks:
- Retiming alone (`raw_path_fast` vs Raw RFT): `+15.2 pp` (`[+8.5, +22.2]`, $p < 10^{-4}$).
- Straightening alone (`straight_orig_dur` vs Raw RFT): `+9.6 pp` (`[+3.0, +16.7]`, $p = 0.0032$).
- Combined (`sl_ref` vs Raw RFT): `+20.7 pp` (`[+12.2, +29.6]`, $p < 10^{-4}$).
- Piecewise sync vs hover-and-kink (`piecewise_gripsafe` vs `old_gripsafe`): `+9.6 pp` (`[+1.1, +18.9]`, $p = 0.0294$).
- Reflow vs unrectified Euler `N=1` on untouched `obja40` (Bo16): `+12.9 pp` (`[+0.8, +25.8]`, $p = 0.0414$).

## 4. Mapping Table 2 & Figure 2(c–d): Visually Reactive `pick_occlusion` (`test68`)

| Paper Row / Panel | Code Function / Protocol | `test68` Succ (%) | Steps | Paired $\Delta$ vs Control |
|---|---|---:|---:|---|
| Frozen `T=1.0`, `M=1` | Fresh VLM every tick | 56.6 ± 6.6 | 112.2 | — |
| Frozen `M=2 / 4 / 8 / inf` | Reuse VLM across `M` ticks | 40.4 / 25.7 / 8.8 / 5.9 | 112.2 / 127.1 / 92.6 / 110.3 | `-16.2` to `-50.7 pp` (all $p < 10^{-4}$) |
| Frozen `T=1.35` Rand16 vs Bo16 | Un-gated critic (`delta=+0.005`) | 49.3 vs **37.5** | 111.7 vs 101.5 | `-11.8 pp` (`[-19.9, -3.7]`, $p = 0.0042$) |
| R1 Raw RFT | Unmodified winning chunks (`276` wins) | **57.4** | 116.8 | — |
| R1 `occ_raw_fast` | `raw_path_fast(..., v_max=0.085)` | 40.5 | 88.8 | `-16.9 pp` (`[-27.2, -6.6]`, $p = 0.0014$) |
| R1 `occ_piecewise_sl` | `beeline_piecewise_retime(..., v_max=0.085)` | 46.3 | 106.2 | `-11.0 pp` (`[-20.6, -1.5]`, $p = 0.0354$) |
| R1 `occ_grpo_piecewise` | Offline advantage-weighted piecewise | **36.0** | 73.1 | `-21.3 pp` (`[-30.9, -11.0]`, $p < 10^{-4}$) |
| R1 PW Euler `N=1` / Reflow `N=1` | `N=1` Euler vs one-pass Reflow | 33.8 / 36.0 | 84.3 / 98.3 | `-12.5` / `-10.3 pp` vs `N=10` |

## 5. Mapping Table 4 & Figure 2(d): Empirical Critic Gate (`beeline.critic_gate`)

Run `beeline-gate <rollouts.csv|jsonl> --min-margin 0.05 --max-shuf-wr-auc 0.55` on house-grouped held-out rollout predictions:

| Task (house-grouped val) | Chunks | Mixed Groups | WR-AUC($Q$) | WR-AUC($V$) | $\Delta(Q - V)$ | Shuffled WR-AUC | Gate Verdict | Closed-Loop Bo16 $\Delta$ |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Close (`FrankaCloseHardBench`) | 5,501 | 71 | **0.733** | 0.519 | **+0.214** | 0.504 | **PASS** | `+18.5 pp` (`test45`), `+10.0 pp` (`obja40`) |
| Pick-Occlusion (`test68` train) | 2,372 | 55 | 0.682 | 0.677 | +0.005 | 0.577 | **FAIL** | `-11.8 pp` (`p=0.0042`) |
| PnP R2 (`test55` train) | 2,004 | 66 | 0.544 | — | gated off | 0.553 | **FAIL** | gated off |

## 6. Local CPU Verification (No GPU or Simulator Needed)

```bash
pip install -e ".[dev]"
pytest -q
python3 examples/quickstart_critic_gate.py
```

Full MuJoCo rollout collection and LoRA training require the MolmoBot-DROID 4B checkpoint, MolmoSpaces simulator, and an A100/B300 GPU (plus 220–300 GB CPU RAM for full VLM context caching).
