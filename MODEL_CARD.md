---
license: apache-2.0
library_name: pytorch
tags:
  - robotics
  - vision-language-action
  - flow-matching
  - rectified-flow
  - lora
  - mujoco
  - molmobot
---

# Model Card: `AbiralS/beeline-molmobot-loras`

## Model Summary

Lightweight rank-16 LoRA adapters (`15.04M` trainable parameters, `58 MB` each) for the 36-layer DiT action expert of **4B MolmoBot-DROID** (Qwen3 + SigLIP2 VLM frozen), plus a `2.1M`-parameter 2-layer cross-attention verifier critic `Q(ctx_last, q0, a_{0:15})` and matched state-only baseline `V(ctx_last, q0)`.

Trained autonomously from self-collected MuJoCo (MolmoSpaces) rollouts with binary episode outcomes—no human teleoperation. Companion code: [`AbiralShakya/beeline-cos529`](https://github.com/AbiralShakya/beeline-cos529).

## Included Checkpoints (Planned Artifact Set)

| Artifact | Task / Role | Denoising $N$ | `test45` Succ (%) | `obja40` Succ (%) | Win Steps (`obja40`) |
|---|---|---:|---:|---:|---:|
| `close_r1_fc_piecewise_gripsafe.pt` | Close R1 Algorithm 1 (piecewise arm+gripper sync) | 10 | 45.9 | 55.4 | 44.6 |
| `close_r1_fc_beeline_sl_ref.pt` | Close R1 unclamped chord (`H=24`, `v_max=0.085`) | 10 | 50.4 | 59.2 | 51.1 |
| `close_r2_beeline_sl.pt` | Close R2 (`873` wins, 74/80 train houses) | 10 | 61.9 | 65.0 | 36.8 |
| `close_r2_reflow_n1.pt` | Close R2 one-pass Reflow (`N=1` / `N=2` CUDAGraph) | 1 | 58.9 (`69.3` Bo16) | — (`69.2` Bo16) | **27.6** (Bo16) |
| `close_critic_q_2m.pt` | `2.1M` cross-attention critic (`0.42 ms` on B300) | — | `+18.5 pp` Bo16 | `+10.0 pp` Bo16 | 43.1 (Frozen+Bo16) |

*Frozen MolmoBot-DROID baselines (`N=10`): `test45` = `25.6%` (`T=1.0`) / `34.1%` (`T=1.35`); zero-touch `obja40` = `37.5%` (`T=1.0`) / `46.7%` (`T=1.35`). Raw RFT R1 = `29.6%` (`test45`) / `37.1%` (`obja40`).*

## Training Configuration

- **Base model:** 4B MolmoBot-DROID (frozen VLM backbone; LoRA `r=16`, `alpha=32` on DiT action expert linear layers).
- **Optimization:** AdamW, `lr=1e-4`, `weight_decay=1e-4`, `batch_size=16`, grad clip `1.0`, anchor KL penalty `kl_reg=0.05` against frozen velocity (`lora.scale = 0`).
- **Full-cache hygiene:** All 36-layer VLM contexts precomputed once in CPU RAM (`1,455` Close R1 chunks) before training to prevent rolling-pool overfitting.
- **One-pass Reflow:** `800` steps on deterministic 10-step ODE teacher pairs `(z, a_hat(z))`, sampling `50%` on `{0.0, 0.5}` and `50%` from `U(0, 1)`.
- **Critic training:** Trained strictly on **unstraightened** rollout chunks with binary cross-entropy + within-episode Bradley–Terry ranking loss. Passes the `beeline-gate` audit on house-grouped held-out validation (`WR-AUC(Q) = 0.733`, `WR-AUC(V) = 0.519`, `Delta = +0.214`, action-shuffled `WR-AUC = 0.504`).

## Intended Use, Limitations, and Failure Modes

- **Simulation only:** Validated exclusively in MuJoCo (MolmoSpaces). Not validated for real-robot deployment, compliant force contact, or tactile feedback.
- **Task-regime boundaries:** Retiming, one-pass Reflow, VLM caching (`M > 1`), and un-gated critics **degrade** visually reactive precision grasping (`pick_occlusion` on `test68`: piecewise retiming `-11.0 pp`, `raw_path_fast` `-16.9 pp`, `M=4` caching `-30.9 pp`, un-gated Bo16 `-11.8 pp`). Always audit new task critics with `beeline-gate` before enabling Best-of-$K$.
- **Single-skill forgetting:** Loading a single-task Close LoRA reduces frozen Pick performance (`67.2% -> 40.1%`). Swap `58 MB` per-skill LoRAs by task instruction (or apply `30%` Pick replay, which restores `62.0%` Pick at `42.6%` Close).
- **Contact safety audit:** Direct gripper contact verified on `93.5–97.4%` of winning Close episodes (MuJoCo contact audit, Seed 0, `78` episodes).

## License

Apache License 2.0 (base MolmoBot-DROID weights remain governed by their upstream license).
