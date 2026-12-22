---
license: apache-2.0
task_categories:
  - robotics
tags:
  - robotics
  - vision-language-action
  - mujoco
  - procthor
  - molmospaces
  - autonomous-rollouts
---

# Dataset Card: `AbiralS/beeline-molmospaces-rollouts`

## Dataset Summary

Autonomous rollout trajectories and house-grouped critic audit logs collected with **4B MolmoBot-DROID** across four zero-overlap MuJoCo (MolmoSpaces) manipulation regimes—**without human teleoperation**. Each episode is rolled out four times (`2` at sampling temperature `T=1.0`, `2` at `T=1.35`) to produce naturally paired winning and failing trajectories from identical initial states for within-episode critic auditing (`WR-AUC`).

Companion code and diagnostics: [`AbiralShakya/beeline-cos529`](https://github.com/AbiralShakya/beeline-cos529).

## Splits and Verified Counts

All training, validation, and test splits enforce strict **0% house overlap**:

| Regime | Benchmark | Train Houses | Locked Test Houses | Rollouts / Wins / Chunks | Critic Val Audit (`WR-AUC Q / V / Shuf`) |
|---|---|---:|---:|---|---|
| Articulated Closing (`close`) | `FrankaCloseHardBench` | 80 (249 eps) | 45 (`test45`) + 40 untouched (`obja40`) | R1: `341` wins (`1,455` chunks); R2: `873` wins; R3: `1,140` saved wins | `5,501` chunks, `71` mixed groups: **`0.733 / 0.519 / 0.504`** (`PASS`) |
| Occluded Picking (`pick_occlusion`) | `FrankaPickDroidDataGenConfig` (occlusion) | 120 (120 eps) | 68 (`test68`) | `480` rollouts, `276` wins (`57.5%` pass@1, `81.7%` pass@4, `50.8%` mixed eps) | `2,372` chunks, `55` mixed groups: **`0.682 / 0.677 / 0.577`** (`FAIL`) |
| Multi-Stage Pick-and-Place (`pnp`) | `FrankaPickandPlaceDroidMiniBench` | 122 | 55 (`test55`) | R1: `35` wins; R2 pooled: `98` wins (`1,122` chunks) | `2,004` chunks, `66` mixed groups: **`0.544 / — / 0.553`** (`FAIL`) |
| Saturated Picking (`pick`) | `FrankaPickDroid` | — | 64 (`val_dev64`) + 128 final | `71.0%` house-weighted Pick / `89.3%` Touch (`432` eps audit) | 3.5M spatial+Wrist-FK critic `0.597 < 0.630` stay-near-base |

## Per-Episode Schema

Each rollout record stores:

- `prompt` (`str`): Natural-language task instruction (e.g., `"close the dark gray refrigerator"`).
- `house_id` (`str`), `episode_id` (`str`), `temperature` (`float`, `1.0` or `1.35`): Grouping keys for zero-overlap splits and mixed-group `WR-AUC` evaluation.
- `success` (`int`, `{0, 1}`): Automatic MuJoCo binary task completion flag.
- `q_traj` (`float32[T, 8]`): Executed 7-DoF Franka joint trajectory + Robotiq gripper command in `[0, 255]`.
- `st_traj` (`float32[T, 8]`): Proprioceptive robot state at each control step.
- `replan_ts` (`int64[K]`): Replanning step indices `t0` (typically `<= 5` per episode for R1 chunk extraction).
- `exo_{t}`, `wri_{t}` (JPEG-encoded RGB): Shoulder (exocentric) and wrist camera observations at `t0 - 8` and `t0`.

Critic audit tables (`*.csv` / `*.jsonl`) consumed by `beeline-gate` contain columns:
`q_score`, `v_score`, `q_shuffled_score`, `label`, `group_id`.

## Gripper Flip Statistics (Close R1)

Auditing the `1,455` Close R1 winning chunks with `beeline.audit_gripper_flips(..., lookahead=24, thresh=64.0)` finds:
- `757 / 1,455` (`52.0%`) chunks cross threshold `64` inside `[t0, t0 + 24]`
- `560` open-to-close transitions, `197` close-to-open transitions
- `390` multi-crossing chunks (`>= 2` crossings)
- Median first-flip offset `dt = 10` steps

## Limitations

- All trajectories are generated in MuJoCo simulation (`MolmoSpaces` + `ProcTHOR` / `procthor-objaverse-val`).
- No real-world robot trajectories, force/torque traces, or human teleoperation demonstrations are included.

## License

Apache License 2.0.
