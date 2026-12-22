"""Empirical Q-minus-V critic gating and within-episode ranking AUC (WR-AUC).

Best-of-K critic search can actively degrade closed-loop control even when raw
within-episode AUC appears high (e.g. pick_occlusion: WR-AUC(Q) = 0.682 yet
WR-AUC(V) = 0.677, action-shuffled WR-AUC = 0.577, Bo16 = -11.8 pp).

This module implements the two-condition empirical deployment gate:
    1. Action-conditioned margin: WR-AUC(Q) - WR-AUC(V) >= min_margin
    2. Action-shuffled collapse:  WR-AUC(Q_shuffled) <= max_shuf_wr_auc
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

try:
    from sklearn.metrics import roc_auc_score as _sklearn_roc_auc_score
except ImportError:  # pragma: no cover - fallback when scikit-learn is absent
    _sklearn_roc_auc_score = None


def _roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact binary ROC-AUC with average-rank tie handling."""
    if _sklearn_roc_auc_score is not None:
        return float(_sklearn_roc_auc_score(y_true, y_score))

    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC-AUC requires at least one positive and one negative label.")

    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    # Assign 1-based average ranks to ties.
    n = len(s_sorted)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j

    sum_pos_ranks = float(np.sum(ranks[y_sorted == 1]))
    u_stat = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return float(u_stat / (n_pos * n_neg))


def _coerce_1d(values: Any, name: str, dtype: Any | None = None) -> np.ndarray:
    arr = np.asarray(values, dtype=dtype) if dtype is not None else np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D; got shape {arr.shape}")
    return arr


def _wr_auc_and_count(
    scores: np.ndarray,
    labels: np.ndarray,
    group_ids: np.ndarray,
) -> tuple[float, int]:
    """Return unweighted mean per-group ROC-AUC over mixed groups and group count."""
    s = _coerce_1d(scores, "scores", dtype=np.float64)
    y = _coerce_1d(labels, "labels", dtype=np.int64)
    g = _coerce_1d(group_ids, "group_ids")

    if not (len(s) == len(y) == len(g)):
        raise ValueError(
            f"Length mismatch: scores={len(s)}, labels={len(y)}, group_ids={len(g)}"
        )
    if len(y) > 0 and not np.all((y == 0) | (y == 1)):
        raise ValueError("labels must contain only binary values 0 and 1.")

    group_aucs: list[float] = []
    # Preserve deterministic group iteration order for arbitrary hashable/string/int IDs.
    buckets: dict[Any, list[int]] = {}
    for idx, gid in enumerate(g.tolist()):
        buckets.setdefault(gid, []).append(idx)

    for idxs in buckets.values():
        y_g = y[idxs]
        if np.any(y_g == 1) and np.any(y_g == 0):
            group_aucs.append(_roc_auc_score(y_g, s[idxs]))

    if not group_aucs:
        return float("nan"), 0
    return float(np.mean(group_aucs)), len(group_aucs)


def compute_wr_auc(
    scores: np.ndarray | Sequence[float],
    labels: np.ndarray | Sequence[int],
    group_ids: np.ndarray | Sequence[Any],
) -> float:
    """Compute within-episode / mixed-group ranking AUC (WR-AUC).

    For every group containing at least one success (``1``) and one failure
    (``0``), computes the binary ROC-AUC within that group and returns the
    unweighted mean across all mixed groups. Returns ``NaN`` if no mixed groups
    exist.
    """
    wr_auc, _ = _wr_auc_and_count(scores, labels, group_ids)
    return wr_auc


def evaluate_critic_gate(
    q_scores: np.ndarray | Sequence[float],
    v_scores: np.ndarray | Sequence[float],
    q_shuffled_scores: np.ndarray | Sequence[float],
    labels: np.ndarray | Sequence[int],
    group_ids: np.ndarray | Sequence[Any],
    min_margin: float = 0.05,
    max_shuf_wr_auc: float = 0.55,
) -> dict[str, Any]:
    """Run the Beeline critic deployment gate on held-out rollout predictions.

    A critic clears the gate (``verdict == "PASS"``) if and only if:
      1. There is at least one mixed group (containing both wins and failures).
      2. ``wr_auc_q > 0.5`` (better than chance within episodes).
      3. ``wr_auc_q - wr_auc_v >= min_margin`` (genuine action-conditioned gain
         over a matched state-only value baseline ``V``).
      4. ``wr_auc_shuffled <= max_shuf_wr_auc`` (action-shuffled predictions
         collapse near chance, ruling out state/shortcut leakage).

    Returns:
        Structured verdict dictionary containing ``verdict`` (``"PASS"`` or
        ``"FAIL"``), ``passed``, ``delta_q_minus_v``, ``wr_auc_q``,
        ``wr_auc_v``, ``wr_auc_shuffled``, overall AUCs, sample/group counts,
        and ``reasons`` (empty list on ``PASS``, failure explanations on ``FAIL``).
    """
    q = _coerce_1d(q_scores, "q_scores", dtype=np.float64)
    v = _coerce_1d(v_scores, "v_scores", dtype=np.float64)
    q_shuf = _coerce_1d(q_shuffled_scores, "q_shuffled_scores", dtype=np.float64)
    y = _coerce_1d(labels, "labels", dtype=np.int64)
    g = _coerce_1d(group_ids, "group_ids")

    if not (len(q) == len(v) == len(q_shuf) == len(y) == len(g)):
        raise ValueError(
            "All inputs must have identical length: "
            f"q={len(q)}, v={len(v)}, q_shuf={len(q_shuf)}, labels={len(y)}, group_ids={len(g)}"
        )

    wr_auc_q, n_mixed = _wr_auc_and_count(q, y, g)
    wr_auc_v, _ = _wr_auc_and_count(v, y, g)
    wr_auc_shuf, _ = _wr_auc_and_count(q_shuf, y, g)

    has_both_classes = len(y) > 0 and bool(np.any(y == 1) and np.any(y == 0))
    overall_auc_q = _roc_auc_score(y, q) if has_both_classes else float("nan")
    overall_auc_v = _roc_auc_score(y, v) if has_both_classes else float("nan")
    overall_auc_shuf = _roc_auc_score(y, q_shuf) if has_both_classes else float("nan")

    delta = (
        float(wr_auc_q - wr_auc_v)
        if not (math.isnan(wr_auc_q) or math.isnan(wr_auc_v))
        else float("nan")
    )

    reasons: list[str] = []
    if n_mixed == 0:
        reasons.append("No mixed groups (groups with both success=1 and failure=0) found.")
    else:
        if wr_auc_q <= 0.5:
            reasons.append(f"wr_auc_q={wr_auc_q:.4f} <= 0.5000 (not above chance).")
        if delta < min_margin:
            reasons.append(
                f"delta_q_minus_v={delta:+.4f} < min_margin={min_margin:.4f} "
                f"(WR-AUC(Q)={wr_auc_q:.4f} vs WR-AUC(V)={wr_auc_v:.4f}; insufficient action signal)."
            )
        if wr_auc_shuf > max_shuf_wr_auc:
            reasons.append(
                f"wr_auc_shuffled={wr_auc_shuf:.4f} > max_shuf_wr_auc={max_shuf_wr_auc:.4f} "
                "(action-shuffled critic retains non-chance shortcut signal)."
            )

    passed = len(reasons) == 0
    return {
        "verdict": "PASS" if passed else "FAIL",
        "passed": passed,
        "delta_q_minus_v": delta,
        "wr_auc_q": wr_auc_q,
        "wr_auc_v": wr_auc_v,
        "wr_auc_shuffled": wr_auc_shuf,
        "overall_auc_q": overall_auc_q,
        "overall_auc_v": overall_auc_v,
        "overall_auc_shuffled": overall_auc_shuf,
        "n_samples": int(len(y)),
        "n_mixed_groups": int(n_mixed),
        "thresholds": {
            "min_margin": float(min_margin),
            "max_shuf_wr_auc": float(max_shuf_wr_auc),
        },
        "reasons": reasons,
    }


def _load_rollout_table(
    path: Path,
    fmt: str | None,
    q_col: str,
    v_col: str,
    shuf_col: str,
    label_col: str,
    group_col: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    resolved_fmt = fmt
    if resolved_fmt is None:
        suffix = path.suffix.lower()
        if suffix == ".csv":
            resolved_fmt = "csv"
        elif suffix in {".jsonl", ".ndjson", ".json"}:
            resolved_fmt = "jsonl"
        else:
            raise ValueError(
                f"Cannot infer format from extension {path.suffix!r}; pass --format csv or --format jsonl."
            )

    rows: list[dict[str, Any]] = []
    if resolved_fmt == "csv":
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            rows.extend(reader)
    elif resolved_fmt == "jsonl":
        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                if not isinstance(obj, dict):
                    raise ValueError(f"Line {line_no} is not a JSON object.")
                rows.append(obj)
    else:
        raise ValueError(f"Unsupported format: {resolved_fmt!r}")

    if not rows:
        raise ValueError(f"No rows found in {path}")

    required = [q_col, v_col, shuf_col, label_col, group_col]
    missing = [col for col in required if col not in rows[0]]
    if missing:
        raise ValueError(f"Missing required columns {missing} in {path}; found {list(rows[0].keys())}")

    q_vals = np.array([float(r[q_col]) for r in rows], dtype=np.float64)
    v_vals = np.array([float(r[v_col]) for r in rows], dtype=np.float64)
    s_vals = np.array([float(r[shuf_col]) for r in rows], dtype=np.float64)
    y_vals = np.array([int(float(r[label_col])) for r in rows], dtype=np.int64)
    g_vals = [str(r[group_col]) for r in rows]
    return q_vals, v_vals, s_vals, y_vals, g_vals


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint ``beeline-gate`` for auditing logged critic rollouts."""
    parser = argparse.ArgumentParser(
        prog="beeline-gate",
        description="Evaluate Beeline Q-minus-V critic deployment gate on CSV/JSONL rollout logs.",
    )
    parser.add_argument("input", type=Path, help="Path to CSV or JSONL file of logged rollouts.")
    parser.add_argument("--format", choices=["csv", "jsonl"], default=None, help="Input file format.")
    parser.add_argument("--q-col", default="q_score", help="Column/key for Q(o, a) scores.")
    parser.add_argument("--v-col", default="v_score", help="Column/key for state-only V(o) scores.")
    parser.add_argument(
        "--shuf-col",
        default="q_shuffled_score",
        help="Column/key for action-shuffled Q(o, a_perm) scores.",
    )
    parser.add_argument("--label-col", default="label", help="Column/key for binary outcome (0/1).")
    parser.add_argument("--group-col", default="group_id", help="Column/key for episode/group ID.")
    parser.add_argument(
        "--min-margin",
        type=float,
        default=0.05,
        help="Minimum required WR-AUC(Q) - WR-AUC(V) margin (default: 0.05).",
    )
    parser.add_argument(
        "--max-shuf-wr-auc",
        type=float,
        default=0.55,
        help="Maximum allowed action-shuffled WR-AUC (default: 0.55).",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Return exit code 1 when the critic gate verdict is FAIL.",
    )

    args = parser.parse_args(argv)
    q_vals, v_vals, s_vals, y_vals, g_vals = _load_rollout_table(
        args.input,
        fmt=args.format,
        q_col=args.q_col,
        v_col=args.v_col,
        shuf_col=args.shuf_col,
        label_col=args.label_col,
        group_col=args.group_col,
    )
    result = evaluate_critic_gate(
        q_scores=q_vals,
        v_scores=v_vals,
        q_shuffled_scores=s_vals,
        labels=y_vals,
        group_ids=g_vals,
        min_margin=args.min_margin,
        max_shuf_wr_auc=args.max_shuf_wr_auc,
    )

    if args.as_json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Verdict:         {result['verdict']}")
        print(f"Samples:         {result['n_samples']} ({result['n_mixed_groups']} mixed groups)")
        print(f"WR-AUC(Q):       {result['wr_auc_q']:.4f}")
        print(f"WR-AUC(V):       {result['wr_auc_v']:.4f}")
        print(
            f"Delta (Q - V):   {result['delta_q_minus_v']:+.4f} "
            f"(min_margin={result['thresholds']['min_margin']:.4f})"
        )
        print(
            f"WR-AUC(shuf):    {result['wr_auc_shuffled']:.4f} "
            f"(max_shuf={result['thresholds']['max_shuf_wr_auc']:.4f})"
        )
        if result["reasons"]:
            print("Failure reasons:")
            for reason in result["reasons"]:
                print(f"  - {reason}")

    if args.strict and not result["passed"]:
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
