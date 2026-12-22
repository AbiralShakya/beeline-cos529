"""Minimal PyTorch helpers for one-pass flow rectification (Reflow).

Supports both standard flow-matching time conventions used by open flow VLAs:
  - MolmoBot convention (``t_noise_is_one=False``):
      Integrates ``t: 0 -> 1`` from Gaussian noise ``z`` at ``t=0`` to action ``a_hat`` at ``t=1``.
      ``x_t = (1 - t) * z + t * a_hat``, target velocity ``u = a_hat - z``,
      2-step Euler grid ``{0.0, 0.5}``.
  - pi0 / pi0.5 convention (``t_noise_is_one=True``):
      Integrates ``t: 1 -> 0`` from Gaussian noise ``z`` at ``t=1`` to action ``a_hat`` at ``t=0``.
      ``x_t = t * z + (1 - t) * a_hat``, target velocity ``u = z - a_hat``,
      2-step Euler grid ``{1.0, 0.5}``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

try:
    import torch
    from torch import Tensor
except ImportError as exc:  # pragma: no cover - optional extra guard
    raise ImportError(
        "beeline.reflow requires PyTorch. Install with: pip install 'beeline-vla[torch]'"
    ) from exc


def sample_reflow_times(
    batch_size: int,
    device: torch.device | str | None = None,
    t_noise_is_one: bool = False,
    dtype: torch.dtype = torch.float32,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Sample one-pass Reflow timesteps: 50% 2-step Euler grid + 50% U(0, 1).

    Args:
        batch_size: Number of timesteps to sample.
        device: Target PyTorch device.
        t_noise_is_one: If ``False`` (MolmoBot, ``t: 0 -> 1``), the 2-step Euler
            grid is ``{0.0, 0.5}``. If ``True`` (pi0.5, ``t: 1 -> 0``), the 2-step
            Euler grid is ``{1.0, 0.5}``.
        dtype: Floating-point dtype of the returned tensor (default ``torch.float32``).
        generator: Optional ``torch.Generator`` for deterministic sampling.

    Returns:
        1D tensor of shape ``(batch_size,)`` with values in ``[0, 1]``.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1; got {batch_size}")

    use_grid = torch.rand((batch_size,), device=device, generator=generator) < 0.5
    grid_vals = torch.tensor(
        [1.0, 0.5] if t_noise_is_one else [0.0, 0.5],
        device=device,
        dtype=dtype,
    )
    grid_idx = torch.randint(0, 2, (batch_size,), device=device, generator=generator)
    grid_t = grid_vals[grid_idx]
    cont_t = torch.rand((batch_size,), device=device, dtype=dtype, generator=generator)
    return torch.where(use_grid, grid_t, cont_t)


def reflow_interpolate(
    z: Tensor,
    a_hat: Tensor,
    t: Tensor,
    t_noise_is_one: bool = False,
) -> Tensor:
    """Compute straight-line Reflow interpolation ``x_t`` between ``z`` and ``a_hat``.

    Args:
        z: Noise tensor of shape ``(B, ...)``.
        a_hat: Teacher ODE endpoint action tensor matching ``z.shape``.
        t: Timestep tensor of shape ``(B,)`` (broadcast along trailing dimensions).
        t_noise_is_one: ``False`` for ``x_t = (1 - t) * z + t * a_hat`` (MolmoBot),
            ``True`` for ``x_t = t * z + (1 - t) * a_hat`` (pi0.5).
    """
    if z.shape != a_hat.shape:
        raise ValueError(f"z shape {tuple(z.shape)} must match a_hat shape {tuple(a_hat.shape)}")
    t_b = t.to(device=z.device, dtype=z.dtype).reshape((z.shape[0],) + (1,) * (z.ndim - 1))
    if t_noise_is_one:
        return t_b * z + (1.0 - t_b) * a_hat
    return (1.0 - t_b) * z + t_b * a_hat


def reflow_velocity_loss(
    pred_v: Tensor,
    z: Tensor,
    a_hat: Tensor,
    t_noise_is_one: bool = False,
    action_dims: int | slice | Sequence[int] | None = None,
    reduction: str = "mean",
) -> Tensor:
    """Compute squared-error Reflow velocity matching loss.

    Args:
        pred_v: Predicted velocity tensor of shape ``(B, ..., D)``.
        z: Initial Gaussian noise tensor matching ``a_hat.shape``.
        a_hat: Deterministic teacher ODE action tensor matching ``z.shape``.
        t_noise_is_one: ``False`` for MolmoBot (``u = a_hat - z``),
            ``True`` for pi0.5 (``u = z - a_hat``).
        action_dims: Optional trailing-dimension selector for padded action spaces
            (e.g. ``action_dims=7`` slices ``[..., :7]``).
        reduction: ``"mean"`` (default), ``"sum"``, or ``"none"``.

    Returns:
        Scalar loss tensor (for ``"mean"``/``"sum"``) or elementwise squared error
        tensor (for ``"none"``).
    """
    if z.shape != a_hat.shape:
        raise ValueError(f"z shape {tuple(z.shape)} must match a_hat shape {tuple(a_hat.shape)}")

    target_v = (z - a_hat) if t_noise_is_one else (a_hat - z)

    if action_dims is not None:
        selector: Any = slice(None, action_dims) if isinstance(action_dims, int) else action_dims
        pred_v = pred_v[..., selector]
        target_v = target_v[..., selector]

    if pred_v.shape != target_v.shape:
        raise ValueError(
            f"pred_v shape {tuple(pred_v.shape)} must match target velocity shape {tuple(target_v.shape)}"
        )

    sq_err = (pred_v - target_v).pow(2)
    if reduction == "mean":
        return sq_err.mean()
    if reduction == "sum":
        return sq_err.sum()
    if reduction == "none":
        return sq_err
    raise ValueError(f"reduction must be 'mean', 'sum', or 'none'; got {reduction!r}")
