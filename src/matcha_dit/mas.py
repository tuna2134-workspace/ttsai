from __future__ import annotations

import numpy as np
import torch

try:
    import numba

    _HAVE_NUMBA = True
except ImportError:  # pragma: no cover - fallback path
    numba = None
    _HAVE_NUMBA = False


def _mas_core(score: np.ndarray, tx: int, ty: int) -> np.ndarray:
    """Run monotonic alignment DP on a single (tx, ty) score matrix.

    score has shape [tx, ty] (higher is better). Returns the binary alignment
    path with shape [tx, ty].
    """
    path = np.zeros((tx, ty), dtype=np.int64)
    if tx == 0 or ty == 0:
        return path

    neg_inf = -1e30
    dp = np.full((tx, ty), neg_inf, dtype=np.float64)
    dp[0, 0] = score[0, 0]

    # Only i <= j is reachable: every text token must be aligned to at least
    # one mel frame, and transitions either consume a mel frame (i, j-1) or
    # both a text token and a mel frame (i-1, j-1).
    for j in range(1, ty):
        dp[0, j] = dp[0, j - 1] + score[0, j]
        max_i = tx - 1 if tx - 1 < j else j
        for i in range(1, max_i + 1):
            if i == j:
                dp[i, j] = dp[i - 1, j - 1] + score[i, j]
            else:
                stay = dp[i, j - 1]
                advance = dp[i - 1, j - 1]
                prev = stay if stay >= advance else advance
                dp[i, j] = prev + score[i, j]

    # Backtrack from the end position (tx - 1, ty - 1).
    i = tx - 1
    j = ty - 1
    while i > 0 or j > 0:
        path[i, j] = 1
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        elif dp[i, j - 1] >= dp[i - 1, j - 1]:
            j -= 1
        else:
            i -= 1
            j -= 1
    path[0, 0] = 1
    return path


if _HAVE_NUMBA:
    _mas_core_jit = numba.njit(cache=True)(_mas_core)
else:
    _mas_core_jit = _mas_core


def monotonic_align(neg_cent: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Compute the exact monotonic alignment path for each batch item.

    Args:
        neg_cent: [B, T_text, T_mel] log-likelihood scores (higher is better).
        mask: [B, T_text, T_mel] valid-pair mask (1 / True for valid).

    Returns:
        Binary alignment path [B, T_text, T_mel] on neg_cent's device and dtype.
    """
    if neg_cent.dim() != 3:
        raise ValueError(f"neg_cent must be 3D, got shape {tuple(neg_cent.shape)}")
    if mask.shape != neg_cent.shape:
        raise ValueError(
            f"mask shape {tuple(mask.shape)} must match neg_cent shape "
            f"{tuple(neg_cent.shape)}"
        )

    b_size, t_text, t_mel = neg_cent.shape
    out = torch.zeros_like(neg_cent)

    scores_np = neg_cent.detach().to("cpu", torch.float64).numpy()
    mask_np = mask.detach().to("cpu").numpy().astype(bool)

    for b in range(b_size):
        m = mask_np[b]
        # Number of valid text rows and mel columns. Padding is assumed to be
        # trailing, so counting valid rows/columns yields the valid lengths.
        row_valid = m.any(axis=1)
        col_valid = m.any(axis=0)
        tx = int(row_valid.sum())
        ty = int(col_valid.sum())
        if tx == 0 or ty == 0:
            continue

        # Special case: more text tokens than mel frames cannot be aligned
        # one-to-one. Clamp the active text steps to the mel length.
        if tx > ty:
            tx = ty

        score = scores_np[b, :tx, :ty]
        path = _mas_core_jit(score, tx, ty)
        out[b, :tx, :ty] = torch.from_numpy(path).to(
            device=neg_cent.device, dtype=neg_cent.dtype
        )

    return out
