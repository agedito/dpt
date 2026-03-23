from __future__ import annotations

import numpy as np


def align_scale_shift(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Least-squares scale+shift alignment: finds s,t minimising ||s·pred+t - gt||² on mask."""
    p = pred[mask].astype(np.float64)
    g = gt[mask].astype(np.float64)
    A = np.stack([p, np.ones_like(p)], axis=1)
    result, _, _, _ = np.linalg.lstsq(A, g, rcond=None)
    scale, shift = float(result[0]), float(result[1])
    return (scale * pred + shift).astype(np.float32)


def compute_metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    """
    Standard monocular depth metrics on NYU Depth v2.

    pred : float32 depth map (any scale — will be aligned to gt)
    gt   : float32 depth map in metres (from NYU NPY files)

    Returns abs_rel, rmse, delta_1, delta_2, delta_3.
    Empty dict if no valid GT pixels.
    """
    mask = gt > 0
    if mask.sum() < 10:
        return {}

    aligned = align_scale_shift(pred, gt, mask)
    aligned = np.maximum(aligned, 1e-6)

    p = aligned[mask]
    g = gt[mask]

    abs_rel = float(np.mean(np.abs(p - g) / g))
    rmse    = float(np.sqrt(np.mean((p - g) ** 2)))
    ratio   = np.maximum(p / g, g / p)
    delta1  = float(np.mean(ratio < 1.25))
    delta2  = float(np.mean(ratio < 1.25 ** 2))
    delta3  = float(np.mean(ratio < 1.25 ** 3))

    return {
        "abs_rel": round(abs_rel, 4),
        "rmse":    round(rmse,    4),
        "delta_1": round(delta1,  4),
        "delta_2": round(delta2,  4),
        "delta_3": round(delta3,  4),
    }
