"""Display-only selection of sites by cumulative nonnegative weight."""
import numpy as np


def cumulative_weight_mask(weights, percent=75.0):
    """Keep largest weights until the target is reached, including boundary ties.

    Selection is performed on the full input, before any viewport clipping.
    Values are never changed or renormalized. Zero total weight selects no sites.
    """
    weights = np.asarray(weights, dtype=float)
    if not np.isfinite(percent) or not 0 < percent <= 100:
        raise ValueError("Displayed weight must be in (0, 100] percent.")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("Display weights must be finite and nonnegative.")
    if not weights.size or not np.any(weights > 0):
        return np.zeros(weights.shape, dtype=bool)
    if percent == 100:
        return weights > 0
    # Scale first to avoid overflow/underflow in the cumulative sum.
    scaled = weights / weights.max()
    ordered = np.sort(scaled.ravel())[::-1]
    total = ordered.sum()
    index = min(np.searchsorted(np.cumsum(ordered), total * percent / 100), len(ordered) - 1)
    boundary = ordered[index]
    return (scaled > 0) & (scaled >= boundary * (1 - 1e-12))


def weight_percent(weights, mask):
    weights = np.asarray(weights, dtype=float)
    total = weights.sum()
    return 100.0 * weights[mask].sum() / total if total > 0 else 0.0
