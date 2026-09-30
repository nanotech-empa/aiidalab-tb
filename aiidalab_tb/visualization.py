"""Display-only isovalue filtering and sizing of atom-centered circles."""
import numpy as np


DEFAULT_ISOVALUE = 25.0


def relative_weight_mask(weights, percent=DEFAULT_ISOVALUE):
    """Show nonzero weights at or above a percentage of the global peak.

    This is a relative isovalue, not an integrated-weight target. Apply it to
    the complete orbital before clipping its periodic cells to the viewport.
    """
    weights = np.asarray(weights, dtype=float)
    if not np.isfinite(percent) or not 0 <= percent <= 100:
        raise ValueError("Relative isovalue must be in [0, 100] percent.")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("Display weights must be finite and nonnegative.")
    if not weights.size or not np.any(weights > 0):
        return np.zeros(weights.shape, dtype=bool)
    cutoff = weights.max() * (percent / 100)
    # Include numerically equal weights at the boundary together.
    return (weights > 0) & (weights >= cutoff * (1 - 1e-12))


def weight_percent(weights, mask):
    weights = np.asarray(weights, dtype=float)
    total = weights.sum()
    return 100.0 * weights[mask].sum() / total if total > 0 else 0.0


CARBON_MARKER_AREA = 10.0
DEFAULT_CIRCLE_SCALE = 2.0


def circle_areas(weights, scale=DEFAULT_CIRCLE_SCALE, reference_max=None):
    """Matplotlib sizes in pt², with area proportional to atomic weight.

    Scale is the largest filled-circle diameter divided by a carbon marker’s
    diameter: scale=2 gives four times the carbon marker area.
    The optional reference is the maximum over the complete orbital, including
    cells outside the view, so clipping does not inflate the remaining circles.
    """
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Maximum circle size must be positive and finite.")
    weights = np.asarray(weights, dtype=float)
    maximum = (float(weights.max()) if weights.size else 0.0) if reference_max is None else float(reference_max)
    if maximum <= 0:
        return np.zeros_like(weights)
    return CARBON_MARKER_AREA * scale ** 2 * weights / maximum
