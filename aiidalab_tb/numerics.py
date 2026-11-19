"""Pure numerical helpers shared unchanged by the local app and native worker."""

from typing import Optional

import numpy as np


def spin_resolved_bands(model, k_vec=None):
    """Diagonalize collinear spin blocks explicitly, including at degeneracies."""
    h = np.asarray(model.hamiltonian(**({"k_pts": k_vec} if k_vec is not None else {})))
    if not model.spinful:
        raise ValueError("Spin-resolved bands require a spinful model.")
    if np.max(np.abs(h[..., :, 0, :, 1])) > 1e-12:
        raise ValueError("Spin mixing is present; separate up/down bands are not defined.")
    return np.linalg.eigvalsh(h[..., :, 0, :, 0]), np.linalg.eigvalsh(h[..., :, 1, :, 1])


def get_state_vector(model, band_index: int, k_vec: Optional[np.ndarray], spinful: bool):
    if k_vec is None:
        evals, evecs = model.solve_ham(
            return_eigvecs=True,
            flatten_spin_axis=not spinful,
        )
    else:
        evals, evecs = model.solve_ham(
            k_pts=[k_vec],
            return_eigvecs=True,
            flatten_spin_axis=not spinful,
        )
    evals = np.array(evals)
    evecs = np.array(evecs)
    if k_vec is not None:
        if evals.ndim > 1:
            evals = evals[0]
        if evecs.ndim > (3 if spinful else 2):
            evecs = evecs[0]

    nstates = len(evals)
    if band_index < 0 or band_index >= nstates:
        raise ValueError(f"Band index must be between 0 and {nstates - 1}.")
    return evals, np.array(evecs[band_index])

