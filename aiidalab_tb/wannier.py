"""PythTB Wannier workflow and conversion to an explicit reduced Hamiltonian."""
from __future__ import annotations

from contextlib import redirect_stdout
from dataclasses import dataclass
from io import StringIO
import numpy as np
from scipy.linalg import qr
from pythtb import Lattice, Mesh, TBModel, WFArray, Wannier


@dataclass
class WannierResult:
    reduced_model: TBModel
    translations: np.ndarray
    hoppings: np.ndarray
    coefficients: np.ndarray
    centers: np.ndarray
    spreads: np.ndarray
    trial_sites: np.ndarray
    band_indices: np.ndarray | None
    check_k: np.ndarray
    original_bands: np.ndarray
    reduced_bands: np.ndarray
    window: tuple[float, float]
    frozen_window: tuple[float, float] | None
    localization_converged: bool
    disentanglement_converged: bool | None
    log: str
    metrics: dict


def _window_mask(energies, window):
    if len(window) != 2 or not np.all(np.isfinite(window)) or window[0] >= window[1]:
        raise ValueError("Energy-window minimum must be finite and below its maximum.")
    return (energies >= window[0]) & (energies <= window[1])


def model_from_wannier_hoppings(lattice, centers, translations, hoppings):
    """Build with PythTB; each Hermitian bond pair is supplied exactly once.

    H_R uses the cell-periodic Wannier gauge, H(k) = sum_R H_R exp(2πikR).
    Placing orbitals at their centers adds PythTB's diagonal embedding gauge;
    this preserves every eigenvalue.
    """
    reduced_positions = np.linalg.solve(lattice.lat_vecs.T, centers.T).T
    result = TBModel(Lattice(lat_vecs=lattice.lat_vecs, orb_vecs=reduced_positions,
                             periodic_dirs=lattice.periodic_dirs))
    home = hoppings[np.flatnonzero(translations == 0)[0]]
    result.set_onsite(np.diag(home).real)
    n = len(centers)
    axis = lattice.periodic_dirs[0]
    for repeat, block in zip(translations, hoppings):
        if repeat < 0:
            continue
        R = [0] * lattice.dim_r
        R[axis] = int(repeat)
        for i in range(n):
            for j in range(n):
                if repeat == 0 and j <= i:
                    continue
                # Retain all terms; no implicit hopping cutoff.
                result.set_hop(block[i, j], i, j, R)
    return result


def wannierize(model, n_wannier=4, window=(-0.5, 0.5), nk=61,
               max_iter=20000, tolerance=1e-8, disentangle=False, frozen_window=None,
               gradient_threshold=1e-2, step_size=1.0):
    """Localize a spinless 1D model using PythTB's existing algorithms.

    Collinear spin channels are passed separately. Input energies must already
    use the displayed reference. No SCF or interaction downfolding is performed.
    """
    if model.dim_k != 1:
        raise ValueError("Wannierization currently requires exactly one periodic direction.")
    if model.spinful:
        raise ValueError("Pass the up and down collinear spin blocks separately.")
    if not 1 <= n_wannier <= model.norb:
        raise ValueError("Number of Wannier orbitals must be between 1 and the number of carbon orbitals.")
    if nk < 5 or nk % 2 != 1:
        raise ValueError("Use an odd Wannier k-mesh size of at least 5 (without duplicate endpoints).")
    if max_iter < 1 or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Wannier iteration limit and convergence threshold must be positive.")

    if not np.isfinite(gradient_threshold) or gradient_threshold <= 0:
        raise ValueError("Localization gradient threshold must be positive and finite.")
    if not np.isfinite(step_size) or not 0 < step_size <= 1:
        raise ValueError("PythTB localization step size must be in (0, 1].")
    mesh = Mesh(["k"])
    mesh.build_grid((int(nk),), gamma_centered=False, k_endpoints=False)
    states = WFArray(model.lattice, mesh)
    states.solve_model(model)
    mask = _window_mask(states.energies, window)
    counts = mask.sum(axis=1)
    if np.min(counts) < n_wannier:
        raise ValueError(f"The outer window contains {counts.min()}–{counts.max()} bands per k point; "
                         f"at least {n_wannier} are needed everywhere. Widen the window.")
    selection_mask = mask
    selection_window = window
    fixed = np.all(mask == mask[0]) and np.all(counts == n_wannier)
    if not fixed and not disentangle:
        raise ValueError(f"The window contains {counts.min()}–{counts.max()} bands per k point. "
                         "Choose an isolated group with exactly the requested count, or enable disentanglement.")
    if frozen_window is not None:
        if not disentangle:
            raise ValueError("The frozen window is used only with disentanglement.")
        frozen = _window_mask(states.energies, frozen_window)
        if frozen_window[0] < window[0] or frozen_window[1] > window[1]:
            raise ValueError("The frozen window must lie inside the outer window.")
        if np.any(frozen.sum(axis=1) > n_wannier):
            raise ValueError("The frozen window contains more states than the requested Wannier orbitals.")
        if np.all(frozen == frozen[0]) and np.all(frozen.sum(axis=1) == n_wannier):
            # The frozen states already specify the entire subspace exactly:
            # only projection/localization is needed, with no states to optimize.
            selection_mask = frozen
            selection_window = frozen_window
            fixed = True

    indices = np.flatnonzero(selection_mask[0]) if fixed else np.flatnonzero(np.any(mask, axis=0))
    # Standard pivoted QR from SciPy selects atomic trial orbitals at Gamma.
    gamma_states = states.states()[0, np.flatnonzero(selection_mask[0]), :]
    _, _, pivots = qr(gamma_states, pivoting=True)
    trials = pivots[:n_wannier]
    # Fail explicitly if these automatic projections lose rank anywhere.
    singular_min = min(np.linalg.svd(states.states()[ik, selection_mask[ik], :][:, trials],
                                    compute_uv=False).min() for ik in range(nk))
    if singular_min < 1e-8:
        raise ValueError("Automatic atomic projections lose rank in this window. "
                         "Choose a different window; manual trial orbitals are not yet exposed.")
    wf = Wannier(states)
    log = StringIO()
    with redirect_stdout(log):
        wf.project([[(int(site), 1.0)] for site in trials], band_idxs=indices.tolist())
        dis_converged = None
        if disentangle and not fixed:
            start = len(log.getvalue())
            # PythTB 2.0.2's energy-window branch assumes two k axes.
            # Its public band-index branch implements the same selection when
            # window membership is constant over the mesh; do not patch the solver.
            if not np.all(mask == mask[0]):
                raise ValueError("This PythTB version cannot disentangle varying 1D energy-window membership. "
                                 "Choose a window enclosing the same candidate bands at every k point.")
            frozen_spec = None
            if frozen_window is not None:
                if not np.all(frozen == frozen[0]):
                    raise ValueError("This PythTB version requires fixed frozen-band membership in 1D.")
                frozen_spec = {"bands": np.flatnonzero(frozen[0]).tolist()}
            wf.disentangle(n_wfs=n_wannier,
                           outer_window={"bands": np.flatnonzero(mask[0]).tolist()},
                           frozen_window=frozen_spec, max_iter=max_iter,
                           tol=tolerance, mix=1.0, verbose=True)
            dis_log = log.getvalue()[start:]
            # PythTB exposes convergence through its diagnostic output.
            dis_converged = "Converged within tolerance" in dis_log
            wf.project(use_tilde=True)
        spread_initial = float(np.sum(wf.spread))
        start = len(log.getvalue())
        wf.maxloc(alpha=step_size, max_iter=max_iter, tol=tolerance,
                  grad_min=gradient_threshold, verbose=True)
        loc_converged = "Converged within tolerance" in log.getvalue()[start:]

    u = wf.tilde_states.states(flatten_spin_axis=True)
    k = mesh.get_k_points().reshape(nk, 1)
    h_k = model.hamiltonian(k_pts=k)
    h_w = u.conj() @ h_k @ u.swapaxes(-1, -2)
    # The current public PythTB API does not export H_R. Transform the actual
    # projected Hamiltonian, preserving off-diagonal terms and Hermiticity.
    h_r = np.fft.fft(h_w, axis=0) / nk
    repeats = np.rint(np.fft.fftfreq(nk) * nk).astype(int)
    coefficients = wf.wannier.copy()
    orbital_positions = model.orb_vecs @ model.lat_vecs
    positions = (orbital_positions[None, :, :]
                 + repeats[:, None, None] * model.lat_vecs[model.periodic_dirs[0]])
    weights = np.abs(coefficients) ** 2
    centers = np.einsum("rni,ria->na", weights, positions)
    reduced = model_from_wannier_hoppings(model.lattice, centers, repeats, h_r)

    check_k = np.linspace(-0.5, 0.5, max(202, 2 * nk + 2)).reshape(-1, 1)
    original = np.asarray(model.solve_ham(k_pts=check_k))
    predicted = np.asarray(reduced.solve_ham(k_pts=check_k))
    check_mask = _window_mask(original, selection_window)
    metrics = {
        "k_points": int(nk), "n_wannier": int(n_wannier),
        "outer_count_min": int(counts.min()), "outer_count_max": int(counts.max()),
        "initial_total_spread_A2": spread_initial,
        "final_total_spread_A2": float(np.sum(wf.spread)),
        "min_projection_singular_value": float(singular_min),
        "orthonormality_error": float(np.max(np.abs(u.conj() @ u.swapaxes(-1, -2) - np.eye(n_wannier)))),
        "fourier_mesh_error_eV": float(np.max(np.abs(np.asarray(reduced.solve_ham(k_pts=k)) - np.linalg.eigvalsh(h_w)))),
        "hermitian_pair_error_eV": float(max(np.max(np.abs(h_r[q] - h_r[(-q) % nk].conj().T)) for q in range(nk))),
        "norm_error": float(np.max(np.abs(weights.sum(axis=(0, 2)) - 1))),
        "localization_converged": bool(loc_converged),
        "disentanglement_converged": dis_converged,
        "max_localization_iterations": int(max_iter), "spread_tolerance": float(tolerance),
        "gradient_threshold": float(gradient_threshold), "localization_step_size": float(step_size),
    }
    if fixed:
        metrics["independent_k_band_error_eV"] = float(np.max(np.abs(predicted - original[:, indices])))
        metrics["window_consistent_on_validation_grid"] = bool(np.all(check_mask == selection_mask[0]))
    if frozen_window is not None:
        target = _window_mask(original, frozen_window)
        delta = np.min(np.abs(original[:, :, None] - predicted[:, None, :]), axis=2)
        metrics["independent_k_frozen_error_eV"] = float(np.max(delta[target])) if np.any(target) else None
    return WannierResult(reduced, repeats, h_r, coefficients, centers,
                         np.asarray(wf.spread), trials, indices if fixed else None,
                         check_k, original, predicted, tuple(window), frozen_window,
                         loc_converged, dis_converged, log.getvalue(), metrics)


def simplify_wannier_model(result, cutoff):
    """Drop weak hoppings, preserve onsite energies and Hermitian pairs."""
    if not np.isfinite(cutoff) or cutoff < 0:
        raise ValueError("Hopping cutoff must be finite and nonnegative.")
    blocks = result.hoppings.copy()
    n = len(result.centers)
    for q, R in enumerate(result.translations):
        if R < 0:
            continue
        if R == 0:
            for i in range(n):
                for j in range(i + 1, n):
                    if abs(blocks[q, i, j]) < cutoff:
                        blocks[q, i, j] = blocks[q, j, i] = 0
        else:
            blocks[q, np.abs(blocks[q]) < cutoff] = 0
            partner = int(np.flatnonzero(result.translations == -R)[0])
            blocks[partner] = blocks[q].conj().T
    model = model_from_wannier_hoppings(result.reduced_model.lattice,
                                       result.centers, result.translations, blocks)
    bands = np.asarray(model.solve_ham(k_pts=result.check_k))
    return model, blocks, bands
