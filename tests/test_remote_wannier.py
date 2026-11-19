"""Native Wannier uses saved TB/MFH data and the existing localization algorithms."""

from io import BytesIO
import json
from ase.build import graphene_nanoribbon
from ase import Atoms
import numpy as np
import pytest
from aiidalab_tb.remote_worker import (
    PROTOCOL,
    engine_identity,
    request_identity,
    solve,
    load_result,
)
from aiidalab_tb.remote_wannier import (
    postprocess_identity,
    solve_wannier,
    restore_wannier,
    validate_settings,
    periodic_frame,
)
from aiidalab_tb.model import NanoGrapheneTB


def settings(n):
    return {
        "n_wannier": n,
        "window": [-10.0, 10.0],
        "nk": 11,
        "max_iter": 200,
        "tolerance": 1e-8,
        "gradient_threshold": 1e-2,
        "step_size": 1.0,
        "disentangle": False,
        "frozen_window": None,
        "cutoff_ev": 0.0,
        "energy_offset_ev": 0.0,
        "energy_label": "Raw energy (eV)",
    }


def saved(summary, arrays):
    f = BytesIO()
    np.savez_compressed(f, summary=np.asarray(json.dumps(summary)), **arrays)
    f.seek(0)
    return f


@pytest.mark.parametrize("mfh", [False, True])
def test_native_wannier_preserves_mean_field_and_restores_without_solving(
    monkeypatch, mfh
):
    atoms = (
        graphene_nanoribbon(3.5, 1, type="armchair", saturated=True, vacuum=8)
        if mfh
        else Atoms(
            "C2",
            positions=[[0, 0, 0], [1.42, 0, 0]],
            cell=[2.84, 10, 10],
            pbc=[True, False, False],
        )
    )
    base = {
        "protocol": PROTOCOL,
        "engine_sha256": engine_identity(),
        "atoms": {
            "numbers": atoms.numbers.tolist(),
            "positions": atoms.positions.tolist(),
            "cell": atoms.cell.array.tolist(),
            "pbc": atoms.pbc.tolist(),
        },
        "hoppings": [-2.7],
        "shell_tol": 0.12,
        "distance_tol": 0.1,
        "U": 2.0 if mfh else None,
        "scf_tol": 1e-8,
        "scf_max_iter": 500,
        "n_kpts": 41,
        "k_path": "G X G",
    }
    sm, arrays = solve(base)
    request = {
        "protocol": PROTOCOL,
        "engine_sha256": engine_identity(),
        "operation": "wannier",
        "reference_uuid": "saved-model",
        "base_request": base,
        "base_request_sha256": request_identity(base),
        "postprocess_engine_sha256": postprocess_identity(),
        "wannier_settings": settings(14 if mfh else 2),
    }

    def forbidden(*args, **kwargs):
        pytest.fail("Native postprocessing must not repeat model/SCF solving")

    monkeypatch.setattr(NanoGrapheneTB, "set_hoppings", forbidden)
    monkeypatch.setattr(NanoGrapheneTB, "solve_hubbard_mean_field", forbidden)
    monkeypatch.setattr(
        "aiidalab_tb.remote_worker.solve_hubbard_mean_field_periodic", forbidden
    )
    result, outputs, archive = solve_wannier(request, saved(sm, arrays))
    assert result["reused_mean_field"] and archive.startswith(b"PK")
    assert result["status"] == "completed", result["wannier"]["channels"]
    assert result["wannier"]["converged"] is True
    assert result["postprocess_engine_sha256"] == request["postprocess_engine_sha256"]
    for key, a in arrays.items():
        np.testing.assert_array_equal(outputs[key], a)
    tb = load_result(saved(result, outputs), request)[2]
    monkeypatch.setattr("pythtb.TBModel.solve_ham", forbidden)
    source, restored, simplified, content = restore_wannier(result, outputs, tb)
    assert content == archive and set(restored) == (
        {"up", "down"} if mfh else {"spinless"}
    )
    for spin, r in restored.items():
        assert r.metrics["fourier_mesh_error_eV"] < 1e-8
        assert r.metrics["independent_k_band_error_eV"] < 1e-7
        np.testing.assert_allclose(simplified[spin][2], r.reduced_bands, atol=1e-9)
        assert r.metrics["frame_hamiltonian_error_eV"] < 1e-10
        assert r.metrics["inverse_position_error_A"] < 1e-10
        # Restored centers remain embedded in the original geometry/lattice.
        np.testing.assert_allclose(
            r.reduced_model.orb_vecs @ tb.cell, r.centers, atol=1e-10
        )


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_frame_preserves_skew_rotated_geometry_bonds_and_complex_hamiltonian(axis):
    from scipy.spatial.transform import Rotation

    rotation = Rotation.from_rotvec([0.3, -0.6, 0.2]).as_matrix()
    rows = np.roll(np.arange(3), axis)
    cell = np.array([[2.84, 0, 0], [0.3, 10, 0], [0.2, 0.4, 10]])[rows] @ rotation
    atoms = Atoms(
        "C2",
        positions=np.array([[0.2, 0.3, 0.4], [1.62, 0.3, 0.4]]) @ rotation,
        cell=cell,
        pbc=[i == axis for i in range(3)],
    )
    tb = NanoGrapheneTB(atoms)
    tb.set_hoppings([-2.7])
    # A nonzero translation and imaginary amplitude must be preserved too.
    key = next((i, j, R) for i, j, R, _ in tb.bonds_by_shell[1] if any(R))
    tb.hopping_pair_override[key] = -0.8 + 0.2j
    before_pos = tb.pos.copy()
    before_cell = tb.cell.copy()
    framed, Q, info = periodic_frame(tb)
    np.testing.assert_allclose(framed.pos @ Q.T, before_pos, atol=1e-12)
    inverse = np.argsort(info["lattice_row_order"])
    np.testing.assert_allclose((framed.cell @ Q.T)[inverse], before_cell, atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(Q), 1.0, atol=1e-12)
    k = np.linspace(-0.5, 0.5, 17).reshape(-1, 1)
    np.testing.assert_allclose(
        tb.build_model().hamiltonian(k_pts=k),
        framed.build_model().hamiltonian(k_pts=k),
        atol=1e-12,
    )
    np.testing.assert_array_equal(tb.pos, before_pos)
    np.testing.assert_array_equal(tb.cell, before_cell)


@pytest.mark.parametrize(
    "field,value",
    [
        ("nk", 10),
        ("n_wannier", 0),
        ("cutoff_ev", -1),
        ("window", [1.0, -1.0]),
        ("tolerance", 0),
    ],
)
def test_invalid_wannier_draft_rejected_before_submission(field, value):
    request = settings(2)
    request[field] = value
    with pytest.raises(ValueError):
        validate_settings(request, 2, 1)


def test_wannier_button_reviews_native_job_without_localizing(monkeypatch):
    from aiidalab_tb.wannier_widgets import WannierPanel

    seen = []

    def forbidden(*args, **kwargs):
        pytest.fail("Review button must not localize in the notebook")

    monkeypatch.setattr("aiidalab_tb.wannier_widgets.wannierize", forbidden)
    panel = WannierPanel(forbidden, review_native=lambda: seen.append("review"))
    panel.set_available(True)
    panel.run.click()
    assert seen == ["review"] and panel.run.description == "Review Wannier job"
    panel.close()
