import io
import json
import zipfile

import numpy as np
import pytest
from pythtb import Lattice, TBModel

from aiidalab_tb.wannier import wannierize, simplify_wannier_model
from aiidalab_tb.wannier_widgets import export_results


def ssh_model():
    lattice = Lattice(lat_vecs=np.diag([3., 10., 10.]),
                      orb_vecs=[[0, 0, 0], [.4, 0, 0]], periodic_dirs=[0])
    model = TBModel(lattice)
    model.set_onsite([0, 0])
    model.set_hop(-1., 0, 1, [0, 0, 0])
    model.set_hop(-.2, 1, 0, [1, 0, 0])
    return model


@pytest.fixture
def valence():
    return wannierize(ssh_model(), n_wannier=1, window=(-1.3, -.7), nk=21, max_iter=1000)


def test_pythtb_wannier_reproduces_analytic_ssh_valence(valence):
    k = valence.check_k[:, 0]
    exact = -np.sqrt(1.04 + .4 * np.cos(2 * np.pi * k))
    np.testing.assert_allclose(valence.reduced_bands[:, 0], exact, atol=1e-8)
    assert valence.localization_converged
    assert valence.metrics["norm_error"] < 1e-12
    assert valence.metrics["hermitian_pair_error_eV"] < 1e-12


def test_cutoff_preserves_onsite_hermiticity_and_makes_atomic_limit(valence):
    model, blocks, bands = simplify_wannier_model(valence, 10.)
    home = int(np.flatnonzero(valence.translations == 0)[0])
    np.testing.assert_allclose(blocks[home], valence.hoppings[home])
    assert np.count_nonzero(blocks[valence.translations != 0]) == 0
    np.testing.assert_allclose(bands, bands[0:1].repeat(len(bands), axis=0), atol=1e-12)
    # No cutoff reproduces the full Wannier model.
    _, _, full = simplify_wannier_model(valence, 0.)
    np.testing.assert_allclose(full, valence.reduced_bands, atol=1e-12)


@pytest.mark.parametrize("cutoff", [-1, np.nan, np.inf])
def test_invalid_cutoff_is_rejected(valence, cutoff):
    with pytest.raises(ValueError, match="cutoff"):
        simplify_wannier_model(valence, cutoff)


def test_energy_window_requires_enough_states_at_every_k():
    with pytest.raises(ValueError, match="at least 2"):
        wannierize(ssh_model(), n_wannier=2, window=(-1.3, -.7), nk=11)
    with pytest.raises(ValueError, match="enable disentanglement"):
        wannierize(ssh_model(), n_wannier=1, window=(-2, 2), nk=11)
    with pytest.raises(ValueError, match="odd"):
        wannierize(ssh_model(), n_wannier=1, window=(-1.3, -.7), nk=10)


def test_pythtb_frozen_window_preserves_valence_band():
    result = wannierize(ssh_model(), n_wannier=1, window=(-2, 2), nk=21,
                       disentangle=True, frozen_window=(-1.3, -.7), max_iter=1000)
    k = result.check_k[:, 0]
    exact = -np.sqrt(1.04 + .4 * np.cos(2 * np.pi * k))
    np.testing.assert_allclose(result.reduced_bands[:, 0], exact, atol=1e-8)
    assert result.metrics["independent_k_frozen_error_eV"] < 1e-8


def test_export_contains_full_and_simplified_hamiltonians(valence):
    source = {"atom_positions": [[0, 0, 0], [1.2, 0, 0]],
              "cell": np.diag([3, 10, 10]).tolist(), "periodic_axis": 0,
              "carbon_input_indices": [0, 1], "energy_reference": "raw"}
    raw = export_results({"spinless": valence}, source, .01)
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        arrays = np.load(io.BytesIO(archive.read("spinless/model.npz")))
        assert "H_R_simplified" in arrays
        np.testing.assert_array_equal(arrays["H_R"], valence.hoppings)
        metadata = json.loads(archive.read("spinless/metadata.json"))
        assert metadata["hopping_cutoff_eV"] == .01
        assert "simplified_real_eV" in archive.read("spinless/hoppings.csv").decode()


def test_native_pythtb_band_index_disentanglement_returns_fixed_dimension():
    result = wannierize(ssh_model(), n_wannier=1, window=(-2, 2), nk=11,
                       disentangle=True, max_iter=100)
    assert result.coefficients.shape == (11, 1, 2)
    assert result.metrics["norm_error"] < 1e-10
    assert result.metrics["orthonormality_error"] < 1e-10


def test_restored_model_cutoff_updates_local_export_without_relocalizing(valence, monkeypatch):
    from aiidalab_tb.wannier_widgets import WannierPanel

    def unexpected(*args, **kwargs):
        pytest.fail("Cutoff changes should only simplify an existing Wannier model")

    panel = WannierPanel(unexpected, review_native=unexpected)
    monkeypatch.setattr("aiidalab_tb.wannier_widgets.wannierize", unexpected)
    monkeypatch.setattr(panel, "_draw_all", lambda: None)
    source = {"atom_positions": [[0, 0, 0], [1.2, 0, 0]], "cell": np.diag([3, 10, 10]).tolist(),
              "periodic_axis": 0, "carbon_input_indices": [0, 1], "energy_reference": "raw"}
    settings = dict(n_wannier=1, nk=21, max_iter=1000, tolerance=1e-8, gradient_threshold=.01,
                    step_size=1., disentangle=False, cutoff_ev=0., window=valence.window, frozen_window=None)
    results = {"spinless": valence}
    full = valence.hoppings.copy()
    archive = export_results(results, source, 0.)
    try:
        panel.load_native(source, results, {"spinless": simplify_wannier_model(valence, 0.)}, archive, settings)
        for cutoff in (10., 0.):
            panel.hop_cutoff.value = cutoff
            assert panel.results["spinless"] is valence
            with zipfile.ZipFile(io.BytesIO(panel.export_content)) as z:
                data = np.load(io.BytesIO(z.read("spinless/model.npz")))
                np.testing.assert_array_equal(data["H_R"], full)
                np.testing.assert_array_equal(data["H_R_simplified"], panel.simplified["spinless"][1])
                assert json.loads(z.read("spinless/metadata.json"))["hopping_cutoff_eV"] == cutoff
        panel.hop_cutoff.value = -1.
        assert not panel.download.value and panel.export_content is None
        panel.hop_cutoff.value = 0.
        assert panel.export_content and not panel.status.value
        panel.energy_min.value -= .1
        assert not panel.results and not panel.download.value and panel.export_content is None
    finally:
        panel.close()
