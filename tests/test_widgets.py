from itertools import product

import ipywidgets as ipw
import numpy as np
import pytest
import traitlets as tl
from ase import Atoms

from aiidalab_tb import widgets


class StructureSelector(ipw.VBox):
    structure = tl.Instance(Atoms, allow_none=True, default_value=None)


@pytest.fixture
def make_app(monkeypatch):
    apps = []

    def factory(atoms=None):
        selector = StructureSelector(structure=atoms)
        monkeypatch.setattr(widgets, "make_structure_selector", lambda: selector)
        app = widgets.TightBindingApp()
        apps.append(app)
        return app

    yield factory
    for app in apps:
        for checkbox in app.pbc_checkboxes:
            checkbox.close()
        app.structure_selector.close()
        app.close()



def load_computed_result(app):
    """Prepare a stored-result unit fixture outside the GUI's calculation path."""
    import io
    import json
    from aiidalab_tb.remote_worker import solve, load_result
    request = app._remote_request()
    summary, arrays = solve(request)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, summary=np.asarray(json.dumps(summary)), **arrays)
    blob = buffer.getvalue()
    app._unit_reference = (request, blob)
    app.remote.opened_uuid = "unit-model-result"
    app._load_remote_result(request, load_result(io.BytesIO(blob), request))
    return app._ensure_solution()


def load_orbital_fixture(app):
    import io
    import json
    from aiidalab_tb.remote_worker import PROTOCOL, engine_identity, request_identity, solve_orbital
    base, blob = app._unit_reference
    request = {"protocol": PROTOCOL, "engine_sha256": engine_identity(), "operation": "orbital",
               "reference_uuid": "unit-model-result", "base_request": base,
               "base_request_sha256": request_identity(base),
               "band_index": app.band_index.value, "k_index": app.k_index.value}
    summary, arrays = solve_orbital(request, io.BytesIO(blob))
    app._state["remote_result"] = (summary, arrays)


def carbon_chain(axis=0, pbc=(True, True, True)):
    positions = np.zeros((2, 3))
    positions[1, axis] = 1.42
    cell = np.full(3, 10.0)
    cell[axis] = 2.84
    return Atoms("C2", positions=positions, cell=cell, pbc=pbc)


def test_homo_default_counts_pi_sites_and_combined_hubbard_states(make_app):
    from ase.build import molecule

    app = make_app(molecule("C6H6"))
    assert app.band_index.value == 2
    assert "HOMO is <b>N = 2</b>" in app.frontier_info.value
    assert "zero-based" in app.frontier_info.value
    assert app._state["model"] is None  # Setting the default does not solve a model.
    app.u_text.value = "2.0"
    assert app.band_index.value == 5
    assert "both spins" in app.frontier_info.value
    _, model, _ = load_computed_result(app)
    energies, _ = widgets.get_state_vector(model, 5, None, spinful=True)
    # Six pi electrons occupy six of twelve explicit spin states.
    assert energies[app.band_index.value] == np.sort(energies)[5]
    app.u_text.value = ""
    assert app.band_index.value == 2


def test_orbital_plot_starts_at_homo_and_preserves_manual_selection(make_app, monkeypatch):
    from ase.build import molecule

    app = make_app(molecule("C6H6"))
    monkeypatch.setattr(widgets.plt, "show", lambda: widgets.plt.close("all"))
    plotted = []
    monkeypatch.setattr(widgets, "plot_orbital", lambda atoms, psi, index, **kwargs: plotted.append(index))
    load_computed_result(app)
    assert app.band_index.value == 2
    load_orbital_fixture(app)
    app.btn_orbital.click()
    assert plotted == [2]
    app.band_index.value = 3
    app.btn_bands.click()
    load_orbital_fixture(app)
    app.btn_orbital.click()
    assert plotted == [2, 3]
    assert "N = 2" in app.frontier_info.value
    app.structure_selector.structure = None
    assert app.band_index.value == 0
    assert app.frontier_info.value == ""


@pytest.mark.parametrize("periodic", [False, True])
def test_odd_carbon_frontier_and_periodicity_label(make_app, periodic):
    atoms = Atoms("C5", positions=[[i * 1.42, 0, 0] for i in range(5)],
                  cell=[7.1, 10, 10], pbc=[periodic, False, False])
    app = make_app(atoms)
    assert app.band_index.value == 2
    assert ("Valence/frontier band" if periodic else "HOMO (singly occupied)") in app.frontier_info.value
    app.u_text.value = "2.0"
    assert app.band_index.value == 4
    assert "both spins" in app.frontier_info.value


@pytest.mark.parametrize("periodic", [False, True])
def test_openbis_uses_saved_raw_bands_and_rejects_changed_inputs(
    make_app, monkeypatch, periodic
):
    from aiidalab_tb.openbis import snapshot_arguments

    app = make_app(carbon_chain(pbc=(periodic, False, False)))
    app.n_kpts.value = 5
    monkeypatch.setattr(widgets.plt, "show", lambda: widgets.plt.close("all"))
    load_computed_result(app)
    expected = app._state["export_bands"]["energies_tb"].copy()
    monkeypatch.setattr(
        app, "_ensure_solution", lambda: pytest.fail("Export reran solver")
    )
    # This case retains the explicitly notebook-local snapshot contract.
    app._state.pop("remote_result")
    snapshot = snapshot_arguments(app)
    np.testing.assert_array_equal(snapshot["arrays"]["energies_tb"], expected)
    assert snapshot["payload"]["periodic"] is periodic
    assert snapshot["payload"]["hubbard_u_ev"] is None
    app.t_text.value = "-2.0"
    with pytest.raises(ValueError, match="current model"):
        snapshot_arguments(app)


def test_openbis_keeps_both_mfh_spins_even_when_plot_shows_one(make_app, monkeypatch):
    from aiidalab_tb.openbis import snapshot_arguments

    app = make_app(carbon_chain(pbc=(False, False, False)))
    app.u_text.value = "2.0"
    app.band_spin.value = "up"
    monkeypatch.setattr(widgets.plt, "show", lambda: widgets.plt.close("all"))
    load_computed_result(app)
    # A true native result uses its original CalcJob instead (covered separately).
    app._state.pop("remote_result")
    snapshot = snapshot_arguments(app)
    assert {"energies_up", "energies_down", "n_up", "n_dn", "spin_density"} <= set(
        snapshot["arrays"]
    )
    assert "total_energy_proxy" in snapshot["payload"]["mean_field"]


def selected_pbc(app):
    return tuple(checkbox.value for checkbox in app.pbc_checkboxes)


def test_periodicity_controls_wait_for_structure(make_app):
    app = make_app()
    assert all(checkbox.disabled for checkbox in app.pbc_checkboxes)
    assert selected_pbc(app) == (False, False, False)
    with pytest.raises(ValueError, match="select a structure first"):
        app._ensure_solution()


@pytest.mark.parametrize("pbc", list(product([False, True], repeat=3)))
def test_loaded_geometry_sets_periodicity_and_controls(make_app, pbc):
    app = make_app()
    app.structure_selector.structure = carbon_chain(pbc=pbc)
    assert selected_pbc(app) == pbc
    assert not any(checkbox.disabled for checkbox in app.pbc_checkboxes)
    assert app.k_path.disabled == (sum(pbc) != 1)
    assert app.btn_bands.disabled == (sum(pbc) > 1)
    if sum(pbc) > 1:
        assert app.btn_bands.description == f"{sum(pbc)}D path unavailable"


def test_preloaded_geometry_sets_periodicity(make_app):
    app = make_app(carbon_chain(pbc=(False, True, False)))
    assert selected_pbc(app) == (False, True, False)
    assert not app.k_path.disabled


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_override_reaches_model_and_changes_chain_spectrum(make_app, axis):
    atoms = carbon_chain(axis=axis)
    original = atoms.copy()
    app = make_app(atoms)
    for index, checkbox in enumerate(app.pbc_checkboxes):
        checkbox.value = index == axis

    tb, model, mf = load_computed_result(app)
    assert tb.periodic_dirs == [axis]
    assert tb.atoms.pbc.tolist() == [index == axis for index in range(3)]
    assert mf is None
    # A two-site uniform chain has energies +/- 2|t| at Gamma, zero at X.
    bands = np.asarray(model.solve_ham(k_pts=[[0.0], [0.5]]))
    np.testing.assert_allclose(np.sort(bands, axis=-1), [[-5.4, 5.4], [0, 0]], atol=1e-12)
    periodic_signature = app._make_signature()
    assert app._ensure_solution()[0] is tb

    app.pbc_checkboxes[axis].value = False
    finite_tb, finite_model, _ = load_computed_result(app)
    assert finite_tb is not tb
    assert finite_tb.periodic_dirs == []
    np.testing.assert_allclose(np.sort(finite_model.solve_ham()), [-2.7, 2.7])
    assert app._make_signature() != periodic_signature
    assert atoms == original
    assert app.structure_selector.structure is atoms


def test_pbc_change_clears_previous_solution_and_k_path(make_app, monkeypatch):
    app = make_app(carbon_chain(pbc=(True, False, False)))
    app.n_kpts.value = 5
    monkeypatch.setattr(widgets.plt, "show", lambda: widgets.plt.close("all"))
    load_computed_result(app)
    assert app._state["tb"] is not None
    assert app._state["last_k_vec"] is not None
    app.band_index.value = 1
    app.k_index.value = 2

    app.pbc_checkboxes[0].value = False
    for key in ["signature", "tb", "model", "mf", "last_k_vec",
                "last_k_dist", "last_k_node", "last_k_labels"]:
        assert app._state[key] is None
    assert app.band_index.value == 0
    assert app.k_index.value == app.k_index.max == 0
    assert app.k_index.disabled
    assert app.n_kpts.disabled
    assert app.btn_bands.description == "Plot levels"


def test_new_geometry_and_clear_reset_overrides(make_app):
    app = make_app(carbon_chain())
    app.pbc_checkboxes[1].value = False
    app.pbc_checkboxes[2].value = False
    replacement = carbon_chain(pbc=(False, False, True))
    app.structure_selector.structure = replacement
    assert selected_pbc(app) == (False, False, True)
    app.structure_selector.structure = None
    assert selected_pbc(app) == (False, False, False)
    assert all(checkbox.disabled for checkbox in app.pbc_checkboxes)
    assert app._state["structure_digest"] is None
    assert app._state["tb"] is None


def test_summary_and_spin_controls_follow_override(make_app, monkeypatch):
    displayed = []
    monkeypatch.setattr(widgets, "display", displayed.append)
    app = make_app(carbon_chain())
    app.u_text.value = "1.0"
    assert app.btn_spin.disabled
    app.pbc_checkboxes[1].value = False
    assert app.btn_spin.disabled
    app.pbc_checkboxes[2].value = False
    assert not app.btn_spin.disabled
    assert not app.btn_orbital.disabled
    assert not app.k_path.disabled
    assert "PBC = [True, False, False]" in displayed[-1].data
    assert "periodic directions = [0]" in displayed[-1].data
    app.u_text.value = ""
    assert app.btn_spin.disabled


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_reciprocal_spacing_default_uses_periodic_vector_length(make_app, axis):
    atoms = carbon_chain(axis=axis, pbc=[index == axis for index in range(3)])
    # A skew vector with length 17 Å checks both the selected axis and its norm.
    vector = np.zeros(3)
    vector[axis] = 15.0
    vector[(axis + 1) % 3] = 8.0
    atoms.cell[axis] = vector
    app = make_app(atoms)
    assert app.k_spacing.value == 0.01
    assert not app.k_spacing.disabled
    assert app.n_kpts.value == 38
    assert app.n_kpts.min == 3
    assert "0.3696" in app.sampling_info.value


def test_signed_orbital_control_follows_the_loaded_k_point(make_app):
    app = make_app(carbon_chain(pbc=(True, False, False)))
    assert app.signed.disabled
    app.n_kpts.value = 41
    load_computed_result(app)
    assert not app.signed.disabled
    app.signed.value = True
    app.k_index.value = 10
    assert app.signed.disabled and not app.signed.value
    app.k_index.value = 40
    assert not app.signed.disabled
    app.k_path.value = "X G X"
    assert app.signed.disabled
    load_computed_result(app)
    assert app.k_index.value == 0 and app.signed.disabled
    app.k_index.value = 20
    assert not app.signed.disabled
    app.pbc_checkboxes[0].value = False
    assert not app.signed.disabled


def test_spacing_and_count_update_in_both_directions(make_app):
    atoms = carbon_chain(pbc=(True, False, False))
    atoms.cell[0] = [17, 0, 0]
    app = make_app(atoms)
    app.n_kpts.value = 41
    assert app.n_kpts.value == 41
    assert app.k_spacing.value == pytest.approx(2 * np.pi / (17 * 40))
    app.k_spacing.value = 0.005
    assert app.n_kpts.value == 75
    assert app.k_spacing.value == 0.005


def test_path_and_cell_changes_preserve_spacing(make_app):
    atoms = carbon_chain(pbc=(True, False, False))
    atoms.cell[0] = [17, 0, 0]
    app = make_app(atoms)
    app.n_kpts.value = 41
    spacing = app.k_spacing.value
    app.k_path.value = "G X"
    assert app.n_kpts.value == 21
    assert app.k_spacing.value == spacing
    app.k_path.value = "G X G"
    assert app.n_kpts.value == 41
    larger_cell = atoms.copy()
    larger_cell.cell[0] *= 2
    app.structure_selector.structure = larger_cell
    assert app.n_kpts.value == 21
    assert app.k_spacing.value == spacing


def test_sampling_change_clears_solution_and_exact_plot_count(make_app, monkeypatch):
    atoms = carbon_chain(pbc=(True, False, False))
    atoms.cell[0] = [17, 0, 0]
    app = make_app(atoms)
    monkeypatch.setattr(widgets.plt, "show", lambda: widgets.plt.close("all"))
    load_computed_result(app)
    assert len(app._state["last_k_vec"]) == app.n_kpts.value == 38
    assert app._state["model"] is not None
    app.k_index.value = 10
    app.n_kpts.value = 41
    assert app._state["model"] is None
    assert app._state["last_k_vec"] is None
    assert app.k_index.value == app.k_index.max == 0
    load_computed_result(app)
    assert len(app._state["last_k_vec"]) == 41
    assert app.k_index.max == 40


@pytest.mark.parametrize("spacing", [0.0, -0.01, np.nan, np.inf])
def test_invalid_spacing_is_reported_and_recovers(make_app, spacing):
    app = make_app(carbon_chain(pbc=(True, False, False)))
    app.k_spacing.value = spacing
    assert "positive, finite" in app.sampling_info.value
    with pytest.raises(ValueError, match="positive, finite"):
        app._ensure_solution()
    app.k_spacing.value = 0.01
    assert app._sampling_error is None
    assert load_computed_result(app)[0] is not None


def test_sampling_control_handles_invalid_path_and_finite_geometry(make_app):
    app = make_app(carbon_chain(pbc=(True, False, False)))
    app.k_path.value = "G Z G"
    assert "Invalid 1D special point" in app.sampling_info.value
    app.k_path.value = "G G"
    assert "nonzero length" in app.sampling_info.value
    app.k_path.value = "G X G"
    assert app._sampling_error is None
    app.pbc_checkboxes[0].value = False
    assert app.k_spacing.disabled
    assert app.n_kpts.disabled
    assert app.sampling_info.value == ""


def test_compact_spacing_preserves_manual_count_and_accepts_edits(make_app):
    atoms = carbon_chain(pbc=(True, False, False))
    atoms.cell[0] = [17, 0, 0]
    app = make_app(atoms)
    app.n_kpts.value = 41
    assert app.k_spacing.text.value == "0.0092"
    assert app.k_spacing.value == pytest.approx(2 * np.pi / (17 * 40))
    assert app.n_kpts.value == 41
    app.k_spacing.text.value = "0.0100"
    assert app.k_spacing.value == 0.01
    assert app.n_kpts.value == 38
    app.k_spacing.text.value = "bad input"
    assert "positive, finite" in app.sampling_info.value
    app.k_spacing.text.value = "0.0100"
    assert app._sampling_error is None


def test_neighbor_view_does_not_run_solver_or_replace_band_plot(make_app, monkeypatch):
    app = make_app(carbon_chain(pbc=(True, False, False)))
    app.n_kpts.value = 5
    app.u_text.value = "3.0"
    monkeypatch.setattr(widgets.plt, "show", lambda: widgets.plt.close("all"))
    load_computed_result(app)
    model = app._state["model"]
    assert model is not None
    app.plot_out.append_stdout("existing band plot")
    band_output = app.plot_out.outputs

    def unexpected_solver(*args, **kwargs):
        raise AssertionError("Neighbor plot must not solve a Hamiltonian")

    monkeypatch.setattr(widgets.NanoGrapheneTB, "build_model", unexpected_solver)
    monkeypatch.setattr(widgets, "solve_hubbard_mean_field_periodic", unexpected_solver)
    summaries = []
    monkeypatch.setattr(widgets, "display", summaries.append)
    app._on_plot_neighbors(None)
    assert len(summaries) == 1
    assert "Bonds/cell" in summaries[0].data
    assert app.plot_out.outputs == band_output
    assert app._state["model"] is model


def test_neighbor_plot_is_cleared_when_connectivity_changes(make_app, monkeypatch):
    app = make_app(carbon_chain())
    cleared = []
    monkeypatch.setattr(app.neighbor_out, "clear_output", lambda *args, **kwargs: cleared.append(True))
    app.t_text.value = "-2.7, 0, -0.27"
    app.dist_tol.value = 0.06
    app.shell_tol.value = 0.10
    app.pbc_checkboxes[1].value = False
    app.structure_selector.structure = carbon_chain(pbc=(False, False, False))
    assert len(cleared) == 5


@pytest.mark.parametrize("periodic", [False, True])
def test_scf_threshold_reaches_solver_and_invalidates_solution(make_app, periodic):
    atoms = carbon_chain(pbc=(periodic, False, False))
    atoms.cell[0] = [10, 0, 0]  # Isolated dimers, also in the periodic branch.
    app = make_app(atoms)
    assert app.scf_tol.value == 1e-5
    assert app.dist_tol.value == 0.1
    assert app.scf_tol.disabled
    app.u_text.value = "3.24"
    app.n_kpts.value = 5
    assert not app.scf_tol.disabled
    _, model, mf = load_computed_result(app)
    assert mf.converged
    assert mf.tolerance == 1e-5
    assert mf.density_change < 1e-5
    app.scf_tol.value = 1e-7
    assert app._state["model"] is None
    _, tighter_model, tighter = load_computed_result(app)
    assert tighter_model is not model
    assert tighter.converged
    assert tighter.tolerance == 1e-7
    assert tighter.density_change < 1e-7
    assert tighter.n_iter > mf.n_iter


@pytest.mark.parametrize("tol", [0, -1e-5, np.nan, np.inf])
def test_invalid_scf_threshold_prevents_solving(make_app, tol):
    app = make_app(carbon_chain(pbc=(False, False, False)))
    app.u_text.value = "3.24"
    app.scf_tol.value = tol
    with pytest.raises(ValueError, match="SCF convergence threshold"):
        app._ensure_solution()
    assert app._state["model"] is None


@pytest.mark.parametrize("periodic", [False, True])
def test_scf_step_limit_reaches_solver_and_invalidates_results(make_app, periodic):
    atoms = carbon_chain(pbc=(periodic, False, False))
    atoms.cell[0] = [10, 0, 0]
    app = make_app(atoms)
    assert app.scf_max_iter.value == 200
    assert app.scf_max_iter.disabled
    app.u_text.value = "3.24"
    app.n_kpts.value = 5
    app.scf_tol.value = 1e-7
    assert not app.scf_max_iter.disabled
    app.scf_max_iter.value = 1
    _, model, stopped = load_computed_result(app)
    assert not stopped.converged
    assert stopped.n_iter == 1
    app.wannier_panel.results = {"old": object()}
    old_signature = app._make_signature()
    app.scf_max_iter.value = 1000
    assert app._make_signature() != old_signature
    assert app._state["model"] is None
    assert not app.wannier_panel.results
    assert "maximum 1000 iterations" in app.hubbard_info.value
    _, new_model, converged = load_computed_result(app)
    assert new_model is not model
    assert converged.converged
    assert 1 < converged.n_iter <= 1000
    assert converged.density_change < 1e-7


@pytest.mark.parametrize("periodic", [False, True])
def test_energy_reference_centers_half_filled_dimer_without_resolving(make_app, monkeypatch, periodic):
    atoms = carbon_chain(pbc=(periodic, False, False))
    atoms.cell[0] = [10, 0, 0]
    app = make_app(atoms)
    app.u_text.value = "3.24"
    app.n_kpts.value = 5
    plots = []

    def capture():
        ax = widgets.plt.gca()
        # The periodic plot adds vertical node guides after its band lines.
        data = [np.array(line.get_ydata()) for line in ax.lines[:4]]
        plots.append((np.array(data), ax.get_ylabel()))
        widgets.plt.close("all")

    monkeypatch.setattr(widgets.plt, "show", capture)
    load_computed_result(app)
    model = app._state["model"]
    assert model is not None
    centered, label = plots[-1]
    assert centered.mean() == pytest.approx(0, abs=1e-12)
    assert label == "E − U/2 (eV)"
    app.energy_reference.value = "raw"
    app._on_plot_bands(None)
    raw, label = plots[-1]
    np.testing.assert_allclose(raw - centered, 1.62, atol=1e-12)
    assert label == "Energy (eV; raw)"
    assert app._state["model"] is model


def test_standard_tb_has_no_energy_offset(make_app):
    app = make_app(carbon_chain(pbc=(False, False, False)))
    assert app._display_energy_reference()[0] == 0


def test_unconverged_result_is_explicitly_provisional(monkeypatch, capsys):
    from aiidalab_tb.model import NanoGrapheneTB
    tb = NanoGrapheneTB(carbon_chain(pbc=(False, False, False)))
    tb.set_hoppings([-2.7])
    mf = tb.solve_hubbard_mean_field(U=3.24, max_iter=1, tol=1e-5)
    assert not mf.converged
    assert mf.density_change >= mf.tolerance
    messages = []
    monkeypatch.setattr(widgets, "display", messages.append)
    widgets.TightBindingApp._print_mf_summary(mf)
    assert "NOT CONVERGED" in capsys.readouterr().out
    assert "provisional" in messages[0].data


def test_wannier_postprocessing_requires_bands_and_cutoff_does_not_resolve(make_app, monkeypatch):
    atoms = carbon_chain(pbc=(True, False, False))
    atoms.cell[0] = [10, 0, 0]
    app = make_app(atoms)
    panel = app.wannier_panel
    # Exercise the retained standalone presentation API. The app itself uses
    # native Review/Submit, covered by test_remote_wannier and remote-panel tests.
    panel.review_native = None
    assert panel.run.disabled
    with pytest.raises(ValueError, match="Plot bands"):
        app._wannier_inputs()
    monkeypatch.setattr(widgets.plt, "show", lambda: widgets.plt.close("all"))
    app.n_kpts.value = 5
    load_computed_result(app)
    assert not panel.run.disabled
    source_model = app._state["model"]
    panel.n_wannier.value = 2
    panel.energy_min.value = -3
    panel.energy_max.value = 3
    panel.nk.value = 11
    panel._on_run(None)
    assert "spinless" in panel.results, panel.status.value
    result = panel.results["spinless"]
    assert result.metrics["independent_k_band_error_eV"] < 1e-10

    def unexpected(*args, **kwargs):
        raise AssertionError("Postprocessing must not rerun the parent calculation")

    monkeypatch.setattr(app, "_ensure_solution", unexpected)
    # These display controls must redraw the relevant view without recalculation.
    from aiidalab_tb import wannier_widgets
    monkeypatch.setattr(wannier_widgets, "wannierize", unexpected)
    calls = []
    def capture_network(*args, **kwargs):
        calls.append(("network", args[4], kwargs))
        return widgets.plt.figure()
    def capture_orbitals(*args, **kwargs):
        calls.append(("orbitals", kwargs["orbital"], kwargs))
        return widgets.plt.figure()
    monkeypatch.setattr(wannier_widgets, "plot_wannier_network", capture_network)
    monkeypatch.setattr(wannier_widgets, "plot_wannier_orbitals", capture_orbitals)
    assert panel.tabs.children[0] is panel.network_view
    assert panel.tabs.children[2] is panel.orbitals_view
    assert panel.orbital.disabled
    panel.overlay.value = True
    assert not panel.orbital.disabled
    assert calls[-1][0:2] == ("network", 0)
    panel.orbital.value = 1
    assert calls[-1][0:2] == ("network", 1)
    panel.orbital_view.value = 1
    assert calls[-1][0:2] == ("orbitals", 1)
    panel.weight_percent.value = 90
    assert all(call[2]["percent"] == 90 for call in calls[-2:])
    assert panel.circle_size.value == app.circle_size.value == 2
    panel.circle_size.value = 3
    assert app.circle_size.value == 3
    assert all(call[2]["circle_scale"] == 3 for call in calls[-2:])
    app.circle_size.value = 1.5
    assert panel.circle_size.value == 1.5
    assert all(call[2]["circle_scale"] == 1.5 for call in calls[-2:])
    panel.log_hoppings.value = True
    assert calls[-1][2]["logarithmic"]
    panel.overlay.value = False
    assert panel.orbital.disabled and calls[-1][1] is None
    assert panel.results["spinless"] is result
    panel.hop_cutoff.value = 3.
    assert panel.results["spinless"] is result
    assert app._state["model"] is source_model
    assert np.max(abs(panel.simplified["spinless"][2])) < 1e-10
    assert "Download full and simplified" in panel.download.value
    app.t_text.value = "-2.5"
    assert panel.run.disabled
    assert not panel.results
    assert panel.download.value == ""


def test_spin_band_selection_uses_hamiltonian_blocks(make_app):
    from aiidalab_tb.model import NanoGrapheneTB
    app = make_app(carbon_chain(pbc=(False, False, False)))
    tb = NanoGrapheneTB(app._current_atoms())
    tb.set_hoppings([-2.7])
    model = tb.build_model(spinful=True, n_up=[.9, .8], n_dn=[.1, .2], U=3.24)
    up, down = widgets.spin_resolved_bands(model)
    assert np.mean(up) < np.mean(down)
    np.testing.assert_allclose(np.sort(np.r_[up, down]), model.solve_ham(), atol=1e-12)
    app.band_spin.value = "up"
    channels = app._band_channels(model, None, 1.62)
    assert len(channels) == 1 and channels[0][0] == "Spin up"
    np.testing.assert_allclose(channels[0][1], up - 1.62)
    app.band_spin.value = "down"
    channels = app._band_channels(model, None, 1.62)
    assert len(channels) == 1 and channels[0][0] == "Spin down"
    np.testing.assert_allclose(channels[0][1], down - 1.62)
    app.band_spin.value = "both"
    assert len(app._band_channels(model, None, 1.62)) == 2


def test_unconverged_hubbard_is_not_wannierized(make_app, monkeypatch):
    atoms = carbon_chain(pbc=(True, False, False))
    atoms.cell[0] = [10, 0, 0]
    app = make_app(atoms)
    app.u_text.value = "3.24"
    app.n_kpts.value = 5
    monkeypatch.setattr(widgets.plt, "show", lambda: widgets.plt.close("all"))
    load_computed_result(app)
    app._state["mf"].converged = False
    app.remote.code.options = [("Reviewed native worker", "worker-uuid")]
    app.remote.code.value = "worker-uuid"
    app.wannier_panel._on_run(None)
    assert "Converge the saved Hubbard" in app.remote.status.value
    assert not app.wannier_panel.results


@pytest.mark.parametrize("kind", ["spin", "orbital"])
def test_real_space_percent_redraws_cached_result_without_scf(make_app, monkeypatch, kind):
    app = make_app(carbon_chain(pbc=(False, False, False)))
    app.u_text.value = "3.24"
    monkeypatch.setattr(widgets.plt, "show", lambda: widgets.plt.close("all"))
    load_computed_result(app)
    if kind == "orbital":
        load_orbital_fixture(app)
    if kind == "spin":
        app._on_plot_spin(None)
    else:
        app._on_plot_orbital(None)
    model = app._state["model"]
    assert app._real_space_plot["kind"] == kind
    def unexpected(*args, **kwargs):
        raise AssertionError("Display percentage must not solve the Hamiltonian")
    monkeypatch.setattr(app, "_ensure_solution", unexpected)
    calls = []
    target = "plot_site_values" if kind == "spin" else "plot_orbital"
    monkeypatch.setattr(widgets, target, lambda *args, **kwargs: calls.append(kwargs))
    control = app.spin_weight if kind == "spin" else app.orbital_weight
    assert control.value == 25
    control.value = 90
    assert calls[-1]["percent"] == 90
    assert calls[-1]["circle_scale"] == 2
    app.circle_size.value = 3
    assert calls[-1]["circle_scale"] == 3
    assert app.wannier_panel.circle_size.value == 3
    app.wannier_panel.circle_size.value = 1.5
    assert calls[-1]["circle_scale"] == 1.5
    assert app.circle_size.value == 1.5
    assert app._state["model"] is model


def widget_descendants(widget):
    result = {widget}
    for child in getattr(widget, "children", ()):
        result.update(widget_descendants(child))
    return result


def test_mfh_tabs_scope_controls_to_the_matching_plot(make_app, monkeypatch):
    app = make_app(carbon_chain(pbc=(True, False, False)))
    app.t_text.value = "-2.7, 0, -0.27"
    neighbors = widget_descendants(app.neighbors_tab)
    wannier = widget_descendants(app.wannier_section)
    assert app.neighbor_shell_controls in neighbors
    assert all(box in neighbors for box in app.neighbor_shell_checkboxes.values())
    assert not neighbors.intersection(wannier)
    assert app.neighbor_shell_controls not in app.children
    assert app.shell_tol in widget_descendants(app.model_tab)
    assert app.dist_tol in widget_descendants(app.model_tab)
    assert app.scf_tol in widget_descendants(app.model_tab)
    assert app.n_kpts in widget_descendants(app.model_tab)
    assert app.energy_reference in widget_descendants(app.bands_tab)
    assert app.band_index in widget_descendants(app.real_space_tab)
    assert app.plot_out in widget_descendants(app.bands_tab)
    assert app.real_space_out in widget_descendants(app.real_space_tab)
    assert app.plot_out is not app.real_space_out

    def unexpected(*args, **kwargs):
        raise AssertionError("Switching tabs must not calculate anything")
    monkeypatch.setattr(app, "_ensure_solution", unexpected)
    for index in range(4):
        app.mfh_tabs.selected_index = index
    assert app._state["model"] is None


def test_plot_actions_select_their_tab_and_keep_outputs_separate(make_app, monkeypatch):
    app = make_app(carbon_chain(pbc=(False, False, False)))
    app.u_text.value = "3.24"
    entered = []
    monkeypatch.setattr(ipw.Output, "__enter__", lambda output: entered.append(output))
    monkeypatch.setattr(ipw.Output, "__exit__", lambda *args: None)
    monkeypatch.setattr(widgets.plt, "show", lambda: widgets.plt.close("all"))
    load_computed_result(app)
    assert app.mfh_tabs.selected_index == 1
    assert app.plot_out in entered and app.real_space_out not in entered
    model = app._state["model"]
    assert model is not None
    load_orbital_fixture(app)
    for plot in [app._on_plot_spin, app._on_plot_orbital]:
        entered.clear()
        plot(None)
        assert app.mfh_tabs.selected_index == 2
        assert app.real_space_out in entered and app.plot_out not in entered
        assert app._state["model"] is model
    cached = app._real_space_plot
    app._on_plot_bands(None)
    assert app._real_space_plot is cached
    entered.clear()
    app._on_plot_neighbors(None)
    assert app.mfh_tabs.selected_index == 3
    assert app.neighbor_out in entered
    assert app.plot_out not in entered and app.real_space_out not in entered
    assert app._state["model"] is model


def test_hubbard_edit_clears_both_persistent_plot_outputs(make_app, monkeypatch):
    app = make_app(carbon_chain(pbc=(False, False, False)))
    load_computed_result(app)
    cleared = []
    monkeypatch.setattr(app.plot_out, "clear_output", lambda **kwargs: cleared.append("bands"))
    monkeypatch.setattr(app.real_space_out, "clear_output", lambda **kwargs: cleared.append("real_space"))
    app.u_text.value = "3.24"
    assert set(cleared) == {"bands", "real_space"}
    assert app._state["model"] is None
    assert app._real_space_plot is None


def test_compact_band_toolbar_and_isovalue_defaults(make_app):
    app = make_app(carbon_chain())
    assert app.band_plot_toolbar.children == (app.btn_bands, app.plot_width, app.plot_height)
    assert app.plot_width.layout.width == app.plot_height.layout.width == "145px"
    assert (app.plot_width.value, app.plot_height.value) == (2, 6)
    assert app.orbital_weight.value == app.spin_weight.value == app.wannier_panel.weight_percent.value == 25
    assert app.scf_progress_panel in widget_descendants(app.bands_tab)
    assert app.scf_progress_panel in widget_descendants(app.real_space_tab)
    assert app.scf_progress_panel.layout.display == "none"


def test_completed_result_reports_actual_iteration_and_residual(make_app):
    app = make_app(carbon_chain(pbc=(True, False, False)))
    app.u_text.value = "3.24"
    app.n_kpts.value = 5
    _, _, mf = load_computed_result(app)
    assert mf.converged
    assert app.scf_progress.value == mf.n_iter
    assert f"{mf.density_change:.3e}" in app.scf_progress_text.value
    assert app.scf_progress.bar_style == "success"
    app._ensure_solution()
    app.scf_tol.value = 1e-6
    assert app.scf_progress_panel.layout.display == "none"
    assert app.scf_progress_text.value == ""



@pytest.mark.parametrize("periodic", [False, True])
def test_completed_scf_limit_and_convergence_are_preserved(make_app, periodic):
    app = make_app(carbon_chain(pbc=(periodic, False, False)))
    app.n_kpts.value = 5
    app.u_text.value = "3.24"
    app.scf_max_iter.value = 1
    _, _, stopped = load_computed_result(app)
    assert not stopped.converged
    assert app.scf_progress.bar_style == "warning"
    assert "Not converged" in app.scf_progress_text.value
    app.scf_max_iter.value = 200
    _, _, converged = load_computed_result(app)
    assert converged.converged
    assert app.scf_progress.value == converged.n_iter < 200
    assert app.scf_progress.bar_style == "success"
    app.u_text.value = ""
    load_computed_result(app)
    assert app.scf_progress_panel.layout.display == "none"



def test_gui_never_starts_scf_when_no_saved_result_is_open(make_app, monkeypatch):
    app = make_app(carbon_chain(pbc=(False, False, False)))
    app.u_text.value = "3.24"
    monkeypatch.setattr(widgets.NanoGrapheneTB, "solve_hubbard_mean_field",
                        lambda *a, **k: pytest.fail("GUI must not run SCF"))
    with pytest.raises(ValueError, match="Review and submit"):
        app._ensure_solution()
    app.btn_bands.click()
    app.btn_spin.click()
    app.btn_orbital.click()
    assert app._state["model"] is None



def test_assistant_draft_is_visible_and_execution_requires_review(make_app, monkeypatch):
    from aiidalab_tb.assistant import make_adapter
    ToolRegistry = pytest.importorskip("aiidalab_ai_assistant.tools").ToolRegistry
    app = make_app(carbon_chain(pbc=(False, False, False)))
    adapter = make_adapter(app)
    registry = ToolRegistry()
    adapter.register(registry)
    before = adapter.context()
    assert not before['context']['result_current']
    changed = registry.call('app_update_draft', {'expected_revision': before['revision'], 'fields': {'t_text': '-2.1'}})
    assert app.t_text.value == '-2.1' and changed['status'] == 'draft_updated'
    called=[]
    monkeypatch.setattr(app, '_on_plot_bands', lambda _: called.append(True))
    args={'action':'calculate_bands_or_levels','expected_revision':adapter.context()['revision']}
    registry.call('app_review_action',args)
    pending=registry.call('app_execute_action',args)
    assert not called and pending['status']=='awaiting_confirmation'
    registry.approve(pending['action_id'])
    assert called == [True]
    app.t_text.value = 'invalid hopping'
    assert adapter.context()['context']['validation_message']
def test_tigu_review_resources_and_double_click_do_not_submit_twice(make_app, monkeypatch):
    from aiidalab_tb import remote_services
    app = make_app(carbon_chain(pbc=(False, False, False)))
    app.remote.code.options = [("Tigu worker", "reviewed-code")]
    app.remote.code.value = "reviewed-code"
    calls = []
    monkeypatch.setattr(remote_services, "check_request_code", lambda *_: None)
    monkeypatch.setattr(remote_services, "submit_request",
                        lambda *args: (calls.append(args) or "saved-result-uuid", False))
    app.remote._review()
    assert not app.remote.submit.disabled
    app.remote.memory.value += 1
    assert app.remote.submit.disabled
    app.remote._review()
    app.remote.submit.click()
    app.remote.submit.click()
    assert len(calls) == 1 and app.remote.uuid.value == "saved-result-uuid"
    assert app.remote.submit.disabled
    app.close()


def test_tigu_mode_never_falls_back_to_local_scf(make_app, monkeypatch):
    app = make_app(carbon_chain(pbc=(False, False, False)))
    app.u_text.value = "2.0"
    monkeypatch.setattr(app, "_build_tb", lambda: pytest.fail("No local solver/graph search"))
    with pytest.raises(ValueError, match="never starts a local solver"):
        app._ensure_solution()
    app.close()


def test_reopen_tigu_result_plots_stored_bands_without_diagonalization(make_app, monkeypatch, tmp_path):
    import json
    from aiidalab_tb.remote_worker import solve, load_result
    from aiidalab_tb import widgets
    app = make_app(carbon_chain(pbc=(True, False, False)))
    request = app._remote_request()
    summary, arrays = solve(request)
    path = tmp_path / "result.npz"
    np.savez_compressed(path, summary=np.asarray(json.dumps(summary)), **arrays)
    result = load_result(path, request)
    fresh = make_app(carbon_chain(pbc=(False, False, False)))
    monkeypatch.setattr(widgets.plt, "show", lambda: None)
    monkeypatch.setattr(fresh, "_build_tb", lambda: pytest.fail("Do not rebuild the remote graph"))
    monkeypatch.setattr(result[3], "solve_ham", lambda *a, **kw: pytest.fail("Do not recalculate remote bands"))
    fresh._load_remote_result(request, result)
    np.testing.assert_allclose(fresh._state["export_bands"]["energies_tb"], arrays["band_energies"])
    assert fresh._state["signature"] == fresh._make_signature()
    assert fresh._state["last_k_vec"] is not None
    app.close()
    fresh.close()
