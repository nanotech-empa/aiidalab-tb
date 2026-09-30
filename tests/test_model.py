import numpy as np
import pytest
from ase import Atoms

from aiidalab_tb.widgets import bands_k_by_band

from aiidalab_tb.model import (
    NanoGrapheneTB,
    build_reduced_path,
    spin_balanced_occupations,
    initial_spin_density,
    interpolate_kpath,
    parse_hoppings,
    parse_k_path_1d,
    parse_optional_float,
    project_positions_to_2d,
    summarize_geometry,
)


def test_parse_hoppings_and_optional_u():
    assert parse_hoppings("-2.7, -0.2, 0.1") == [-2.7, -0.2, 0.1]
    assert parse_optional_float("") is None
    assert parse_optional_float(" 1.5 ") == 1.5
    with pytest.raises(ValueError):
        parse_hoppings(" , ")


def test_carbon_filtering_and_first_shell_for_finite_geometry():
    atoms = Atoms(
        symbols=["C", "H", "C", "C"],
        positions=[
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.42, 0.0, 0.0],
            [3.00, 0.0, 0.0],
        ],
    )
    tb = NanoGrapheneTB(atoms, shell_tol=0.05, distance_tol=0.04)
    assert tb.c_indices == [0, 2, 3]
    tb.set_hoppings([-2.7])
    assert np.isclose(tb.shell_distances[0], 1.42)
    assert tb.bonds_by_shell[1] == [(0, 1, (0, 0, 0), pytest.approx(1.42))]


def test_no_carbon_structure_is_rejected():
    atoms = Atoms(symbols=["H", "H"], positions=[[0, 0, 0], [0, 0, 1]])
    with pytest.raises(ValueError, match="No carbon"):
        NanoGrapheneTB(atoms)


def test_k_path_helpers():
    labels, nodes = parse_k_path_1d("G X gamma")
    assert labels == ["G", "X", "G"]
    assert nodes.tolist() == [[0.0], [0.5], [0.0]]
    kpts, kdist, knode = interpolate_kpath(nodes, n_total=5)
    assert kpts.shape[1] == 1
    assert np.all(np.diff(kdist) >= 0)
    assert knode[0] == 0.0
    assert knode[-1] == kdist[-1]


def test_build_reduced_path_for_finite_and_1d_periodic_systems():
    finite = NanoGrapheneTB(
        Atoms(symbols=["C", "C"], positions=[[0, 0, 0], [1.42, 0, 0]])
    )
    assert build_reduced_path(finite) == (None, None, None, None)

    periodic = NanoGrapheneTB(
        Atoms(
            symbols=["C"],
            positions=[[0, 0, 0]],
            cell=[[2.46, 0, 0], [0, 8, 0], [0, 0, 8]],
            pbc=[True, False, False],
        )
    )
    k_vec, k_dist, k_node, labels = build_reduced_path(periodic, n_kpath=7)
    assert k_vec.shape[1] == 1
    assert len(k_dist) == len(k_vec)
    assert labels == [r"$\Gamma$", "$X$", r"$\Gamma$"]
    assert k_node[-1] == k_dist[-1]


def test_initial_spin_density_is_reproducible_and_modes_are_distinct():
    up_a, dn_a = initial_spin_density(4, seed=7)
    up_b, dn_b = initial_spin_density(4, seed=7)
    assert np.allclose(up_a, up_b)
    assert np.allclose(dn_a, dn_b)
    up_fm, dn_fm = initial_spin_density(3, init_spin="fm")
    assert np.allclose(up_fm, 0.55)
    assert np.allclose(dn_fm, 0.45)


def test_projection_and_summary():
    atoms = Atoms(
        symbols=["C", "C", "H"],
        positions=[[0, 0, 0], [2, 1, 0], [0, 0, 1]],
        pbc=[True, False, False],
    )
    xy, axes = project_positions_to_2d(atoms.get_positions())
    assert xy.shape == (3, 2)
    assert axes.tolist() == [0, 2]
    summary = summarize_geometry(atoms)
    assert "3 atoms" in summary
    assert "2 carbon" in summary
    assert "periodic directions = [0]" in summary



def test_finite_pythtb_model_does_not_pass_lattice_vector_to_hoppings():
    pytest.importorskip("pythtb")
    atoms = Atoms(
        symbols=["C", "C"],
        positions=[[0.0, 0.0, 0.0], [1.42, 0.0, 0.0]],
        pbc=[False, False, False],
    )
    tb = NanoGrapheneTB(atoms)
    tb.set_hoppings([-2.7])
    model = tb.build_model()
    levels = np.ravel(np.array(model.solve_ham()))
    assert levels.shape == (2,)
    assert np.allclose(np.sort(levels), [-2.7, 2.7])


def test_finite_hubbard_mean_field_works_without_periodic_k_vector():
    pytest.importorskip("pythtb")
    atoms = Atoms(
        symbols=["C", "C"],
        positions=[[0.0, 0.0, 0.0], [1.42, 0.0, 0.0]],
        pbc=[False, False, False],
    )
    tb = NanoGrapheneTB(atoms)
    tb.set_hoppings([-2.7])
    result = tb.solve_hubbard_mean_field(U=1.0, max_iter=5)
    assert result.evals.shape == (4,)
    assert result.spin_density.shape == (2,)


def test_bands_k_by_band_accepts_transposed_pythtb_shapes():
    bands = np.arange(6).reshape(3, 2)
    assert bands_k_by_band(bands, n_kpts=3).shape == (3, 2)
    assert bands_k_by_band(bands.T, n_kpts=3).shape == (3, 2)


def test_spin_balanced_occupations_enforces_equal_spin_filling():
    evals = np.array([[0.0, 0.1, 1.0, 1.1]])
    evecs = np.zeros((1, 4, 2, 2), dtype=float)
    evecs[0, 0, 0, 0] = 1.0
    evecs[0, 1, 0, 0] = 1.0
    evecs[0, 2, 0, 1] = 1.0
    evecs[0, 3, 0, 1] = 1.0

    occ = spin_balanced_occupations(evals, evecs, n_electrons_per_cell=2.0)

    assert occ.tolist() == [[1.0, 0.0, 1.0, 0.0]]


@pytest.mark.parametrize("count", [3, 4, 5, 38, 41, 201])
def test_interpolated_path_has_exact_count_and_correct_node_positions(count):
    _, nodes = parse_k_path_1d("G X G")
    points, distance, node_distance = interpolate_kpath(nodes, n_total=count)
    assert points.shape == (count, 1)
    assert distance.shape == (count,)
    np.testing.assert_allclose(node_distance, [0.0, 0.5, 1.0])
    for node, position in zip(nodes, node_distance):
        index = np.flatnonzero(np.isclose(distance, position))
        assert len(index) == 1
        np.testing.assert_allclose(points[index[0]], node)
    np.testing.assert_allclose(points[[0, -1]], nodes[[0, -1]])


def test_interpolated_path_requires_enough_points_for_all_nodes():
    _, nodes = parse_k_path_1d("G X G")
    with pytest.raises(ValueError, match="at least 3 k points"):
        interpolate_kpath(nodes, n_total=2)


@pytest.mark.parametrize("periodic", [False, True])
def test_hubbard_dimer_has_expected_raw_offset_and_centered_spectrum(periodic):
    atoms = Atoms("C2", positions=[[0, 0, 0], [1.42, 0, 0]],
                  cell=[10, 10, 10], pbc=[periodic, False, False])
    tb = NanoGrapheneTB(atoms)
    tb.set_hoppings([-2.7])
    # Exact nonmagnetic dimer: E = U/2 +/- |t|, twice for spin.
    model = tb.build_model(spinful=True, n_up=[.5, .5], n_dn=[.5, .5], U=3.24)
    evals = np.asarray(model.solve_ham(**({"k_pts": [[.17]]} if periodic else {})))
    np.testing.assert_allclose(np.ravel(evals), [-1.08, -1.08, 4.32, 4.32], atol=1e-12)
    np.testing.assert_allclose(np.ravel(evals) - 1.62, [-2.7, -2.7, 2.7, 2.7], atol=1e-12)


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("tol, max_iter, converged", [(1.0, 10, True), (1e-16, 5, False)])
def test_scf_callback_reports_mixed_residual_without_changing_solution(periodic, tol, max_iter, converged):
    from aiidalab_tb.model import solve_hubbard_mean_field_periodic
    atoms = Atoms("C2", positions=[[0, 0, 0], [1.42, 0, 0]],
                  cell=[2.84, 10, 10], pbc=[periodic, False, False])
    tb = NanoGrapheneTB(atoms)
    tb.set_hoppings([-2.7])
    solve = (lambda **kwargs: solve_hubbard_mean_field_periodic(tb, nk1=5, **kwargs)) if periodic else tb.solve_hubbard_mean_field
    baseline = solve(U=3.24, tol=tol, max_iter=max_iter)
    updates = []
    result = solve(U=3.24, tol=tol, max_iter=max_iter,
                   progress_callback=lambda iteration, error: updates.append((iteration, error)))
    assert result.converged == baseline.converged == converged
    assert result.n_iter == baseline.n_iter == (1 if converged else max_iter)
    assert [step for step, _ in updates] == list(range(1, result.n_iter + 1))
    assert updates[-1][1] == result.density_change == baseline.density_change
    assert all(np.isfinite(error) and error >= 0 for _, error in updates)
    for attribute in ["n_up", "n_dn", "evals", "evecs", "spin_density", "charge_density"]:
        np.testing.assert_array_equal(getattr(result, attribute), getattr(baseline, attribute))
    assert result.total_energy_proxy == baseline.total_energy_proxy
