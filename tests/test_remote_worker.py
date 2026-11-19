"""Numerical/source identity for the native Tigu worker; no AiiDA jobs."""

import json

import numpy as np
import pytest
from ase import Atoms

from aiidalab_tb.model import NanoGrapheneTB, solve_hubbard_mean_field_periodic
from aiidalab_tb.remote_worker import PROTOCOL, engine_identity, load_result, solve


def request(periodic=False, U=None):
    atoms = Atoms('C2', positions=[[0, 0, 0], [1.42, 0, 0]],
                  cell=[2.84, 12, 12], pbc=[periodic, False, False])
    return {'protocol': PROTOCOL, 'engine_sha256': engine_identity(),
            'atoms': {'numbers': atoms.numbers.tolist(), 'positions': atoms.positions.tolist(),
                      'cell': atoms.cell.array.tolist(), 'pbc': atoms.pbc.tolist()},
            'hoppings': [-2.7], 'shell_tol': .12, 'distance_tol': .08,
            'U': U, 'scf_tol': 1e-8, 'scf_max_iter': 300, 'n_kpts': 11, 'k_path': 'G X G'}


@pytest.mark.parametrize('periodic', [False, True])
@pytest.mark.parametrize('U', [None, 2.0])
def test_worker_matches_existing_local_solver_and_roundtrips(tmp_path, periodic, U):
    data = request(periodic, U)
    summary, arrays = solve(data)
    path = tmp_path / 'result.npz'
    np.savez_compressed(path, summary=np.asarray(json.dumps(summary)), **arrays)
    restored, loaded, tb, model, mf = load_result(path, data)
    assert restored['request_sha256'] == summary['request_sha256']
    assert tb.t_shell == {1: -2.7}
    original = NanoGrapheneTB(tb.atoms, shell_tol=.12, distance_tol=.08)
    original.set_hoppings([-2.7])
    assert original.bonds_by_shell == tb.bonds_by_shell
    if U is not None:
        options = dict(U=U, filling='half', tol=1e-8, max_iter=300)
        expected = (solve_hubbard_mean_field_periodic(original, nk1=11, **options)
                    if periodic else original.solve_hubbard_mean_field(**options))
        np.testing.assert_allclose(mf.evals, expected.evals, atol=1e-13)
        np.testing.assert_allclose(mf.n_up, expected.n_up, atol=1e-13)
        np.testing.assert_allclose(mf.n_dn, expected.n_dn, atol=1e-13)
        assert mf.converged == expected.converged and mf.n_iter == expected.n_iter
    k = {'k_pts': loaded['k_vec']} if periodic else {}
    np.testing.assert_allclose(loaded['band_energies'], model.solve_ham(**k), atol=1e-13)


def test_different_source_or_request_never_reuses_a_result(tmp_path):
    data = request()
    wrong = {**data, 'engine_sha256': '0' * 64}
    with pytest.raises(ValueError, match='same reviewed'):
        solve(wrong)
    summary, arrays = solve(data)
    path = tmp_path / 'result.npz'
    np.savez_compressed(path, summary=np.asarray(json.dumps(summary)), **arrays)
    with pytest.raises(ValueError, match='different model'):
        load_result(path, {**data, 'hoppings': [-3.0]})
