"""Local/remote parity and stored-model orbital work, without native submissions."""
from io import BytesIO
import json

from ase.build import graphene_nanoribbon, molecule
import numpy as np
import pytest

from aiidalab_tb.model import NanoGrapheneTB
from aiidalab_tb.numerics import get_state_vector
from aiidalab_tb.remote_worker import (PROTOCOL, engine_identity, load_result,
                                      request_identity, solve, solve_orbital)


def request(atoms, interaction=None):
    return {"protocol": PROTOCOL, "engine_sha256": engine_identity(),
            "atoms": {"numbers": atoms.numbers.tolist(), "positions": atoms.positions.tolist(),
                      "cell": atoms.cell.array.tolist(), "pbc": atoms.pbc.tolist()},
            "hoppings": [-2.7], "shell_tol": .12, "distance_tol": .1,
            "U": interaction, "scf_tol": 1e-8, "scf_max_iter": 500,
            "n_kpts": 41, "k_path": "G X G"}


def saved(summary, arrays):
    stream = BytesIO()
    np.savez_compressed(stream, summary=np.asarray(json.dumps(summary)), **arrays)
    stream.seek(0)
    return stream


@pytest.mark.parametrize("periodic", [False, True])
def test_orbital_job_reuses_model_without_scf_or_neighbor_search(monkeypatch, periodic):
    atoms = (graphene_nanoribbon(3.5, 1, type="armchair", saturated=True, vacuum=8)
             if periodic else molecule("C6H6"))
    base = request(atoms, 2.0 if periodic else None)
    summary, arrays = solve(base)
    assert summary["status"] == "completed"
    if periodic:
        assert summary["n_carbon"] == 14
        assert "mf_evecs" not in arrays
        np.testing.assert_allclose(np.sum(arrays["mf_charge_density"]), 14, atol=1e-8)
    else:
        np.testing.assert_allclose(np.sort(arrays["band_energies"]),
                                   [-5.4, -2.7, -2.7, 2.7, 2.7, 5.4], atol=1e-10)
    orbital = {"protocol": PROTOCOL, "engine_sha256": engine_identity(),
               "operation": "orbital", "reference_uuid": "stored-model-uuid",
               "base_request": base, "base_request_sha256": request_identity(base),
               "band_index": 0, "k_index": 0}
    _, _, _, model, mf = load_result(saved(summary, arrays), base)
    kpoint = arrays["k_vec"][0] if periodic else None
    values, vector = get_state_vector(model, 0, kpoint, spinful=mf is not None)

    def forbidden(*args, **kwargs):
        pytest.fail("Stored orbital evaluation must not repeat model construction/SCF")
    monkeypatch.setattr(NanoGrapheneTB, "set_hoppings", forbidden)
    monkeypatch.setattr(NanoGrapheneTB, "solve_hubbard_mean_field", forbidden)
    monkeypatch.setattr("aiidalab_tb.remote_worker.solve_hubbard_mean_field_periodic", forbidden)
    result, outputs = solve_orbital(orbital, saved(summary, arrays))
    assert result["reused_mean_field"]
    assert result["request_sha256"] == request_identity(orbital)
    np.testing.assert_allclose(outputs["orbital_eigenvalues"], values, atol=1e-12)
    # Phase-independent state comparison.
    np.testing.assert_allclose(np.abs(np.vdot(outputs["orbital_vector"], vector)), 1, atol=1e-12)
    assert outputs["orbital_vector"].shape == vector.shape
    assert result["orbital_selection"] == {"band_index": 0, "k_index": 0}
    loaded = load_result(saved(result, outputs), orbital)
    np.testing.assert_array_equal(loaded[1]["band_energies"], arrays["band_energies"])


def test_orbital_rejects_changed_reference_and_out_of_range_selection():
    base = request(molecule("C6H6"))
    summary, arrays = solve(base)
    orbital = {"protocol": PROTOCOL, "engine_sha256": engine_identity(),
               "operation": "orbital", "reference_uuid": "saved", "base_request": base,
               "base_request_sha256": request_identity(base), "band_index": 6, "k_index": 0}
    with pytest.raises(ValueError, match="Band index"):
        solve_orbital(orbital, saved(summary, arrays))
    orbital["band_index"] = 0
    orbital["base_request_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="identity changed"):
        solve_orbital(orbital, saved(summary, arrays))


def test_gui_orbital_review_builds_request_from_saved_model(aiida_profile, monkeypatch):
    """Exercise the service used by Review orbital job, without submission."""
    from aiida import orm
    from aiida.common.links import LinkType
    from aiida.engine import ProcessState
    from aiidalab_tb.remote_services import orbital_request

    base = request(molecule("C6H6"))
    inputs = orm.Dict(dict=base).store()
    node = orm.CalcJobNode(process_type="aiida.calculations:empa_tb.calculate")
    node.base.links.add_incoming(inputs, link_type=LinkType.INPUT_CALC, link_label="request")
    node.store()
    node.set_process_state(ProcessState.FINISHED)
    node.set_exit_status(0)
    node.seal()

    def forbidden(*args, **kwargs):
        pytest.fail("Orbital review must not submit or solve a model")
    monkeypatch.setattr("aiida.engine.submit", forbidden)
    monkeypatch.setattr("aiidalab_tb.remote_worker.solve", forbidden)
    result = orbital_request(node.uuid, 0, 0)
    assert result["reference_uuid"] == node.uuid
    assert result["base_request"] == base
    assert result["base_request_sha256"] == request_identity(base)
    assert result["operation"] == "orbital"


def test_code_selection_supports_direct_local_and_slurm_remote(aiida_profile, tmp_path):
    from aiida import orm
    from aiidalab_tb.remote_services import available_codes, check_code
    from aiida.plugins import TransportFactory
    for label, host, transport, scheduler in [
            ("local", "localhost", "core.local", "core.direct"),
            ("remote", "a-different-host.example", "core.ssh_async", "core.slurm")]:
        computer = orm.Computer(label=label, hostname=host, transport_type=transport,
                                scheduler_type=scheduler, workdir=str(tmp_path / label)).store()
        orm.AuthInfo(computer=computer, user=orm.User.collection.get_default()).store()
        code = orm.InstalledCode(label="pythtb", computer=computer,
                                 filepath_executable="/verified/bin/empa-tb-worker",
                                 default_calc_job_plugin="empa_tb.calculate").store()
        from aiidalab_tb.native_driver import manifest
        code.base.extras.set("pythtb_worker", manifest())
        check_code(code)
        assert code.uuid in [v for _, v in available_codes()]
        computer.get_authinfo(orm.User.collection.get_default()).enabled = False
        with pytest.raises(ValueError, match="enabled"):
            check_code(code)
        assert code.uuid not in [v for _, v in available_codes()]
