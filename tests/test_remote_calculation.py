"""Exercise real native job preparation without submitting any process."""

import json
from types import SimpleNamespace

from aiida import orm
from aiida.common import AttributeDict
from aiida.common.folders import SandboxFolder
import pytest

from aiidalab_tb.remote_calculation import PythtbCalculation
from aiidalab_tb.remote_services import resource_options
from aiidalab_tb.remote_worker import PROTOCOL, engine_identity

pytest_plugins = ["aiida.tools.pytest_fixtures"]


def test_native_builder_serial_command_and_exact_input(aiida_profile, tmp_path):
    request = {"protocol": PROTOCOL, "engine_sha256": engine_identity(),
               "hoppings": [-2.7], "selected_geometry": "unchanged"}
    calc = SimpleNamespace(inputs=AttributeDict({
        "request": orm.Dict(dict=request), "code": SimpleNamespace(uuid="selected-code-uuid")}))
    with SandboxFolder(filepath=tmp_path) as folder:
        info = PythtbCalculation.prepare_for_submission(calc, folder)
        with folder.open("input.json") as stream:
            assert json.load(stream) == request
    assert info.codes_info[0].code_uuid == "selected-code-uuid"
    assert info.codes_info[0].cmdline_params == ["input.json", "result.npz"]
    assert info.codes_info[0].withmpi is False
    assert info.retrieve_list == ["result.npz", "worker.out"]


@pytest.mark.parametrize('threads', [1, 2, 4, 8])
def test_single_process_blas_threads_match_slurm_resources(threads):
    options = resource_options(threads, 4096, 1200)
    assert options["resources"] == {"num_machines": 1, "num_mpiprocs_per_machine": 1,
                                    "num_cores_per_mpiproc": threads}
    assert options["max_memory_kb"] == 4096 * 1024
    assert {options["environment_variables"][k] for k in
            ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")} == {str(threads)}
    assert options["environment_variables"]["MPLBACKEND"] == "Agg"
    assert options["withmpi"] is False


@pytest.mark.parametrize('values', [(0, 4096, 1200), (1, -1, 1200), (1, 4096, 0)])
def test_invalid_requested_resources_rejected_before_submission(values):
    with pytest.raises(ValueError, match='positive integer'):
        resource_options(*values)
