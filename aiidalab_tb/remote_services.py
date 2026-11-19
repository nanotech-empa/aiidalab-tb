"""Short-lived AiiDA access for native PythTB jobs on any configured computer."""

import hashlib
from io import BytesIO
import json
import shutil
import tempfile

from .remote_worker import PROTOCOL, engine_identity, load_result, request_identity


def check_code(code):
    computer = code.computer
    from aiida import orm
    user = orm.User.collection.get_default()
    if (code.default_calc_job_plugin != "empa_tb.calculate"
            or computer is None or code.is_hidden
            or not computer.is_user_configured(user)
            or not computer.is_user_enabled(user)):
        raise ValueError("Select an enabled, configured native PythTB Code.")
    identity = code.base.extras.get("pythtb_worker", {})
    if identity.get("protocol") != PROTOCOL or identity.get("engine_sha256") != engine_identity():
        raise ValueError("The worker does not match this app's reviewed numerical source.")
    if not {"solve", "orbital", "wannier"} <= set(identity.get("capabilities", [])):
        raise ValueError("Select a complete native PythTB worker supporting models, orbitals and Wannier.")


def check_request_code(code_uuid, request):
    from aiida import orm
    code = orm.load_code(code_uuid)
    check_code(code)
    if request.get("operation") == "wannier":
        expected = request["postprocess_engine_sha256"]
        if code.base.extras.get("pythtb_worker", {}).get("postprocess_engine_sha256") != expected:
            raise ValueError("Select the Code built from this reviewed Wannier implementation.")


def available_codes():
    from aiida import orm
    result = []
    query = orm.QueryBuilder().append(orm.InstalledCode, filters={"attributes.input_plugin": "empa_tb.calculate"})
    for (code,) in query.all():
        try:
            check_code(code)
        except ValueError:
            continue
        result.append((code.full_label, code.uuid))
    return sorted(result)


def resource_options(threads, memory_mib, walltime):
    for name, value in (("threads", threads), ("memory", memory_mib), ("walltime", walltime)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"Choose a positive integer {name}.")
    return {"resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1,
                          "num_cores_per_mpiproc": threads},
            "max_memory_kb": memory_mib * 1024, "max_wallclock_seconds": walltime,
            "withmpi": False,
            "environment_variables": {name: str(threads) for name in
                                      ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
            | {"MPLBACKEND": "Agg"}}


def submission_identity(code_uuid, request, options):
    return hashlib.sha256(json.dumps([code_uuid, request, options], sort_keys=True,
                                     allow_nan=False).encode()).hexdigest()


def submit_request(code_uuid, request, threads, memory_mib, walltime, recompute=False):
    from aiida import engine, orm
    from .remote_calculation import PythtbCalculation

    options = resource_options(threads, memory_mib, walltime)
    code = orm.load_code(code_uuid)
    check_code(code)
    check_request_code(code_uuid, request)
    code.computer.get_scheduler().create_job_resource(**options["resources"])
    if request["engine_sha256"] != engine_identity():
        raise ValueError("The reviewed app source changed; review again.")
    digest = submission_identity(code.uuid, request, options)
    if not recompute:
        query = orm.QueryBuilder().append(orm.CalcJobNode,
            filters={"process_type": "aiida.calculations:empa_tb.calculate",
                     "extras.empa_pythtb_request": digest}, tag="job")
        query.order_by({"job": {"ctime": "desc"}})
        for (node,) in query.all():
            if not node.is_terminated or node.exit_status in (0, 302):
                return node.uuid, True
    inputs = {"code": code, "request": orm.Dict(dict=request),
              "metadata": {"label": {"orbital": "PythTB orbital", "wannier": "PythTB Wannier"}.get(request.get("operation"), "PythTB model"),
                           "options": options}}
    source_request = request.get("base_request", request)
    if request.get("operation") in ("orbital", "wannier"):
        parent = orm.load_node(request["reference_uuid"])
        if (parent.process_type != "aiida.calculations:empa_tb.calculate"
                or not parent.is_terminated or parent.exit_status not in (0, 302)
                or parent.inputs.request.get_dict() != source_request):
            raise ValueError("Select the completed source-matching model calculation.")
        inputs["reference_result"] = parent.outputs.retrieved
        inputs["reference_request"] = parent.inputs.request
    if source_request.get("source_structure_uuid"):
        source = orm.load_node(source_request["source_structure_uuid"])
        if not isinstance(source, orm.StructureData):
            raise ValueError("The saved source must be StructureData.")
        inputs["source_structure"] = source
    node = engine.submit(PythtbCalculation, **inputs)
    node.base.extras.set("empa_pythtb_request", digest)
    return node.uuid, False


def read_result(uuid):
    from aiida import orm
    node = orm.load_node(uuid)
    if node.process_type != "aiida.calculations:empa_tb.calculate":
        raise ValueError("Open a native PythTB calculation UUID.")
    if not node.is_terminated:
        raise ValueError(f"{node.process_state.value}; paused={node.paused}. No new job was submitted.")
    if node.exit_status not in (0, 302):
        raise ValueError(f"PythTB failed with exit {node.exit_status}; inspect its native output.")
    request = node.inputs.request.get_dict()
    with tempfile.TemporaryFile() as target:
        with node.outputs.retrieved.base.repository.open("result.npz", "rb") as stream:
            shutil.copyfileobj(stream, target, length=1024 * 1024)
        target.seek(0)
        result = load_result(target, request)
    return request, result


def orbital_request(reference_uuid, band_index, k_index):
    """Reference saved mean-field/graph data; never rerun SCF to request an orbital."""
    from aiida import orm
    node = orm.load_node(reference_uuid)
    if (node.process_type != "aiida.calculations:empa_tb.calculate"
            or not node.is_terminated or node.exit_status not in (0, 302)):
        raise ValueError("Open a completed native model calculation first.")
    base = node.inputs.request.get_dict()
    if base.get("operation", "solve") != "solve" or base.get("engine_sha256") != engine_identity():
        raise ValueError("Use a source-matching model calculation for the orbital.")
    if type(band_index) is not int or band_index < 0 or type(k_index) is not int or k_index < 0:
        raise ValueError("Choose nonnegative integer orbital and k-point indices.")
    return {"protocol": PROTOCOL, "engine_sha256": engine_identity(), "operation": "orbital",
            "reference_uuid": str(node.uuid), "base_request": base,
            "base_request_sha256": request_identity(base),
            "band_index": band_index, "k_index": k_index}


def wannier_request(reference_uuid, settings):
    from aiida import orm
    from .remote_wannier import postprocess_identity, validate_settings
    node = orm.load_node(reference_uuid)
    if (node.process_type != "aiida.calculations:empa_tb.calculate" or not node.is_finished_ok
            or node.inputs.request.get_dict().get("operation", "solve") != "solve"):
        raise ValueError("Open the completed source model before Wannierization.")
    base = node.inputs.request.get_dict()
    if base["engine_sha256"] != engine_identity():
        raise ValueError("The saved model does not match this worker's numerical source.")
    validate_settings(settings, base["atoms"]["numbers"].count(6), sum(base["atoms"]["pbc"]))
    return {"protocol": PROTOCOL, "engine_sha256": engine_identity(), "operation": "wannier",
            "postprocess_engine_sha256": postprocess_identity(), "reference_uuid": str(node.uuid),
            "base_request": base, "base_request_sha256": request_identity(base),
            "wannier_settings": settings}
