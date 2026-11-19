"""Portable PythTB worker using the app's unchanged numerical implementation.

JSON input and NPZ output contain plain arrays/data, never serialized Python
functions or objects. This module imports neither AiiDA nor notebook widgets.
"""

from __future__ import annotations

import argparse
from dataclasses import fields
import hashlib
import json
from pathlib import Path

from ase import Atoms
import numpy as np

from .model import MeanFieldResult, NanoGrapheneTB, build_reduced_path, solve_hubbard_mean_field_periodic
from .numerics import get_state_vector, spin_resolved_bands

PROTOCOL = "empa-pythtb/v1"


def engine_identity():
    names = ("model.py", "numerics.py", "remote_worker.py")
    hashes = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
              for name in names}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def request_identity(request):
    return hashlib.sha256(json.dumps(request, sort_keys=True, allow_nan=False).encode()).hexdigest()


def build_model(request, graph=None):
    if request.get("protocol") != PROTOCOL or request.get("engine_sha256") != engine_identity():
        raise ValueError("Select a worker built from the same reviewed model.py source as the app.")
    data = request["atoms"]
    atoms = Atoms(numbers=data["numbers"], positions=data["positions"],
                  cell=data["cell"], pbc=data["pbc"])
    tb = NanoGrapheneTB(atoms, shell_tol=request["shell_tol"],
                        distance_tol=request["distance_tol"], r_max=request.get("r_max", 1))
    if graph is None:
        tb.set_hoppings(request["hoppings"])
    else:
        # Restore the worker's actual connectivity; do not repeat the O(N²)
        # shell search on the notebook host when reopening a large model.
        tb.t_shell = {int(key): value for key, value in graph["t_shell"].items()}
        tb.shell_distances = graph["shell_distances"]
        tb.bonds_by_shell = {int(key): [(int(i), int(j), tuple(R), distance)
                                      for i, j, R, distance in values]
                             for key, values in graph["bonds_by_shell"].items()}
    return tb


def solve(request):
    """Run exactly the finite/periodic routines already used by the local app."""
    request_identity(request)  # Reject non-finite JSON before any numerical work.
    tb = build_model(request)
    interaction = request.get("U")
    mf = None
    if interaction is not None:
        options = {"U": interaction, "filling": "half", "tol": request["scf_tol"],
                   "max_iter": request["scf_max_iter"]}
        if tb.periodic:
            mf = solve_hubbard_mean_field_periodic(tb, nk1=request["n_kpts"], **options)
        else:
            mf = tb.solve_hubbard_mean_field(**options)
        model = tb.build_model(spinful=True, n_up=mf.n_up, n_dn=mf.n_dn, U=interaction)
    else:
        model = tb.build_model(spinful=False)
    k_vec, k_dist, k_node, labels = build_reduced_path(
        tb, n_kpath=request["n_kpts"], path_text=request["k_path"])
    kwargs = {"k_pts": k_vec} if k_vec is not None else {}
    arrays = {"band_energies": np.asarray(model.solve_ham(**kwargs))}
    if model.spinful:
        up, down = spin_resolved_bands(model, k_vec)
        arrays.update(energies_up=up, energies_down=down)
    if k_vec is not None:
        arrays.update(k_vec=k_vec, k_dist=k_dist, k_node=k_node)
    summary = {"protocol": PROTOCOL, "request_sha256": request_identity(request),
               "engine_sha256": engine_identity(), "spinful": interaction is not None,
               "n_carbon": tb.n, "periodic_dirs": tb.periodic_dirs,
               "mf": None, "status": "completed", "k_labels": labels,
               "graph": {"t_shell": tb.t_shell, "shell_distances": tb.shell_distances,
                         "bonds_by_shell": tb.bonds_by_shell}}
    if mf is not None:
        summary["mf"] = {}
        for field in fields(mf):
            value = getattr(mf, field.name)
            if field.name == "evecs":
                # A full-BZ vector cube can dwarf the model itself. Requested
                # orbitals are evaluated separately from the stored densities.
                continue
            if isinstance(value, np.ndarray):
                arrays["mf_" + field.name] = value
            elif isinstance(value, np.generic):
                summary["mf"][field.name] = value.item()
            else:
                summary["mf"][field.name] = value
        summary["status"] = "completed" if mf.converged else "not_converged"
        summary["full_mf_eigenvectors_stored"] = False
    return summary, arrays


def load_result(path, request):
    with np.load(path, allow_pickle=False) as stored:
        summary = json.loads(str(stored["summary"]))
        if (summary.get("protocol") != PROTOCOL
                or summary.get("request_sha256") != request_identity(request)
                or summary.get("engine_sha256") != engine_identity()):
            raise ValueError("This result belongs to different model inputs or worker source.")
        arrays = {name: stored[name].copy() for name in stored.files if name != "summary"}
    source = request.get("base_request", request)
    tb = build_model(source, summary["graph"])
    mf = None
    if summary["mf"] is not None:
        data = dict(summary["mf"])
        for name, value in arrays.items():
            if name.startswith("mf_"):
                data[name[3:]] = value
        data.setdefault("evecs", None)  # Not needed to reconstruct the frozen MF Hamiltonian.
        mf = MeanFieldResult(**data)
    model = tb.build_model(spinful=mf is not None,
                          **({"n_up": mf.n_up, "n_dn": mf.n_dn, "U": source["U"]} if mf else {}))
    return summary, arrays, tb, model, mf


def solve_orbital(request, reference):
    """Evaluate one requested state using stored graph and MF densities, without SCF."""
    if (request.get("protocol") != PROTOCOL or request.get("engine_sha256") != engine_identity()
            or request.get("operation") != "orbital"):
        raise ValueError("Use a source-matching orbital request.")
    base = request["base_request"]
    if (base.get("operation", "solve") != "solve"
            or request.get("base_request_sha256") != request_identity(base)):
        raise ValueError("The saved model request identity changed.")
    summary, arrays, tb, model, mf = load_result(reference, base)
    band, index = request["band_index"], request["k_index"]
    if type(band) is not int or band < 0 or type(index) is not int or index < 0:
        raise ValueError("Choose nonnegative integer orbital and k-point indices.")
    if tb.periodic:
        points = arrays["k_vec"]
        if index >= len(points):
            raise ValueError("The k-point index is outside the stored band path.")
        k_vec = points[index]
    else:
        if index:
            raise ValueError("A finite model has only k-point index zero.")
        k_vec = None
    evals, vector = get_state_vector(model, band, k_vec, spinful=mf is not None)
    arrays.update(orbital_eigenvalues=evals, orbital_vector=vector)
    summary.update(request_sha256=request_identity(request), operation="orbital",
                   reference_uuid=request["reference_uuid"], base_request_sha256=request_identity(base),
                   orbital_selection={"band_index": band, "k_index": index},
                   reused_mean_field=True)
    return summary, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path)
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--manifest", action="store_true")
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.manifest:
        from importlib.metadata import version
        print(json.dumps({"protocol": PROTOCOL, "engine_sha256": engine_identity(),
                          "pythtb_version": version("pythtb")}))
        return
    if not args.input or not args.output:
        parser.error("Supply input JSON and output NPZ")
    request = json.loads(args.input.read_text())
    if request.get("operation", "solve") == "orbital":
        if args.reference is None:
            parser.error("Orbital evaluation requires --reference with the saved model NPZ.")
        summary, arrays = solve_orbital(request, args.reference)
    elif request.get("operation", "solve") == "solve":
        summary, arrays = solve(request)
    else:
        parser.error("Unsupported calculation operation.")
    np.savez_compressed(args.output, summary=np.asarray(json.dumps(summary)), **arrays)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
