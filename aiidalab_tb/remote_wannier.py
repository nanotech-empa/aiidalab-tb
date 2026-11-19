"""Native Wannier localization of an unchanged saved TB/MFH model."""

from dataclasses import fields
from copy import deepcopy
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import numpy as np
from .remote_worker import PROTOCOL, engine_identity, load_result, request_identity
from .wannier import (
    WannierResult,
    wannierize,
    simplify_wannier_model,
    model_from_wannier_hoppings,
)
from .wannier_io import export_results


def periodic_frame(tb):
    """Re-express an exact stored graph in PythTB's 1D Cartesian-X frame.

    Cyclic lattice-row permutation and a proper orthogonal Cartesian rotation
    preserve handedness, atom/site order, distances, bond amplitudes and H(k).
    No neighbor detection, fitting, SCF or geometry-node modification occurs.
    """
    axis = tb.periodic_dirs[0]
    order = np.roll(np.arange(3), -axis)
    cell = tb.cell[order]
    first = cell[0] / np.linalg.norm(cell[0])
    second = cell[1] - np.dot(cell[1], first) * first
    second /= np.linalg.norm(second)
    rotation = np.column_stack((first, second, np.cross(first, second)))
    framed = deepcopy(tb)
    framed.pos = tb.pos @ rotation
    framed.cell = cell @ rotation
    framed.pbc = tb.pbc[order].copy()
    framed.periodic_dirs = [0]
    framed.bonds_by_shell = {
        shell: [
            (i, j, tuple(np.asarray(R)[order]), distance) for i, j, R, distance in bonds
        ]
        for shell, bonds in tb.bonds_by_shell.items()
    }
    framed.hopping_pair_override = {
        (i, j, tuple(np.asarray(R)[order])): value
        for (i, j, R), value in tb.hopping_pair_override.items()
    }
    inverse_error = float(np.max(np.abs(framed.pos @ rotation.T - tb.pos)))
    if (
        not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-13)
        or inverse_error > 1e-10
    ):
        raise ValueError("The native Wannier coordinate frame is not reversible.")
    return (
        framed,
        rotation,
        {
            "lattice_row_order": order.tolist(),
            "cartesian_rotation": rotation.tolist(),
            "inverse_position_error_A": inverse_error,
            "original_periodic_axis": int(axis),
            "native_periodic_axis": 0,
            "coordinates_returned_in_original_frame": True,
        },
    )


def postprocess_identity():
    names = ("wannier.py", "wannier_io.py", "remote_wannier.py", "native_driver.py")
    hashes = {
        name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in names
    }
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def validate_settings(settings, n_carbon, periodic_count):
    if periodic_count != 1:
        raise ValueError("Choose exactly one periodic direction for Wannierization.")
    if (
        type(settings["n_wannier"]) is not int
        or not 1 <= settings["n_wannier"] <= n_carbon
    ):
        raise ValueError("Choose 1 to the number of carbon orbitals per spin.")
    if type(settings["nk"]) is not int or settings["nk"] < 5 or settings["nk"] % 2 != 1:
        raise ValueError("Use an odd Wannier mesh of at least 5 points.")
    if (
        settings["max_iter"] < 1
        or settings["tolerance"] <= 0
        or settings["gradient_threshold"] <= 0
    ):
        raise ValueError(
            "Wannier iteration limit and convergence thresholds must be positive."
        )
    if not 0 < settings["step_size"] <= 1 or settings["cutoff_ev"] < 0:
        raise ValueError("Use a step size in (0,1] and a nonnegative hopping cutoff.")
    window = settings["window"]
    if len(window) != 2 or not np.isfinite(window).all() or window[0] >= window[1]:
        raise ValueError("Use a finite increasing Wannier energy window.")
    numbers = [
        settings[k]
        for k in [
            "tolerance",
            "gradient_threshold",
            "step_size",
            "cutoff_ev",
            "energy_offset_ev",
        ]
    ]
    if not np.isfinite(numbers).all():
        raise ValueError("Use finite Wannier settings.")
    frozen = settings["frozen_window"]
    if frozen is not None and (
        not settings["disentangle"]
        or len(frozen) != 2
        or not np.isfinite(frozen).all()
        or not window[0] <= frozen[0] < frozen[1] <= window[1]
    ):
        raise ValueError(
            "The frozen window requires disentanglement and must lie inside the outer window."
        )


def solve_wannier(request, reference):
    if (
        request.get("protocol") != PROTOCOL
        or request.get("engine_sha256") != engine_identity()
        or request.get("operation") != "wannier"
        or request.get("postprocess_engine_sha256") != postprocess_identity()
    ):
        raise ValueError("Select a matching native Wannier worker.")
    base = request["base_request"]
    if request.get("base_request_sha256") != request_identity(base):
        raise ValueError("The saved model identity changed.")
    summary, arrays, tb, model, mf = load_result(reference, base)
    if len(tb.periodic_dirs) != 1:
        raise ValueError("Wannierization requires exactly one periodic direction.")
    if mf is not None and not mf.converged:
        raise ValueError("Converge the saved Hubbard model before Wannierization.")
    settings = request["wannier_settings"]
    offset = settings["energy_offset_ev"]
    validate_settings(settings, tb.n, len(tb.periodic_dirs))
    source = {
        "atom_positions": tb.pos.tolist(),
        "cell": tb.cell.tolist(),
        "carbon_input_indices": list(map(int, tb.c_indices)),
        "periodic_axis": int(tb.periodic_dirs[0]),
        "first_neighbor_bonds": [
            (int(i), int(j), list(map(int, R)))
            for i, j, R, _ in tb.bonds_by_shell.get(1, [])
        ],
        "energy_reference": settings["energy_label"],
        "subtracted_energy_eV": offset,
        "U_eV": base["U"],
        "hoppings_eV": tb.t_shell,
        "shell_tolerance_A": tb.shell_tol,
        "distance_tolerance_A": tb.distance_tol,
        "pythtb_version": version("pythtb"),
        "source_model_uuid": request["reference_uuid"],
    }
    if mf is not None:
        source.update(
            n_up=mf.n_up.tolist(),
            n_down=mf.n_dn.tolist(),
            scf_threshold=mf.tolerance,
            scf_density_change=mf.density_change,
        )
    framed, rotation, frame_info = periodic_frame(tb)
    source["native_coordinate_frame"] = frame_info
    results = {}
    metadata = {}
    for index, spin in enumerate(["up", "down"] if mf is not None else ["spinless"]):
        block = tb.build_model(spinful=False)
        onsite = np.asarray(model.onsite)
        if mf is not None:
            onsite = onsite[:, index, index].real
        block.set_onsite(onsite - offset, mode="reset")
        native_block = framed.build_model(spinful=False)
        native_block.set_onsite(onsite - offset, mode="set")
        check_k = np.array([[-0.5], [0.0], [0.123], [0.5]])
        frame_error = float(
            np.max(
                np.abs(
                    block.hamiltonian(k_pts=check_k)
                    - native_block.hamiltonian(k_pts=check_k)
                )
            )
        )
        if frame_error > 1e-10:
            raise ValueError("The native Wannier frame changed the saved Hamiltonian.")
        result = wannierize(
            native_block,
            n_wannier=settings["n_wannier"],
            window=tuple(settings["window"]),
            nk=settings["nk"],
            max_iter=settings["max_iter"],
            tolerance=settings["tolerance"],
            gradient_threshold=settings["gradient_threshold"],
            step_size=settings["step_size"],
            disentangle=settings["disentangle"],
            frozen_window=tuple(settings["frozen_window"])
            if settings["frozen_window"] is not None
            else None,
        )
        result.centers = result.centers @ rotation.T
        result.reduced_model = model_from_wannier_hoppings(
            block.lattice, result.centers, result.translations, result.hoppings
        )
        result.metrics["frame_hamiltonian_error_eV"] = frame_error
        result.metrics["inverse_position_error_A"] = frame_info[
            "inverse_position_error_A"
        ]
        results[spin] = result
        metadata[spin] = {}
        for field in fields(result):
            value = getattr(result, field.name)
            if field.name == "reduced_model":
                continue
            if isinstance(value, np.ndarray):
                arrays["wannier_" + spin + "_" + field.name] = value
            else:
                metadata[spin][field.name] = value
        _, hops, bands = simplify_wannier_model(result, settings["cutoff_ev"])
        arrays["wannier_" + spin + "_simplified_hoppings"] = hops
        arrays["wannier_" + spin + "_simplified_bands"] = bands
    content = export_results(results, source, settings["cutoff_ev"])
    arrays["wannier_zip"] = np.frombuffer(content, dtype=np.uint8)
    converged = all(
        x.localization_converged and x.disentanglement_converged is not False
        for x in results.values()
    )
    summary.update(
        operation="wannier",
        request_sha256=request_identity(request),
        reference_uuid=request["reference_uuid"],
        base_request_sha256=request["base_request_sha256"],
        reused_mean_field=True,
        postprocess_engine_sha256=postprocess_identity(),
        status="completed" if converged else "not_converged",
        wannier={
            "source": source,
            "settings": settings,
            "channels": metadata,
            "converged": converged,
        },
        software={
            "pythtb": version("pythtb"),
            "numpy": version("numpy"),
            "scipy": version("scipy"),
        },
    )
    return summary, arrays, content


def restore_wannier(summary, arrays, tb):
    """Reconstruct display objects from stored coefficients/matrices; no solves."""
    info = summary["wannier"]
    results = {}
    simplified = {}
    lattice = tb.build_model(spinful=False).lattice
    for spin, metadata in info["channels"].items():
        values = dict(metadata)
        prefix = "wannier_" + spin + "_"
        for field in fields(WannierResult):
            if prefix + field.name in arrays:
                values[field.name] = arrays[prefix + field.name].copy()
        values["window"] = tuple(values["window"])
        values["frozen_window"] = (
            tuple(values["frozen_window"])
            if values["frozen_window"] is not None
            else None
        )
        values["reduced_model"] = model_from_wannier_hoppings(
            lattice, values["centers"], values["translations"], values["hoppings"]
        )
        results[spin] = WannierResult(**values)
        hops = arrays[prefix + "simplified_hoppings"]
        bands = arrays[prefix + "simplified_bands"]
        simplified[spin] = (
            model_from_wannier_hoppings(
                lattice, values["centers"], values["translations"], hops
            ),
            hops,
            bands,
        )
    return info["source"], results, simplified, arrays["wannier_zip"].tobytes()
