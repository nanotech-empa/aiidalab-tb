"""Portable export of existing Wannier arrays, independent of notebook widgets."""

import csv
import io
import json
import zipfile
import numpy as np
from .wannier import simplify_wannier_model


def export_results(results, source, cutoff):
    """Return a portable archive of matrices, orbital coefficients and metadata."""
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "README.txt",
            (
                "PythTB Wannier reduced models. Energies in eV; positions in angstrom.\n"
                "H_R[R,i,j] = <w_i,0|H|w_j,R>; H(k) = sum_R H_R exp(2*pi*i*k*R).\n"
                "Both R and -R are exported, with H(-R)=H(R).dagger. Do not add them twice.\n"
                "coefficients[R,n,i] is Wannier orbital n's amplitude on carbon i in cell R.\n"
                "Fourier translations use NumPy FFT order; use the supplied R array.\n"
                "H_R retains all computed hoppings; H_R_simplified applies the metadata cutoff.\n"
                "Onsite terms diag(H_R at R=0) are preserved at every cutoff.\n"
                "Hubbard results describe the supplied, fixed mean-field solution.\n"
                "No effective Hubbard interaction has been computed.\n"
            ),
        )
        for spin, result in results.items():
            _, simplified_hops, simplified_bands = simplify_wannier_model(
                result, cutoff
            )
            data = io.BytesIO()
            np.savez_compressed(
                data,
                R=result.translations,
                H_R=result.hoppings,
                H_R_simplified=simplified_hops,
                simplified_bands=simplified_bands,
                coefficients=result.coefficients,
                centers=result.centers,
                periodic_spreads=result.spreads,
                atom_positions=np.asarray(source["atom_positions"]),
                cell=np.asarray(source["cell"]),
                periodic_axis=source["periodic_axis"],
                carbon_input_indices=np.asarray(source["carbon_input_indices"]),
                k_validation=result.check_k,
                original_bands=result.original_bands,
                reduced_bands=result.reduced_bands,
            )
            archive.writestr(f"{spin}/model.npz", data.getvalue())
            metadata = dict(
                source,
                spin=spin,
                hopping_cutoff_eV=cutoff,
                energy_window_eV=result.window,
                frozen_window_eV=result.frozen_window,
                trial_carbon_indices=result.trial_sites.tolist(),
                selected_band_indices=None
                if result.band_indices is None
                else result.band_indices.tolist(),
                validation=result.metrics,
            )
            archive.writestr(f"{spin}/metadata.json", json.dumps(metadata, indent=2))
            archive.writestr(f"{spin}/localization.log", result.log)
            table = io.StringIO()
            writer = csv.writer(table)
            writer.writerow(
                [
                    "R",
                    "orbital_i_1based",
                    "orbital_j_1based",
                    "real_eV",
                    "imag_eV",
                    "simplified_real_eV",
                    "simplified_imag_eV",
                ]
            )
            for R, block, simple in zip(
                result.translations, result.hoppings, simplified_hops
            ):
                for i, j in np.ndindex(block.shape):
                    writer.writerow(
                        [
                            int(R),
                            i + 1,
                            j + 1,
                            block[i, j].real,
                            block[i, j].imag,
                            simple[i, j].real,
                            simple[i, j].imag,
                        ]
                    )
            archive.writestr(f"{spin}/hoppings.csv", table.getvalue())
    return output.getvalue()
