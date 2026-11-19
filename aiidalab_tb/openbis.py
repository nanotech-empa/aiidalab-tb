"""Export stored native jobs or explicitly recorded notebook-local results."""

from dataclasses import asdict
from html import escape
from importlib.metadata import version

import ipywidgets as ipw
import numpy as np


def snapshot_arguments(app):
    state = app._state
    if state.get("remote_result") is not None:
        raise ValueError("A native result must be exported from its original AiiDA calculation.")
    if state.get("signature") != app._make_signature() or not state.get("export_bands"):
        raise ValueError(
            "Calculate and plot the current model before preparing an export."
        )
    tb, mf = state["tb"], state["mf"]
    arrays = {
        key: np.array(value, copy=True) for key, value in state["export_bands"].items()
    }
    for key, value in state.get("export_orbitals", {}).items():
        arrays[key] = np.array(value, copy=True)
    payload = {
        "kind": "pythtb",
        "title": "PythTB tight-binding model",
        "periodic": bool(tb.periodic),
        "hubbard_u_ev": app._current_u(),
        "converged": mf is None or bool(mf.converged),
        "k_path": app.k_path.value if tb.periodic else "",
        "energy_reference": "Raw Hamiltonian eigenvalues in eV; neutral half-filled pi model. Display offsets are recorded separately. The mean-field energy proxy is not a total ab-initio energy.",
        "display_energy_offset_ev": app._display_energy_reference()[0],
        "units": {"energies": "eV", "positions": "angstrom"},
        "software": {
            "pythtb": version("pythtb"),
            "aiidalab-tb": version("aiidalab-tb"),
        },
        "model": {
            "carbon_indices": tb.c_indices,
            "hoppings_ev": tb.t_shell,
            "onsite_base": tb.onsite_base.tolist(),
            "onsite_override": tb.onsite_override.tolist(),
            "shell_tolerance_angstrom": tb.shell_tol,
            "distance_tolerance_angstrom": tb.distance_tol,
            "periodic_dirs": tb.periodic_dirs,
        },
    }
    if mf is not None:
        for key, value in asdict(mf).items():
            if isinstance(value, np.ndarray):
                arrays[key] = value.copy()
            else:
                payload.setdefault("mean_field", {})[key] = value
    files = {}
    panel = app.wannier_panel
    if panel.results and panel.source and getattr(panel, "export_content", None):
        files["wannier-model.zip"] = panel.export_content
        payload["wannier"] = {
            "source": panel.source,
            "hopping_cutoff_ev": panel.hop_cutoff.value,
        }
    return {
        "payload": payload,
        "arrays": arrays,
        "files": files,
        "atoms": tb.atoms.copy(),
    }


class OpenbisExportPanel(ipw.VBox):
    def __init__(self, app):
        self.app = app
        self.prepare = ipw.Button(
            description="Prepare openBIS export",
            icon="upload",
            layout=ipw.Layout(width="auto"),
        )
        self.status = ipw.HTML()
        self.body = ipw.VBox()
        self.source_uuid = None
        self._task = None
        self.prepare.on_click(self._prepare)
        super().__init__([self.prepare, self.status, self.body])

    def _prepare(self, _=None):
        if self.prepare.disabled:
            return
        self.prepare.disabled = True
        try:
            from aiida_openbis.snapshots import run_recording_callback

            self._task = run_recording_callback(self._record_and_review)
        except ImportError:
            self.status.value = "Install the openBIS app with local-model export support to use this action."
            self.prepare.disabled = False

    def _record_and_review(self):
        for child in self.body.children:
            child.close()
        self.body.children = ()
        self.source_uuid = None
        try:
            from aiida_openbis.export import make_export_widget, plan_export

            state = self.app._state
            native = state.get("remote_result") is not None
            if native:
                if (state.get("signature") != self.app._make_signature()
                        or not state.get("model_job_uuid")):
                    raise ValueError("Open the saved result matching the current model before export.")
                uuid = str(state.get("native_result_uuid") or state["model_job_uuid"])
                # Validate the original stored root through the common adapter.
                # Do not replace a native calculation with a local snapshot.
                plan_export(uuid)
            else:
                from aiida_openbis.snapshots import save_snapshot

                uuid = save_snapshot(**snapshot_arguments(self.app))
            self.source_uuid = uuid
            label = "Original native model/result" if native else "Recorded notebook-local result"
            self.status.value = f"{label}: <code>{uuid}</code>. Review the destination and result cards below. Nothing has been published."
            self.body.children = (make_export_widget(uuid),)
        except ImportError:
            self.status.value = "Install the openBIS app with local-model export support to use this action."
        except Exception:
            # Connection exceptions can contain authenticated request bodies.
            saved = (
                f" Saved result UUID: {escape(self.source_uuid)}."
                if self.source_uuid
                else ""
            )
            self.status.value = (
                "Could not open the export review. Open the current saved result, use the matching openBIS app and check the ELN connection."
                + saved
            )
        finally:
            self.prepare.disabled = False
