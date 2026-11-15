"""Notebook controls for PythTB Wannierization of the current 1D solution."""

from __future__ import annotations

import base64
import csv
import io
import json
import zipfile
from html import escape

import ipywidgets as ipw
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, clear_output, display

from .model import project_positions_to_2d
from .visualization import (
    CARBON_MARKER_AREA,
    DEFAULT_CIRCLE_SCALE,
    DEFAULT_ISOVALUE,
    circle_areas,
    relative_weight_mask,
    weight_percent,
)
from .wannier import wannierize, simplify_wannier_model


def export_results(results, source, cutoff):
    """Return a portable archive of matrices, orbital coefficients and metadata."""
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("README.txt", (
            "PythTB Wannier reduced models. Energies in eV; positions in angstrom.\n"
            "H_R[R,i,j] = <w_i,0|H|w_j,R>; H(k) = sum_R H_R exp(2*pi*i*k*R).\n"
            "Both R and -R are exported, with H(-R)=H(R).dagger. Do not add them twice.\n"
            "coefficients[R,n,i] is Wannier orbital n's amplitude on carbon i in cell R.\n"
            "Fourier translations use NumPy FFT order; use the supplied R array.\n"
            "H_R retains all computed hoppings; H_R_simplified applies the metadata cutoff.\n"
            "Onsite terms diag(H_R at R=0) are preserved at every cutoff.\n"
            "Hubbard results describe the supplied, fixed mean-field solution.\n"
            "No effective Hubbard interaction has been computed.\n"
        ))
        for spin, result in results.items():
            _, simplified_hops, simplified_bands = simplify_wannier_model(result, cutoff)
            data = io.BytesIO()
            np.savez_compressed(data, R=result.translations, H_R=result.hoppings,
                                H_R_simplified=simplified_hops, simplified_bands=simplified_bands,
                                coefficients=result.coefficients, centers=result.centers,
                                periodic_spreads=result.spreads,
                                atom_positions=np.asarray(source["atom_positions"]),
                                cell=np.asarray(source["cell"]),
                                periodic_axis=source["periodic_axis"],
                                carbon_input_indices=np.asarray(source["carbon_input_indices"]),
                                k_validation=result.check_k,
                                original_bands=result.original_bands,
                                reduced_bands=result.reduced_bands)
            archive.writestr(f"{spin}/model.npz", data.getvalue())
            metadata = dict(source, spin=spin, hopping_cutoff_eV=cutoff, energy_window_eV=result.window,
                            frozen_window_eV=result.frozen_window,
                            trial_carbon_indices=result.trial_sites.tolist(),
                            selected_band_indices=None if result.band_indices is None else result.band_indices.tolist(),
                            validation=result.metrics)
            archive.writestr(f"{spin}/metadata.json", json.dumps(metadata, indent=2))
            archive.writestr(f"{spin}/localization.log", result.log)
            table = io.StringIO()
            writer = csv.writer(table)
            writer.writerow(["R", "orbital_i_1based", "orbital_j_1based", "real_eV", "imag_eV", "simplified_real_eV", "simplified_imag_eV"])
            for R, block, simple in zip(result.translations, result.hoppings, simplified_hops):
                for i, j in np.ndindex(block.shape):
                    writer.writerow([int(R), i + 1, j + 1, block[i, j].real, block[i, j].imag,
                                     simple[i, j].real, simple[i, j].imag])
            archive.writestr(f"{spin}/hoppings.csv", table.getvalue())
    return output.getvalue()


def wannier_display_data(result, positions, cell, axis, visible_cells, orbital, percent):
    """Apply the isovalue against the global peak, then clip to the cell viewport."""
    weights = np.abs(result.coefficients[:, orbital, :]) ** 2
    selected = relative_weight_mask(weights, percent)
    shown = np.abs(result.translations) <= visible_cells
    xyz = positions[None, :, :] + result.translations[shown, None, None] * cell[axis]
    in_view = selected & shown[:, None]
    return (xyz.reshape(-1, 3), result.coefficients[shown, orbital, :].ravel(),
            weights[shown].ravel(), selected[shown].ravel(),
            weight_percent(weights, in_view), weight_percent(weights, selected & ~shown[:, None]))


def plot_wannier_orbitals(result, positions, cell, axis, visible_cells=2,
                         percent=DEFAULT_ISOVALUE, orbital=None, circle_scale=DEFAULT_CIRCLE_SCALE):
    """Plot selected PythTB coefficients on atoms, using their original phase."""
    indices = list(range(len(result.centers))) if orbital is None else [orbital]
    columns = min(len(indices), 2)
    rows = (len(indices) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(5 * columns, 4.5 * rows),
                             squeeze=False, layout="constrained")
    for panel, ax in enumerate(axes.flat):
        if panel >= len(indices):
            ax.set_visible(False)
            continue
        n_wf = indices[panel]
        flat, values, weights, active, visible, outside = wannier_display_data(
            result, positions, cell, axis, visible_cells, n_wf, percent)
        _, projected_axes = project_positions_to_2d(flat)
        xy = flat[:, projected_axes]
        ax.scatter(xy[:, 0], xy[:, 1], s=CARBON_MARKER_AREA, c="0.85", zorder=1)
        maximum = np.max(np.abs(result.coefficients[:, n_wf, :]) ** 2)
        points = ax.scatter(xy[active, 0], xy[active, 1],
                            s=circle_areas(weights[active], circle_scale, reference_max=maximum),
                            c=np.angle(values[active]), cmap="twilight", vmin=-np.pi, vmax=np.pi,
                            edgecolors="0.25", linewidths=.25, zorder=2)
        center = result.centers[n_wf, projected_axes]
        ax.scatter(*center, marker="x", c="black", s=55, zorder=3)
        title = f"Wannier {n_wf + 1} · isovalue {percent:g}% of peak\nshown weight {visible:.2f}%"
        if outside > 1e-8:
            title += f"\n{outside:.2f}% selected weight outside view\nincrease ± cells"
        ax.set_title(title, fontsize=10)
        ax.set_aspect("equal")
        # Collinear cells otherwise collapse the axes to a few pixels while
        # the title and phase bar retain their normal text size. Pad only the
        # displayed coordinate window; preserve equal scale and all data.
        xmin, xmax = ax.get_xlim()
        ymin, ymax = ax.get_ylim()
        minimum_y_span = 0.5 * (xmax - xmin)
        if ymax - ymin < minimum_y_span:
            center_y = 0.5 * (ymin + ymax)
            ax.set_ylim(center_y - minimum_y_span / 2, center_y + minimum_y_span / 2)
        ax.set_xlabel(f"{'xyz'[projected_axes[0]]} (Å)")
        ax.set_ylabel(f"{'xyz'[projected_axes[1]]} (Å)")
        fig.colorbar(points, ax=ax, fraction=.035, pad=.02, ticks=[-np.pi, 0, np.pi], label="Phase (rad)")
    return fig


class WannierPanel(ipw.VBox):
    def __init__(self, get_solution):
        self.get_solution = get_solution
        self.results = {}
        self.simplified = {}
        self.source = None
        self.available = False
        self._changing = False
        small = {"layout": ipw.Layout(width="185px"), "style": {"description_width": "initial"}}
        self.n_wannier = ipw.BoundedIntText(value=4, min=1, max=104, description="Orbitals / spin", **small)
        self.energy_min = ipw.FloatText(value=-.5, description="W min (eV)", **small)
        self.energy_max = ipw.FloatText(value=.5, description="W max (eV)", **small)
        self.nk = ipw.BoundedIntText(value=61, min=5, max=501, step=2, description="Wannier k mesh", **small)
        self.max_iter = ipw.BoundedIntText(value=20000, min=1, max=100000, description="Max iterations", **small)
        self.tolerance = ipw.FloatText(value=1e-8, description="Spread threshold", **small)
        self.gradient = ipw.FloatText(value=1e-2, description="Gradient threshold", **small)
        self.step_size = ipw.FloatText(value=1.0, description="PythTB step size", **small)
        self.disentangle = ipw.Checkbox(value=False, description="Disentangle extra bands", indent=False)
        self.use_frozen = ipw.Checkbox(value=False, description="Use frozen window", indent=False)
        self.frozen_min = ipw.FloatText(value=-.5, description="Frozen min (eV)", **small)
        self.frozen_max = ipw.FloatText(value=.5, description="Frozen max (eV)", **small)
        self.run = ipw.Button(description="Find Wannier orbitals", button_style="primary", disabled=True,
                              layout=ipw.Layout(width="200px"))
        self.spin = ipw.Dropdown(options=[("No result", "none")], description="Show spin", disabled=True)
        self.both_spins = ipw.Checkbox(value=False, description="Compare both spins in bands", indent=False)
        self.cells = ipw.BoundedIntText(value=1, min=0, max=10, description="Show ± cells", **small)
        self.hop_cutoff = ipw.FloatText(value=.001, description="Keep |t| ≥ (eV)", **small)
        self.overlay = ipw.Checkbox(value=False, description="Overlay orbital on structure", indent=False)
        self.orbital = ipw.Dropdown(options=[("Wannier 1", 0)], description="Orbital", disabled=True)
        self.orbital_view = ipw.Dropdown(options=[("All orbitals", -1)], value=-1, description="Show orbitals")
        self.weight_percent = ipw.BoundedFloatText(value=DEFAULT_ISOVALUE, min=0, max=100, step=1,
                                                 description="Orbital isovalue (%)", **small)
        self.circle_size = ipw.BoundedFloatText(
            value=DEFAULT_CIRCLE_SCALE, min=0.1, max=10, step=0.1,
            description="Max circle size (× C)",
            tooltip="Maximum orbital-circle diameter relative to a grey carbon marker; 2 means twice the diameter. Shared with the main plots.",
            style={"description_width": "initial"}, layout=ipw.Layout(width="275px"),
        )
        self.log_hoppings = ipw.Checkbox(value=False, description="Log hopping colors", indent=False,
                                        tooltip="Signed logarithmic colors for real t; logarithmic |t| for complex hoppings.")
        self.status = ipw.HTML()
        self.download = ipw.HTML()
        self.network_out = ipw.Output()
        self.bands_out = ipw.Output()
        self.orbitals_out = ipw.Output()
        self.hoppings_out = ipw.Output()
        self.network_view = ipw.VBox([
            ipw.HBox([self.overlay, self.orbital, self.log_hoppings], layout=ipw.Layout(flex_flow="row wrap")),
            self.network_out,
        ])
        self.orbitals_view = ipw.VBox([self.orbital_view, self.orbitals_out])
        tabs = self.tabs = ipw.Tab(children=[self.network_view, self.bands_out, self.orbitals_view, self.hoppings_out])
        for i, name in enumerate(["Simplified model", "Band validation", "Wannier orbitals", "Hoppings"]):
            tabs.set_title(i, name)
        controls = ipw.VBox([
            ipw.HTML("<b>Wannier post-processing</b><br>Plot bands first, then select the target subspace. Energy windows use the same reference as the band plot. "
                     "The default selects −0.5 to +0.5 eV. Each collinear spin is treated separately. "
                     "The Hubbard mean field stays fixed."),
            ipw.HBox([self.n_wannier, self.energy_min, self.energy_max, self.nk], layout=ipw.Layout(flex_flow="row wrap")),
            ipw.HBox([self.max_iter, self.tolerance, self.gradient, self.step_size], layout=ipw.Layout(flex_flow="row wrap")),
            ipw.HTML("<small>PythTB projection and maximal localization; automatic atomic trial orbitals. "
                     "Uniform full-BZ mesh without repeated endpoints. Both spread and gradient criteria must pass. "
                     "This spread threshold is separate from Hubbard SCF Δn.</small>"),
            ipw.HBox([self.disentangle, self.use_frozen, self.frozen_min, self.frozen_max], layout=ipw.Layout(flex_flow="row wrap")),
            self.run, self.status,
            ipw.HBox([self.spin, self.both_spins, self.cells, self.hop_cutoff], layout=ipw.Layout(flex_flow="row wrap")),
            ipw.HTML("<small>The hopping cutoff changes the simplified model and its band overlay; onsite energies are preserved. "
                     "The original model and full Wannier model remain available for comparison.</small>"),
            ipw.HBox([self.weight_percent, self.circle_size], layout=ipw.Layout(flex_flow="row wrap")),
            ipw.HTML("<small>Relative isovalue: show atomic |c|² ≥ the selected percentage of the full orbital’s peak weight. "
                     "Circle size is a diameter ratio to the grey carbon markers. Applies to orbital plots and the model overlay; grey atoms show the structure.</small>"),
            self.download, tabs,
        ])
        super().__init__(children=[controls])
        self.run.on_click(self._on_run)
        for control in (self.n_wannier, self.energy_min, self.energy_max, self.nk,
                        self.max_iter, self.tolerance, self.gradient, self.step_size, self.disentangle, self.use_frozen,
                        self.frozen_min, self.frozen_max):
            control.observe(self._settings_changed, names="value")
        self.spin.observe(self._draw_all, names="value")
        self.both_spins.observe(self._draw_all, names="value")
        self.cells.observe(self._draw_structure_views, names="value")
        self.overlay.observe(self._overlay_changed, names="value")
        self.orbital_view.observe(self._draw_orbitals, names="value")
        self.weight_percent.observe(self._draw_structure_views, names="value")
        self.circle_size.observe(self._draw_structure_views, names="value")
        self.log_hoppings.observe(self._draw_network, names="value")
        self.orbital.observe(self._draw_network, names="value")
        self.hop_cutoff.observe(self._cutoff_changed, names="value")
        self._sync_controls()

    def _overlay_changed(self, *_):
        self.orbital.disabled = not self.overlay.value
        self._draw_network()

    def _sync_controls(self):
        self.use_frozen.disabled = not self.disentangle.value
        self.frozen_min.disabled = self.frozen_max.disabled = not (self.disentangle.value and self.use_frozen.value)

    def set_available(self, available):
        self.available = bool(available)
        self.run.disabled = not self.available

    def invalidate(self, *_):
        self.results = {}
        self.simplified = {}
        self.source = None
        self.download.value = ""
        self.status.value = ""
        self.spin.disabled = True
        for output in (self.network_out, self.bands_out, self.orbitals_out, self.hoppings_out):
            output.clear_output()

    def _settings_changed(self, _):
        self._sync_controls()
        self.invalidate()

    def _on_run(self, _):
        self.invalidate()
        self.run.disabled = True
        try:
            if not self.available:
                raise ValueError("Plot bands for the current settings before Wannierization.")
            tb, model, mf, U, offset, energy_label = self.get_solution()
            if len(tb.periodic_dirs) != 1:
                raise ValueError("Choose exactly one periodic direction before Wannierization.")
            if mf is not None and not mf.converged:
                raise ValueError("Converge the Hubbard calculation before Wannierization.")
            self.source = {
                "atom_positions": tb.pos.tolist(), "cell": tb.cell.tolist(),
                "carbon_input_indices": list(map(int, tb.c_indices)),
                "periodic_axis": int(tb.periodic_dirs[0]),
                "first_neighbor_bonds": [(int(i), int(j), list(map(int, R)))
                                         for i, j, R, _ in tb.bonds_by_shell.get(1, [])],
                "energy_reference": energy_label, "subtracted_energy_eV": offset,
                "U_eV": U, "hoppings_eV": tb.t_shell,
                "shell_tolerance_A": tb.shell_tol, "distance_tolerance_A": tb.distance_tol,
            }
            from importlib.metadata import version
            self.source["pythtb_version"] = version("pythtb")
            if mf is not None:
                self.source["n_up"] = mf.n_up.tolist()
                self.source["n_down"] = mf.n_dn.tolist()
                self.source["scf_threshold"] = mf.tolerance
                self.source["scf_density_change"] = mf.density_change
            spin_names = ["up", "down"] if mf is not None else ["spinless"]
            for index, spin in enumerate(spin_names):
                self.status.value = f"<b>Localizing {spin} channel with PythTB…</b>"
                block = tb.build_model(spinful=False)
                onsite = np.asarray(model.onsite)
                if mf is not None:
                    onsite = onsite[:, index, index].real
                block.set_onsite(onsite - offset, mode="reset")
                frozen = ((self.frozen_min.value, self.frozen_max.value)
                          if self.disentangle.value and self.use_frozen.value else None)
                result = wannierize(block, n_wannier=self.n_wannier.value,
                                   window=(self.energy_min.value, self.energy_max.value),
                                   nk=self.nk.value, max_iter=self.max_iter.value,
                                   tolerance=self.tolerance.value,
                                   gradient_threshold=self.gradient.value, step_size=self.step_size.value,
                                   disentangle=self.disentangle.value, frozen_window=frozen)
                self.results[spin] = result
            self._changing = True
            self.spin.options = [(s.capitalize(), s) for s in spin_names]
            self.spin.value = spin_names[0]
            self.spin.disabled = False
            self.orbital.options = [(f"Wannier {i + 1}", i) for i in range(self.n_wannier.value)]
            self.orbital.value = 0
            self.orbital_view.options = [("All orbitals", -1)] + list(self.orbital.options)
            self.orbital_view.value = -1
            self._changing = False
            self._cutoff_changed()
        except Exception as exc:
            self.results = {}
            self.source = None
            self.status.value = f"<span style='color:#b22222'>Wannierization failed: {escape(str(exc))}</span>"
        finally:
            self._changing = False
            self.run.disabled = not self.available

    def _cutoff_changed(self, *_):
        if not self.results:
            return
        try:
            self.simplified = {spin: simplify_wannier_model(result, self.hop_cutoff.value)
                               for spin, result in self.results.items()}
            content = export_results(self.results, self.source, self.hop_cutoff.value)
            self.export_content = content
            encoded = base64.b64encode(content).decode("ascii")
            self.download.value = f'<a download="wannier-model.zip" href="data:application/zip;base64,{encoded}">Download full and simplified models, orbitals and validation (.zip)</a>'
            self._draw_all()
        except ValueError as exc:
            self.simplified = {}
            self.download.value = ""
            self.status.value = f"<span style='color:#b22222'>{escape(str(exc))}</span>"
            for output in (self.network_out, self.bands_out, self.hoppings_out):
                output.clear_output()

    def _draw_structure_views(self, *_):
        self._draw_network()
        self._draw_orbitals()

    def _current(self):
        return self.results.get(self.spin.value)

    def _draw_all(self, *_):
        if self._changing or self._current() is None or self.spin.value not in self.simplified:
            return
        result = self._current()
        success = result.localization_converged and result.disentanglement_converged is not False
        self.status.value = (
            "<b>Localization converged.</b> " if success
            else "<b style='color:#b22222'>Localization not confirmed converged; provisional orbitals.</b> "
        ) + (f"{len(result.centers)} orbitals per spin; displayed reference: {escape(self.source['energy_reference'])}. "
             f"Simplified model keeps |t| ≥ {self.hop_cutoff.value:g} eV; onsite terms are preserved.")
        with self.bands_out:
            clear_output(wait=True)
            fig, ax = plt.subplots(figsize=(4, 6))
            k = result.check_k[:, 0]
            names = list(self.results) if self.both_spins.value else [self.spin.value]
            handles, labels = [], []
            for channel in names:
                current = self.results[channel]
                color = "tab:blue" if channel == "down" else "tab:red"
                original_lines = ax.plot(k, current.original_bands, c=color, alpha=.3, lw=2)
                full_lines = ax.plot(k, current.reduced_bands, c=color, lw=1, ls=":")
                simple_lines = ax.plot(k, self.simplified[channel][2], c=color, lw=1, ls="--")
                handles.extend([original_lines[0], full_lines[0], simple_lines[0]])
                labels.extend([f"{channel}: original", f"{channel}: full", f"{channel}: simplified"])
            simple_bands = self.simplified[self.spin.value][2]
            ax.legend(handles, labels, fontsize=7)
            pad = max(.05, (result.window[1] - result.window[0]) * .15)
            ax.set(ylim=(result.window[0] - pad, result.window[1] + pad),
                   xticks=[-.5, 0, .5], xticklabels=["X", "Γ", "X"],
                   ylabel=self.source["energy_reference"], title=f"{self.spin.value}: Wannier band comparison")
            for bound in result.window:
                ax.axhline(bound, c=".5", lw=.5, ls=":")
            fig.tight_layout()
            try:
                plt.show()
            finally:
                plt.close(fig)
            metrics = result.metrics
            error = metrics.get("independent_k_band_error_eV")
            if error is not None:
                print(f"Maximum band error on {len(k)} independent validation points: {error:.3e} eV.")
            else:
                print("Disentangled subspace: the reduced model does not reproduce every band in the outer window.")
                if metrics.get("independent_k_frozen_error_eV") is not None:
                    print(f"Maximum frozen-window band error: {metrics['independent_k_frozen_error_eV']:.3e} eV.")
            if metrics.get("window_consistent_on_validation_grid") is False:
                print("WARNING: The energy-window membership changes between mesh points. Use a denser mesh or adjust the window.")
            print(f"Maximum simplification error relative to the full Wannier model: {np.max(np.abs(simple_bands - result.reduced_bands)):.3e} eV.")
            if result.band_indices is not None:
                print(f"Maximum simplified-model error relative to original bands: {np.max(np.abs(simple_bands - result.original_bands[:, result.band_indices])):.3e} eV.")
            print(f"Total periodic spread: {metrics['initial_total_spread_A2']:.6g} → {metrics['final_total_spread_A2']:.6g} Å².")
            print(f"Fourier reconstruction error on the original mesh: {metrics['fourier_mesh_error_eV']:.3e} eV.")
        self._draw_network()
        self._draw_orbitals()
        self._draw_hoppings()

    def _draw_orbitals(self, *_):
        result = self._current()
        if self._changing or result is None:
            return
        with self.orbitals_out:
            clear_output(wait=True)
            fig = plot_wannier_orbitals(result, np.asarray(self.source["atom_positions"]),
                                       np.asarray(self.source["cell"]), self.source["periodic_axis"], self.cells.value,
                                       percent=self.weight_percent.value, circle_scale=self.circle_size.value,
                                       orbital=None if self.orbital_view.value == -1 else self.orbital_view.value)
            try:
                plt.show()
            finally:
                plt.close(fig)
            print("Circle area: orbital weight on each carbon; color: phase; cross: center. "
                  "Phases use the same Wannier gauge as the displayed hoppings and download. "
                  "These are amplitudes in the atomic pz basis; no atomic radial shape is assumed.")

    def _draw_hoppings(self, *_):
        result = self._current()
        if result is None:
            return
        with self.hoppings_out:
            clear_output(wait=True)
            cutoff = self.hop_cutoff.value
            if not np.isfinite(cutoff) or cutoff < 0:
                print("Table cutoff must be finite and nonnegative.")
                return
            rows = []
            if self.spin.value not in self.simplified:
                return
            for R, block in zip(result.translations, self.simplified[self.spin.value][1]):
                if R < 0:
                    continue
                for i, j in np.ndindex(block.shape):
                    if R == 0 and j < i:
                        continue
                    value = block[i, j]
                    if abs(value) > 0 or (R == 0 and i == j):
                        rows.append((int(R), i + 1, j + 1, value))
            rows.sort(key=lambda row: -abs(row[3]))
            text = "| Cell R | Orbital i | Orbital j | Re(t), eV | Im(t), eV |\n|---:|---:|---:|---:|---:|\n"
            for R, i, j, value in rows[:80]:
                text += f"| {R} | {i} | {j} | {value.real:.7g} | {value.imag:.7g} |\n"
            display(Markdown(text))
            print(f"Showing {min(80, len(rows))} of {len(rows)} retained unique terms. "
                  "R=0, i=j are onsite energies. Hermitian partners are omitted here. "
                  "The download contains both full and simplified hopping matrices.")

    def _draw_network(self, *_):
        result = self._current()
        if self._changing or result is None or self.spin.value not in self.simplified:
            return
        with self.network_out:
            clear_output(wait=True)
            fig = plot_wannier_network(result, self.simplified[self.spin.value][1],
                                       self.source, self.cells.value,
                                       self.orbital.value if self.overlay.value else None,
                                       percent=self.weight_percent.value, logarithmic=self.log_hoppings.value,
                                       circle_scale=self.circle_size.value)
            try:
                plt.show()
            finally:
                plt.close(fig)
            print("Black dots: Wannier centers in the home cell; grey dots: translated centers. "
                  "Lines: retained hopping terms with at least one home-cell endpoint. "
                  "The view shows only the selected ± cells; the band calculation retains all translations above the cutoff.")


def plot_wannier_network(result, hoppings, source, visible_cells=2, orbital=None,
                         percent=DEFAULT_ISOVALUE, logarithmic=False, circle_scale=DEFAULT_CIRCLE_SCALE):
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize, SymLogNorm, LogNorm

    centers = result.centers
    cell = np.asarray(source["cell"])
    axis = source["periodic_axis"]
    vector = cell[axis]
    atoms = np.asarray(source["atom_positions"])
    _, axes = project_positions_to_2d(np.concatenate([atoms, atoms + vector]))
    fig, ax = plt.subplots(figsize=(9, 6))
    repeats = np.arange(-visible_cells, visible_cells + 1)
    if orbital is not None:
        atom_xyz = (atoms[None, :, :] + repeats[:, None, None] * vector).reshape(-1, 3)
        ax.scatter(atom_xyz[:, axes[0]], atom_xyz[:, axes[1]], s=CARBON_MARKER_AREA, c=".8", zorder=1)
        atomic_edges = []
        for repeat in repeats:
            for i, j, R in source["first_neighbor_bonds"]:
                other = repeat + R[axis]
                if abs(other) <= visible_cells:
                    atomic_edges.append([atoms[i] + repeat * vector, atoms[j] + other * vector])
        if atomic_edges:
            ax.add_collection(LineCollection(np.asarray(atomic_edges)[:, :, axes], colors=".8", linewidths=.6, zorder=0))
        xyz, values, weights, active, visible, outside = wannier_display_data(
            result, atoms, cell, axis, visible_cells, orbital, percent)
        points = xyz[active]
        maximum = np.max(np.abs(result.coefficients[:, orbital, :]) ** 2)
        amp = ax.scatter(points[:, axes[0]], points[:, axes[1]], s=circle_areas(weights[active], circle_scale, reference_max=maximum),
                         c=np.angle(values[active]), cmap="twilight", vmin=-np.pi, vmax=np.pi,
                         alpha=.8, edgecolors=".3", linewidths=.25, zorder=2)
        fig.colorbar(amp, ax=ax, orientation="horizontal", fraction=.04, pad=.14,
                     label="Orbital phase (rad)", ticks=[-np.pi, 0, np.pi])
    segments, values = [], []
    for R, block in zip(result.translations, hoppings):
        if R < 0 or R > visible_cells:
            continue
        for i, j in np.ndindex(block.shape):
            if R == 0 and j <= i:
                continue
            t = block[i, j]
            if abs(t) == 0:
                continue
            segments.append([centers[i], centers[j] + R * vector])
            values.append(t)
            if R != 0:
                segments.append([centers[j], centers[i] - R * vector])
                values.append(t.conjugate())
    if segments:
        values = np.asarray(values)
        real = np.max(np.abs(values.imag)) < 1e-8
        colors = values.real if real else np.abs(values)
        limit = max(float(np.max(abs(colors))), 1e-12)
        norm = Normalize(-limit, limit) if real else Normalize(0, limit)
        if logarithmic:
            positive = np.abs(colors[np.abs(colors) > 0])
            smallest = float(positive.min()) if positive.size else limit
            if real:
                norm = SymLogNorm(linthresh=max(smallest, limit * 1e-12), vmin=-limit, vmax=limit, base=10)
            else:
                norm = LogNorm(vmin=min(smallest, limit / 10), vmax=limit)
        edges = LineCollection(np.asarray(segments)[:, :, axes], array=colors,
                               cmap="coolwarm" if real else "viridis", norm=norm,
                               linewidths=1 + 2 * abs(values) / max(abs(values)), zorder=3)
        ax.add_collection(edges)
        fig.colorbar(edges, ax=ax, fraction=.025, pad=.06,
                     label=("Hopping t (eV)" if real else "Hopping |t| (eV)")
                     + (" · signed log" if logarithmic and real else " · log" if logarithmic else ""))
    if visible_cells:
        images = np.concatenate([centers + R * vector for R in repeats if R != 0])
        ax.scatter(images[:, axes[0]], images[:, axes[1]], c=".65", edgecolors=".35", s=45, zorder=4)
    ax.scatter(centers[:, axes[0]], centers[:, axes[1]], c="black", s=65, zorder=5)
    for i, center in enumerate(centers):
        ax.annotate(str(i + 1), center[axes], xytext=(5, 5), textcoords="offset points", zorder=6)
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.set_xlabel(f"{'xyz'[axes[0]]} (Å)")
    ax.set_ylabel(f"{'xyz'[axes[1]]} (Å)")
    title = "Simplified Wannier model"
    if orbital is not None:
        title += f" · orbital {orbital + 1} overlay\nisovalue {percent:g}% of peak · shown weight {visible:.2f}%"
        if outside > 1e-8:
            title += f" · {outside:.2f}% selected weight outside view"
    ax.set_title(title)
    fig.tight_layout()
    return fig
