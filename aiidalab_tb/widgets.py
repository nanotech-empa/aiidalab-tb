from __future__ import annotations

import hashlib
from html import escape
from typing import Optional

import ipywidgets as ipw
import matplotlib.pyplot as plt
import numpy as np
import traitlets as tl
from IPython.display import Markdown, clear_output, display

from .numerics import get_state_vector, spin_resolved_bands
from .model import (
    NanoGrapheneTB,
    build_reduced_path,
    parse_hoppings,
    parse_k_path_1d,
    parse_optional_float,
    project_positions_to_2d,
    solve_hubbard_mean_field_periodic,
    summarize_geometry,
    validate_scf_tolerance,
)
from .neighbors import SHELL_COLORS, neighbor_summary, plot_neighbors
from .wannier_widgets import WannierPanel
from .remote_widgets import RemotePanel
from .visualization import (
    CARBON_MARKER_AREA,
    DEFAULT_CIRCLE_SCALE,
    DEFAULT_ISOVALUE,
    circle_areas,
    relative_weight_mask,
    weight_percent,
)


class CompactFloatInput(ipw.HBox):
    """Show four decimals without rounding the numerical sampling value."""

    value = tl.Float()
    disabled = tl.Bool(False)

    def __init__(self, value, description, tooltip, layout):
        self._updating_text = False
        super().__init__(value=value, layout=layout)
        self.text = ipw.Text(
            value=f"{value:.4f}", description=description, tooltip=tooltip,
            continuous_update=False, style={"description_width": "initial"},
            layout=ipw.Layout(width="100%"),
        )
        self.children = (self.text,)
        self.text.observe(self._on_text_change, names="value")
        self.observe(self._format_value, names="value")
        self.observe(self._set_disabled, names="disabled")

    def _format_value(self, *_):
        self._updating_text = True
        try:
            self.text.value = f"{self.value:.4f}"
        finally:
            self._updating_text = False

    def _on_text_change(self, change):
        if self._updating_text:
            return
        try:
            self.value = float(change["new"])
        except ValueError:
            self.value = float("nan")
        self._format_value()

    def _set_disabled(self, change):
        self.text.disabled = change["new"]


def make_structure_selector():
    import aiidalab_widgets_base as awb
    import aiidalab_widgets_empa as awe

    importers = {
        "file": awb.StructureUploadWidget(title="Import from computer"),
        "database": awb.StructureBrowserWidget(title="AiiDA database"),
        "cdxml": awe.CdxmlUploadWidget(title="CDXML"),
    }
    selector = awb.StructureManagerWidget(
        importers=list(importers.values()),
        editors=[
            awb.BasicStructureEditor(title="Edit structure"),
            awb.BasicCellEditor(title="Edit cell"),
        ],
        storable=True,
        node_class="StructureData",
    )
    # Explicit bindings to the existing GUI; no widget-tree discovery in chat.
    selector.assistant_importers = importers
    return selector


def control_field(control, label):
    """A label above a full-width input keeps rows aligned at narrow widths."""
    if isinstance(control, CompactFloatInput):
        control.text.description = ""
    else:
        control.description = ""
    control.layout.width = "100%"
    control.layout.min_width = "0"
    field = ipw.VBox([ipw.Label(label), control], layout=ipw.Layout(width="100%", min_width="0"))
    field.add_class("tb-control-field")
    return field


def control_grid(*fields, minimum=180):
    return ipw.GridBox(fields, layout=ipw.Layout(
        width="100%", grid_template_columns=f"repeat(auto-fit, minmax({minimum}px, 1fr))",
        grid_gap="10px 16px", align_items="flex-start",
    ))


def control_section(title, *children):
    section = ipw.VBox([ipw.HTML(f"<b>{escape(title)}</b>"), *children], layout=ipw.Layout(
        width="100%", min_width="0", padding="14px", border="1px solid #dce2e8", grid_gap="10px",
    ))
    section.add_class("tb-control-section")
    return section


class TightBindingApp(ipw.VBox):
    def __init__(self):
        self.structure_selector = make_structure_selector()
        self._syncing_pbc = False
        self._syncing_k_sampling = False
        self._sampling_error = None
        self.pbc_checkboxes = tuple(
            ipw.Checkbox(
                value=False,
                description=axis,
                disabled=True,
                indent=False,
                tooltip=f"Periodic along cell vector {axis} (PBC[{index}])",
                layout=ipw.Layout(width="65px"),
            )
            for index, axis in enumerate("abc")
        )
        for checkbox in self.pbc_checkboxes:
            checkbox.observe(self._on_pbc_change, names="value")

        self.t_text = ipw.Text(
            value="-2.7",
            description="t shells",
            placeholder="-2.7, -0.2, -0.1",
            layout=ipw.Layout(width="360px"),
        )
        self.u_text = ipw.Text(
            value="",
            description="U",
            placeholder="empty for standard TB",
            layout=ipw.Layout(width="220px"),
        )
        self.scf_tol = ipw.FloatText(
            value=1e-5,
            description="SCF Δn",
            tooltip="Converged when the maximum change in any site's spin occupation after mixing is below this threshold.",
            layout=ipw.Layout(width="200px"),
        )
        self.scf_max_iter = ipw.BoundedIntText(
            value=200,
            min=1,
            max=100000,
            description="SCF max steps",
            tooltip="Maximum Hubbard self-consistency iterations. Increase this if the SCF threshold is not reached.",
            style={"description_width": "initial"},
            layout=ipw.Layout(width="240px"),
        )
        self.hubbard_info = ipw.HTML()
        self.k_path = ipw.Text(
            value="G X G",
            description="k path",
            layout=ipw.Layout(width="220px"),
        )
        self.n_kpts = ipw.BoundedIntText(
            value=41,
            min=2,
            max=5000,
            step=1,
            description="n kpts",
            layout=ipw.Layout(width="160px"),
        )
        self.k_spacing = CompactFloatInput(
            value=0.01,
            description="Δk (Å⁻¹)",
            tooltip="Mean k-point spacing; smaller values give more points. Displayed to four decimals; full precision retained.",
            layout=ipw.Layout(width="150px"),
        )
        self.sampling_info = ipw.HTML()
        self.band_index = ipw.IntText(
            value=0,
            description="band",
            layout=ipw.Layout(width="150px"),
        )
        self.frontier_info = ipw.HTML()
        self.k_index = ipw.BoundedIntText(
            value=0,
            min=0,
            max=0,
            step=1,
            description="k index",
            layout=ipw.Layout(width="170px"),
        )
        self.shell_tol = ipw.FloatText(
            value=0.12,
            description="shell tol",
            layout=ipw.Layout(width="170px"),
        )
        self.dist_tol = ipw.FloatText(
            value=0.1,
            description="dist tol",
            layout=ipw.Layout(width="170px"),
        )
        self.signed = ipw.Checkbox(
            value=False,
            description="signed orbital at Γ / 0D",
        )

        self._real_space_plot = None
        weight_style = {"description_width": "initial"}
        self.orbital_weight = ipw.BoundedFloatText(
            value=DEFAULT_ISOVALUE, min=0, max=100, step=1, description="Orbital isovalue (%)",
            tooltip="Show atomic |c|² at or above this percentage of the peak orbital weight.",
            style=weight_style, layout=ipw.Layout(width="245px"),
        )
        self.spin_weight = ipw.BoundedFloatText(
            value=DEFAULT_ISOVALUE, min=0, max=100, step=1, description="Spin isovalue (%)",
            tooltip="Show |n_up − n_down| at or above this percentage of the peak magnitude; preserve the sign colors.",
            style=weight_style, layout=ipw.Layout(width="245px"),
        )
        self.circle_size = ipw.BoundedFloatText(
            value=DEFAULT_CIRCLE_SCALE, min=0.1, max=10, step=0.1,
            description="Max circle size (× C)",
            tooltip="Maximum orbital/spin circle diameter relative to a grey carbon marker; 2 means twice the diameter. Shared across plots.",
            style=weight_style, layout=ipw.Layout(width="275px"),
        )
        self.energy_min = ipw.FloatText(
            value=-4.0,
            description="E min (eV)",
            layout=ipw.Layout(width="180px"),
        )
        self.energy_max = ipw.FloatText(
            value=4.0,
            description="E max (eV)",
            layout=ipw.Layout(width="180px"),
        )
        self.energy_reference = ipw.Dropdown(
            options=[("E − U/2 (neutral Hubbard)", "neutral"), ("Raw energy", "raw")],
            value="neutral",
            description="Energy zero",
            tooltip="Display reference only. U/2 is subtracted when U is entered; this is not a computed Fermi level for general hoppings.",
            style={"description_width": "initial"},
            layout=ipw.Layout(width="330px"),
        )
        self.band_spin = ipw.Dropdown(
            options=[("Both", "both"), ("Up", "up"), ("Down", "down")],
            value="both", description="Plot spin", disabled=True,
            layout=ipw.Layout(width="190px"),
        )
        self.plot_width = ipw.FloatText(
            value=2.0,
            description="Width (in)",
            layout=ipw.Layout(width="180px"),
        )
        self.plot_height = ipw.FloatText(
            value=6.0,
            description="Height (in)",
            layout=ipw.Layout(width="180px"),
        )

        self.btn_bands = ipw.Button(description="Plot bands / levels")
        self.btn_spin = ipw.Button(description="Plot spin density")
        self.btn_orbital = ipw.Button(description="Plot orbital")
        self.btn_neighbors = ipw.Button(description="Plot neighbors")
        self.btn_calculate = ipw.Button(description="Calculate & show bands", button_style="primary", icon="play")
        for button in (self.btn_bands, self.btn_orbital, self.btn_spin, self.btn_neighbors):
            button.button_style = "primary"
            button.layout.width = "190px"
            button.layout.height = "34px"
        self.btn_calculate.layout = ipw.Layout(width="245px", height="36px")
        self.btn_neighbors.on_click(self._on_plot_neighbors)
        self.btn_bands.on_click(self._on_plot_bands)
        self.btn_spin.on_click(self._on_plot_spin)
        self.btn_orbital.on_click(self._on_plot_orbital)
        self.u_text.observe(self._update_spin_button, names="value")

        self.scf_progress = ipw.IntProgress(
            value=0, min=0, max=self.scf_max_iter.value, description="SCF 0%",
            bar_style="info", style={"description_width": "80px"},
            layout=ipw.Layout(width="360px", max_width="100%"),
        )
        self.scf_progress_text = ipw.HTML()
        self.scf_progress_panel = ipw.VBox(
            [self.scf_progress, self.scf_progress_text],
            layout=ipw.Layout(display="none"),
        )
        self._scf_progress_bucket = -1
        self._scf_progress_tolerance = self.scf_tol.value

        self.info_out = ipw.Output()
        self.plot_out = ipw.Output()
        self.real_space_out = ipw.Output()
        self.neighbor_out = ipw.Output()
        self._neighbor_tb = None
        self.neighbor_shell_checkboxes = {}
        self._neighbor_shell_label = ipw.Label("Show neighbor shells:")
        self.neighbor_shell_controls = ipw.HBox(layout=ipw.Layout(flex_flow="row wrap"))
        self._state = {
            "signature": None,
            "tb": None,
            "model": None,
            "mf": None,
            "last_k_vec": None,
            "last_k_dist": None,
            "last_k_node": None,
            "last_k_labels": None,
        }

        self.wannier_panel = WannierPanel(self._wannier_inputs, review_native=self._review_wannier)
        self._circle_size_link = tl.link((self.circle_size, "value"), (self.wannier_panel.circle_size, "value"))
        self.wannier_section = ipw.Accordion(children=[self.wannier_panel], selected_index=None)
        self.wannier_section.set_title(0, "Wannier post-processing — plot bands first")
        from .openbis import OpenbisExportPanel

        self.openbis_export = OpenbisExportPanel(self)
        self.remote = RemotePanel(self._remote_request, self._load_remote_result)
        self.btn_calculate = self.remote.review
        self.btn_review_orbital = ipw.Button(description="Review orbital job", button_style="primary")
        self.btn_review_orbital.on_click(self._review_orbital)
        self.band_index.observe(self.remote.invalidate, names="value")
        self.k_index.observe(self.remote.invalidate, names="value")
        self.k_index.observe(self._update_signed_control, names="value")
        for name in ("n_wannier", "energy_min", "energy_max", "nk", "max_iter", "tolerance",
                     "gradient", "step_size", "disentangle", "use_frozen", "frozen_min", "frozen_max", "hop_cutoff"):
            getattr(self.wannier_panel, name).observe(self.remote.invalidate, names="value")
        self._build_control_tabs()
        super().__init__(
            children=[
                ipw.HTML("""<style>
                    .tb-app .tb-control-field > .widget-label {font-weight: 500; margin-bottom: 2px;}
                    .tb-app .tb-control-section {border-radius: 6px; box-sizing: border-box;}
                    .tb-app .tb-control-field .widget-inline-hbox {margin: 0;}
                    .tb-app .p-TabBar-tab {min-width: 110px;}
                </style><h2>PythTB nanographene tight-binding</h2>"""),
                self.structure_selector,
                self.info_out,
                self.mfh_tabs,
                self.wannier_section,
                self.openbis_export,
            ],
            layout=ipw.Layout(width="100%", overflow="visible", grid_gap="12px"),
        )
        self.add_class("tb-app")
        self.structure_selector.observe(self._on_structure_change, names="structure")
        for control in (self.k_spacing, self.n_kpts, self.k_path):
            control.observe(self._on_k_sampling_change, names="value")
        for control in (self.t_text, self.shell_tol, self.dist_tol):
            control.observe(self._on_connectivity_change, names="value")
        for control in (self.scf_tol, self.scf_max_iter):
            control.observe(self._on_scf_settings_change, names="value")
        for control in (self.orbital_weight, self.spin_weight, self.circle_size):
            control.observe(self._on_real_space_weight_change, names="value")
        self.u_text.observe(self._on_scf_settings_change, names="value")
        self.energy_reference.observe(self._invalidate_wannier, names="value")
        self._sync_neighbor_shell_controls()
        self._on_structure_change({"new": self.structure_selector.structure})
        from .assistant import create_panel

        self.assistant_panel = create_panel(self)
        self.children = (*self.children, self.assistant_panel)

    def close(self):
        if getattr(self, "assistant_panel", None) is not None:
            self.assistant_panel.close()
        super().close()

    def _build_control_tabs(self):
        self.t_text.tooltip = "Signed hopping matrix elements in eV, ordered by neighbor shell; e.g. -2.7, 0, -0.27."
        self.shell_tol.tooltip = "Distance tolerance used to identify separate neighbor shells."
        self.dist_tol.tooltip = "Maximum deviation from a shell distance when assigning its bonds."
        self.band_index.tooltip = (
            "Zero-based eigenstate index. Defaults to the half-filling HOMO/frontier; "
            "Hubbard indices include both spin channels. You can select another state."
        )
        self.k_index.tooltip = "Zero-based point index on the last calculated band path."
        self.signed.layout = ipw.Layout(width="auto")
        self.signed.description = "Show signed amplitude (Γ or finite system)"

        self.connectivity_settings = ipw.Accordion(children=[ipw.VBox([
            control_grid(control_field(self.shell_tol, "Shell tolerance (Å)"),
                         control_field(self.dist_tol, "Bond tolerance (Å)")),
            ipw.HTML("<small>Use the Neighbors tab to inspect the bonds assigned to each shell.</small>"),
        ])], selected_index=None)
        self.connectivity_settings.set_title(0, "Neighbor detection")
        self.hamiltonian_controls = control_section(
            "Hamiltonian",
            control_grid(control_field(self.t_text, "Hoppings t₁, t₂, … (eV)"),
                         control_field(self.u_text, "Hubbard U (eV)")),
            ipw.HTML("<small>Hoppings include their sign. Leave U empty for standard tight binding.</small>"),
            ipw.HBox([ipw.Label("Periodic cell vectors"), *self.pbc_checkboxes],
                     layout=ipw.Layout(flex_flow="row wrap", align_items="center")),
            ipw.HTML("<small>Periodicity initially follows the uploaded geometry.</small>"),
            self.connectivity_settings,
        )
        self.hubbard_details = ipw.Accordion(children=[self.hubbard_info], selected_index=None)
        self.hubbard_details.set_title(0, "Occupations and solver conventions")
        self.scf_controls = control_section(
            "Hubbard convergence",
            control_grid(control_field(self.scf_tol, "Occupation threshold Δn"),
                         control_field(self.scf_max_iter, "Maximum SCF steps")),
            ipw.HTML("<small>Enabled when U is specified. Smaller Δn requires stricter convergence.</small>"),
            self.hubbard_details,
        )
        self.sampling_details = ipw.HTML(
            "<small>Δk is the mean spacing along the selected band path, including endpoints. "
            "Changing Δk updates the point count, and vice versa. The count also sets the full-BZ "
            "Hubbard mesh, which excludes the repeated endpoint. The point count is rounded and "
            "limited to 5000; every path node is included.</small>"
        )
        sampling_help = ipw.Accordion(children=[self.sampling_details], selected_index=None)
        sampling_help.set_title(0, "How path sampling and SCF sampling are related")
        self.sampling_controls = control_section(
            "Path and k-point sampling",
            control_grid(control_field(self.k_path, "Band path"),
                         control_field(self.n_kpts, "Number of k points"),
                         control_field(self.k_spacing, "Mean spacing Δk (Å⁻¹)")),
            self.sampling_info, sampling_help,
        )
        self.model_tab = ipw.VBox([
            control_grid(self.hamiltonian_controls, self.scf_controls, minimum=320),
            self.sampling_controls, self.remote,
        ], layout=ipw.Layout(grid_gap="14px", padding="14px"))

        for control in (self.plot_width, self.plot_height):
            control.layout.width = "145px"
            control.style.description_width = "initial"
        self.band_plot_toolbar = ipw.HBox(
            [self.btn_bands, self.plot_width, self.plot_height],
            layout=ipw.Layout(flex_flow="row wrap", align_items="center", grid_gap="10px"),
        )
        self.bands_tab = ipw.VBox([
            control_grid(control_field(self.energy_min, "Minimum energy (eV)"),
                         control_field(self.energy_max, "Maximum energy (eV)"),
                         control_field(self.energy_reference, "Energy reference"),
                         control_field(self.band_spin, "Spin channels"), minimum=220),
            ipw.HTML("<small>Path, sampling and Hubbard settings are in Model &amp; SCF. "
                     "Plots use the saved calculation. Changed model settings require a reviewed new job.</small>"),
            self.band_plot_toolbar, self.scf_progress_panel, self.plot_out,
        ], layout=ipw.Layout(grid_gap="12px", padding="14px"))

        self.orbital_controls = control_section(
            "Orbital",
            control_grid(ipw.VBox([control_field(self.band_index, "Band / level index"), self.frontier_info]),
                         control_field(self.k_index, "k-point index"),
                         control_field(self.orbital_weight, "Orbital isovalue (%)")),
            self.signed, ipw.HBox([self.btn_review_orbital, self.btn_orbital], layout=ipw.Layout(flex_flow="row wrap")),
            ipw.HTML("<small>Orbital evaluation runs on the selected Code using the saved model; it does not repeat Hubbard SCF.</small>"),
        )
        self.spin_controls = control_section(
            "Spin density",
            control_field(self.spin_weight, "Spin isovalue (%)"),
            ipw.HTML("<small>Requires a Hubbard calculation. Red and blue indicate opposite signs of n↑ − n↓.</small>"),
            self.btn_spin,
        )
        self.real_space_tab = ipw.VBox([
            control_grid(self.orbital_controls, self.spin_controls, minimum=320),
            control_grid(control_field(self.circle_size, "Maximum circle diameter (× carbon)"),
                         ipw.HTML("<small>Isovalues are percentages of the peak atomic weight. "
                                  "Size 2 means twice the carbon-marker diameter and is shared with Wannier plots.</small>")),
            self.scf_progress_panel, self.real_space_out,
        ], layout=ipw.Layout(grid_gap="14px", padding="14px"))
        self.neighbors_tab = ipw.VBox([
            ipw.HTML("<small>Inspect the bonds used by the Hamiltonian. Shell visibility changes only this plot; "
                     "hoppings and neighbor tolerances are set in Model &amp; SCF.</small>"),
            self.neighbor_shell_controls, self.btn_neighbors, self.neighbor_out,
        ], layout=ipw.Layout(grid_gap="12px", padding="14px"))
        self.mfh_tabs = ipw.Tab(children=[self.model_tab, self.bands_tab, self.real_space_tab, self.neighbors_tab])
        for i, title in enumerate(["Model & SCF", "Bands", "Orbitals & spin", "Neighbors"]):
            self.mfh_tabs.set_title(i, title)
        self.mfh_tabs.selected_index = 0

    def _current_atoms(self):
        """Apply model PBC to a copy, preserving the imported structure."""
        atoms = self.structure_selector.structure
        if atoms is None:
            return None
        atoms = atoms.copy()
        atoms.set_pbc([checkbox.value for checkbox in self.pbc_checkboxes])
        return atoms

    def _current_u(self) -> Optional[float]:
        return parse_optional_float(self.u_text.value)

    def _update_spin_button(self, *_):
        atoms = self._current_atoms()
        dim = len(periodic_dirs(atoms)) if atoms is not None else 0
        hubbard = self._current_u() is not None
        self.btn_spin.disabled = not hubbard or dim > 1
        self.scf_tol.disabled = not hubbard or dim > 1
        self.scf_max_iter.disabled = not hubbard or dim > 1
        self.band_spin.disabled = not hubbard
        self.hubbard_info.value = (
            "<small>Half filling (one electron per C); "
            + ("equal total ↑/↓ populations; " if dim == 1 else "lowest-energy occupations; ")
            + f"random initial moments (seed 123); mixing 0.3; maximum {self.scf_max_iter.value} iterations. "
            "Δn is the maximum occupation change after mixing. Select up, down or both under Spin channels in the band plot.</small>"
            if hubbard else ""
        )

    def _update_signed_control(self, _=None):
        atoms = self._current_atoms()
        path = self._state["last_k_vec"]
        index = self.k_index.value
        dimensions = len(periodic_dirs(atoms)) if atoms is not None else None
        at_gamma = (dimensions == 1 and path is not None and index < len(path)
                    and np.linalg.norm(path[index]) < 1e-12)
        self.signed.disabled = dimensions != 0 and not at_gamma
        if self.signed.disabled:
            self.signed.value = False

    def _apply_dimensionality_state(self, atoms):
        dim = len(periodic_dirs(atoms)) if atoms is not None else 0
        finite = dim == 0
        one_dimensional = dim == 1

        self.k_path.disabled = finite or not one_dimensional
        self.n_kpts.disabled = finite or not one_dimensional
        self.k_spacing.disabled = finite or not one_dimensional
        self.k_index.disabled = finite or not one_dimensional
        if finite:
            self.k_index.max = 0
            self.k_index.value = 0
            self.btn_bands.description = "Plot levels"
        elif one_dimensional:
            self.btn_bands.description = "Plot bands"
        else:
            self.btn_bands.description = f"{dim}D path unavailable"

        self.btn_neighbors.disabled = atoms is None
        for checkbox in self.neighbor_shell_checkboxes.values():
            checkbox.disabled = atoms is None
        self.btn_calculate.disabled = atoms is None or dim > 1
        self.btn_calculate.description = "Review calculation"
        self.mfh_tabs.set_title(1, "Levels" if finite else "Bands")
        self.btn_bands.disabled = dim > 1
        self._update_signed_control()
        self.btn_orbital.disabled = dim > 1
        self._update_spin_button()

    def _on_structure_change(self, change):
        if not getattr(self, "_loading_saved_result", False):
            self._state.pop("saved_source_uuid", None)
            self._state.pop("saved_geometry_digest", None)
        atoms = change["new"]
        self._syncing_pbc = True
        try:
            for index, checkbox in enumerate(self.pbc_checkboxes):
                checkbox.value = bool(atoms.pbc[index]) if atoms is not None else False
                checkbox.disabled = atoms is None
        finally:
            self._syncing_pbc = False
        self._refresh_geometry()

    def _on_pbc_change(self, _):
        if not self._syncing_pbc:
            self._refresh_geometry()

    def _refresh_geometry(self):
        self._neighbor_tb = None
        self.neighbor_out.clear_output()
        atoms = self._current_atoms()
        self._sync_k_sampling(source="spacing")
        self._reset_solution(clear_plot=True)
        self._reset_run_controls()
        self._apply_dimensionality_state(atoms)
        self._state["structure_digest"] = (
            structure_digest(atoms) if atoms is not None else None
        )
        with self.info_out:
            clear_output()
            if atoms is not None:
                display(Markdown(summarize_geometry(atoms)))

    def _on_scf_settings_change(self, _):
        self._reset_solution(clear_plot=True)
        self._reset_run_controls()
        self._update_spin_button()

    def _on_connectivity_change(self, _):
        self._neighbor_tb = None
        self.neighbor_out.clear_output()
        self._sync_neighbor_shell_controls()
        self._reset_solution(clear_plot=True)
        self._reset_run_controls()

    def _on_k_sampling_change(self, change):
        if self._syncing_k_sampling:
            return
        source = "count" if change["owner"] is self.n_kpts else "spacing"
        self._sync_k_sampling(source)
        self._reset_solution(clear_plot=True)
        self._reset_run_controls()

    def _sync_k_sampling(self, source):
        """Link mean reciprocal spacing and the endpoint-inclusive path count."""
        atoms = self._current_atoms()
        self._sampling_error = None
        self.sampling_info.value = ""
        if atoms is None or len(periodic_dirs(atoms)) != 1:
            return

        self._syncing_k_sampling = True
        try:
            axis = periodic_dirs(atoms)[0]
            length = float(np.linalg.norm(atoms.cell[axis]))
            if not np.isfinite(length) or length <= 0:
                raise ValueError("The periodic cell vector must have a positive length.")
            _, nodes = parse_k_path_1d(self.k_path.value)
            bz_length = 2.0 * np.pi / length
            path_length = bz_length * float(np.sum(np.linalg.norm(np.diff(nodes, axis=0), axis=1)))
            if not np.isfinite(path_length) or path_length <= 0:
                raise ValueError("Choose a k-path with nonzero length, e.g. G X G.")
            if len(nodes) > self.n_kpts.max:
                raise ValueError("The k-path has more nodes than the point-count limit.")
            self.n_kpts.min = len(nodes)
            if source == "count":
                self.k_spacing.value = path_length / (self.n_kpts.value - 1)
            else:
                spacing = float(self.k_spacing.value)
                if not np.isfinite(spacing) or spacing <= 0:
                    raise ValueError("k spacing must be a positive, finite number.")
                requested = path_length / spacing
                if not np.isfinite(requested):
                    raise ValueError("The requested k-point count is too large.")
                count = int(np.floor(requested + 0.5)) + 1
                self.n_kpts.value = max(self.n_kpts.min, min(self.n_kpts.max, count))
            self.sampling_info.value = (
                f"<small>BZ length: {bz_length:.5g} Å⁻¹ · Path length: {path_length:.5g} Å⁻¹ · "
                f"Actual Δk: {path_length / (self.n_kpts.value - 1):.5g} Å⁻¹</small>"
            )
        except ValueError as exc:
            self._sampling_error = str(exc)
            self.sampling_info.value = f"<span style='color:#b22222'>{escape(str(exc))}</span>"
        finally:
            self._syncing_k_sampling = False

    def _reset_solution(self, clear_plot=False):
        if hasattr(self, "remote"):
            self.remote.invalidate()
        self._state.pop("remote_result", None)
        self._state.pop("model_job_uuid", None)
        self.scf_progress_panel.layout.display = "none"
        self.scf_progress.value = 0
        self.scf_progress.description = "SCF 0%"
        self.scf_progress_text.value = ""
        self._real_space_plot = None
        self._state["export_bands"] = {}
        self._state["export_orbitals"] = {}
        self.wannier_panel.invalidate()
        self.wannier_panel.set_available(False)
        self.wannier_section.set_title(0, "Wannier post-processing — plot bands first")
        self._state.update(
            {
                "signature": None,
                "tb": None,
                "model": None,
                "mf": None,
                "last_k_vec": None,
                "last_k_dist": None,
                "last_k_node": None,
                "last_k_labels": None,
            }
        )
        self.k_index.max = 0
        self.k_index.value = 0
        self._update_signed_control()
        if clear_plot:
            self.plot_out.clear_output()
            self.real_space_out.clear_output()

    def _reset_run_controls(self):
        atoms = self._current_atoms()
        n_carbon = sum(symbol == "C" for symbol in atoms.get_chemical_symbols()) if atoms is not None else 0
        self.frontier_info.value = ""
        if n_carbon:
            # Neutral pi model: one electron per C. Plain TB has two electrons
            # per spatial state; Hubbard includes each spin state explicitly.
            spinful = self._current_u() is not None
            frontier = n_carbon - 1 if spinful else (n_carbon - 1) // 2
            self.band_index.value = frontier
            name = "Valence/frontier band" if periodic_dirs(atoms) else "HOMO"
            if not spinful and n_carbon % 2 and not periodic_dirs(atoms):
                name = "HOMO (singly occupied)"
            convention = "zero-based; half filling" + ("; both spins" if spinful else "")
            self.frontier_info.value = f"<small>{name} is <b>N = {frontier}</b> ({convention}).</small>"
        else:
            self.band_index.value = 0
        self.k_index.max = 0
        self.k_index.value = 0

    def _make_signature(self):
        atoms = self._current_atoms()
        if atoms is None:
            return None
        return (
            self._state.get("structure_digest"),
            tuple(np.array(atoms.pbc, dtype=bool).tolist()),
            tuple(parse_hoppings(self.t_text.value)),
            self._current_u(),
            float(self.scf_tol.value) if self._current_u() is not None else None,
            int(self.scf_max_iter.value) if self._current_u() is not None else None,
            self.k_path.value,
            int(self.n_kpts.value),
            float(self.shell_tol.value),
            float(self.dist_tol.value),
        )

    def _build_tb(self):
        """Build the same connectivity for the solver and neighbor diagnostic."""
        atoms = self._current_atoms()
        if atoms is None:
            raise ValueError("Upload or select a structure first.")
        tb = NanoGrapheneTB(
            atoms,
            periodic_dirs=periodic_dirs(atoms),
            shell_tol=float(self.shell_tol.value),
            distance_tol=float(self.dist_tol.value),
        )
        tb.set_hoppings(parse_hoppings(self.t_text.value))
        return tb

    def _sync_neighbor_shell_controls(self):
        try:
            count = len(parse_hoppings(self.t_text.value))
        except ValueError:
            self.neighbor_shell_controls.layout.display = "none"
            return
        for shell in list(self.neighbor_shell_checkboxes):
            if shell > count:
                checkbox = self.neighbor_shell_checkboxes.pop(shell)
                checkbox.unobserve(self._on_neighbor_shell_change, names="value")
                checkbox.close()
                checkbox.layout.close()
                checkbox.style.close()
        for shell in range(1, count + 1):
            if shell not in self.neighbor_shell_checkboxes:
                ordinal = {1: "1st", 2: "2nd", 3: "3rd"}.get(shell, f"{shell}th")
                color = SHELL_COLORS[(shell - 1) % len(SHELL_COLORS)].split(":")[-1]
                checkbox = ipw.Checkbox(
                    value=True, description=f"{ordinal} ({color})", indent=False,
                    disabled=self.structure_selector.structure is None,
                    tooltip="Show this shell in the neighbor plot",
                    layout=ipw.Layout(width="135px"),
                )
                checkbox.observe(self._on_neighbor_shell_change, names="value")
                self.neighbor_shell_checkboxes[shell] = checkbox
        self.neighbor_shell_controls.children = (
            self._neighbor_shell_label, *self.neighbor_shell_checkboxes.values()
        )
        self.neighbor_shell_controls.layout.display = ""

    def _on_neighbor_shell_change(self, _):
        if self._neighbor_tb is not None:
            self._draw_neighbors()

    def _on_plot_neighbors(self, _):
        self.mfh_tabs.selected_index = 3
        try:
            self._neighbor_tb = self._build_tb()
        except Exception as exc:
            self._neighbor_tb = None
            with self.neighbor_out:
                clear_output()
                print(f"Could not plot neighbors: {exc}")
            return
        self._draw_neighbors()

    def _draw_neighbors(self):
        selected = [shell for shell, checkbox in self.neighbor_shell_checkboxes.items() if checkbox.value]
        with self.neighbor_out:
            clear_output(wait=True)
            try:
                fig = plot_neighbors(self._neighbor_tb, shells=selected)
                try:
                    plt.show()
                finally:
                    plt.close(fig)
                display(Markdown(neighbor_summary(self._neighbor_tb)))
            except Exception as exc:
                print(f"Could not plot neighbors: {exc}")

    def _show_scf_progress(self, iteration, density_change, status, style="info"):
        limit = self.scf_progress.max
        percent = 100 * iteration // limit
        self._scf_progress_residual = density_change
        self.scf_progress.value = iteration
        self.scf_progress.description = f"SCF {percent}%"
        self.scf_progress.bar_style = style
        residual = "pending" if density_change is None else f"{density_change:.3e}"
        self.scf_progress_text.value = (
            f"<small><b>{status}</b> · {iteration}/{limit} steps ({percent}% of limit) · "
            f"max Δn = {residual} · target &lt; {self._scf_progress_tolerance:.3e}</small>"
        )

    def _start_scf_progress(self):
        self.scf_progress.value = 0
        self.scf_progress.max = int(self.scf_max_iter.value)
        self._scf_progress_tolerance = float(self.scf_tol.value)
        self._scf_progress_bucket = -1
        self._show_scf_progress(0, None, "Starting SCF")
        self.scf_progress_panel.layout.display = ""

    def _on_scf_progress(self, iteration, density_change):
        # Send small widget updates at 10% milestones, plus the first step.
        bucket = 10 * iteration // self.scf_progress.max
        if bucket > self._scf_progress_bucket or iteration == 1:
            self._scf_progress_bucket = bucket
            self._show_scf_progress(iteration, density_change, "SCF running")

    def _ensure_solution(self):
        atoms = self._current_atoms()
        if atoms is None:
            raise ValueError("Upload or select a structure first.")
        if len(periodic_dirs(atoms)) == 1 and self._sampling_error:
            raise ValueError(self._sampling_error)

        if self._current_u() is not None:
            validate_scf_tolerance(self.scf_tol.value)
        signature = self._make_signature()
        if signature == self._state["signature"] and self._state["tb"] is not None:
            return self._state["tb"], self._state["model"], self._state["mf"]

        raise ValueError("Review and submit a PythTB calculation, then Open its saved result. Plotting never starts a local solver.")

    def _remote_request(self):
        from .remote_worker import PROTOCOL, engine_identity
        atoms = self._current_atoms()
        if atoms is None:
            raise ValueError("Upload or select a structure first.")
        if len(periodic_dirs(atoms)) > 1:
            raise ValueError("This app's band path supports finite and 1D periodic models.")
        if self._sampling_error:
            raise ValueError(self._sampling_error)
        if self._current_u() is not None:
            validate_scf_tolerance(self.scf_tol.value)
        request = {
            "protocol": PROTOCOL, "engine_sha256": engine_identity(),
            "atoms": {"numbers": atoms.numbers.tolist(), "positions": atoms.positions.tolist(),
                      "cell": atoms.cell.array.tolist(), "pbc": atoms.pbc.tolist()},
            "hoppings": parse_hoppings(self.t_text.value), "shell_tol": float(self.shell_tol.value),
            "distance_tol": float(self.dist_tol.value), "U": self._current_u(),
            "scf_tol": float(self.scf_tol.value), "scf_max_iter": int(self.scf_max_iter.value),
            "n_kpts": int(self.n_kpts.value), "k_path": self.k_path.value,
        }
        node = getattr(self.structure_selector, "structure_node", None)
        if node is not None and node.is_stored:
            request["source_structure_uuid"] = str(node.uuid)
        elif (self._state.get("saved_source_uuid")
              and self._state.get("saved_geometry_digest") == structure_digest(atoms)):
            request["source_structure_uuid"] = self._state["saved_source_uuid"]
        return request

    def _load_remote_result(self, request, result):
        source = request.get("base_request", request)
        opened_uuid = self.remote.opened_uuid
        model_uuid = request.get("reference_uuid", opened_uuid)
        # Restore actual stored inputs in a fresh page; no scientific node writes.
        from ase import Atoms
        data = source["atoms"]
        restored = Atoms(numbers=data["numbers"], positions=data["positions"],
                         cell=data["cell"], pbc=data["pbc"])
        current = self._current_atoms()
        if current is None or structure_digest(current) != structure_digest(restored):
            self._loading_saved_result = True
            try:
                self.structure_selector.structure = restored
            finally:
                self._loading_saved_result = False
        for checkbox, value in zip(self.pbc_checkboxes, data["pbc"]):
            checkbox.value = value
        self.t_text.value = ", ".join(str(value) for value in source["hoppings"])
        self.u_text.value = "" if source["U"] is None else str(source["U"])
        self.shell_tol.value = source["shell_tol"]
        self.dist_tol.value = source["distance_tol"]
        self.scf_tol.value = source["scf_tol"]
        self.scf_max_iter.value = source["scf_max_iter"]
        self.k_path.value = source["k_path"]
        self.n_kpts.value = source["n_kpts"]
        if request.get("operation") == "wannier":
            self.energy_reference.value = "raw" if request["wannier_settings"]["energy_offset_ev"] == 0 else "neutral"
        summary, arrays, tb, model, mf = result
        self._state.update(signature=self._make_signature(), tb=tb, model=model, mf=mf,
                           remote_result=(summary, arrays), model_job_uuid=model_uuid,
                           native_result_uuid=opened_uuid,
                           saved_source_uuid=source.get("source_structure_uuid"),
                           saved_geometry_digest=structure_digest(self._current_atoms()))
        if mf is not None:
            self.scf_progress.max = int(self.scf_max_iter.value)
            self._scf_progress_tolerance = float(self.scf_tol.value)
            self.scf_progress_panel.layout.display = ""
            self._show_scf_progress(mf.n_iter, mf.density_change,
                                    "Converged" if mf.converged else "Not converged — iteration limit reached",
                                    "success" if mf.converged else "warning")
        self._on_plot_bands(None)
        if request.get("operation") == "orbital":
            self.band_index.value = request["band_index"]
            self.k_index.value = request["k_index"]
            self._on_plot_orbital(None)
        elif request.get("operation") == "wannier":
            from .remote_wannier import restore_wannier
            restored = restore_wannier(summary, arrays, tb)
            self.wannier_panel.load_native(*restored, settings=request["wannier_settings"])
            self.wannier_section.selected_index = 0

    def _review_wannier(self):
        from .remote_services import wannier_request
        self.mfh_tabs.selected_index = 0
        def request():
            _tb, _model, mf = self._ensure_solution()
            if mf is not None and not mf.converged:
                raise ValueError("Converge the saved Hubbard model before Wannierization.")
            return wannier_request(self._state["model_job_uuid"], self.wannier_panel.settings(self._display_energy_reference()))
        self.remote.review_from(request, "Wannier localization and validation")

    def _orbital_request(self):
        from .remote_services import orbital_request
        self._ensure_solution()
        source = self._state.get("model_job_uuid")
        if not source:
            raise ValueError("Open a saved model calculation before reviewing an orbital.")
        return orbital_request(source, int(self.band_index.value), int(self.k_index.value))

    def _review_orbital(self, _):
        self.mfh_tabs.selected_index = 0
        self.remote.review_from(self._orbital_request, "Selected orbital")

    def _band_plot_settings(self):
        energy_limits = (self.energy_min.value, self.energy_max.value)
        figsize = (self.plot_width.value, self.plot_height.value)
        if not np.all(np.isfinite((*energy_limits, *figsize))):
            raise ValueError("Plot limits and dimensions must be finite numbers.")
        if energy_limits[0] >= energy_limits[1]:
            raise ValueError("Energy minimum must be below the energy maximum.")
        if min(figsize) <= 0:
            raise ValueError("Plot width and height must be positive.")
        return energy_limits, figsize

    def _invalidate_wannier(self, *_):
        self.wannier_panel.invalidate()
        self._update_wannier_availability()

    def _update_wannier_availability(self):
        try:
            ready = (self._state["model"] is not None
                     and self._state["signature"] == self._make_signature()
                     and self._state["last_k_vec"] is not None
                     and len(self._state["tb"].periodic_dirs) == 1)
        except (ValueError, TypeError):
            ready = False
        self.wannier_panel.set_available(ready)
        self.wannier_section.set_title(0, "Wannier post-processing" if ready
                                      else "Wannier post-processing — plot bands first")

    def _wannier_inputs(self):
        self._update_wannier_availability()
        if not self.wannier_panel.available:
            raise ValueError("Plot bands for the current model settings before Wannierization.")
        offset, label = self._display_energy_reference()
        return (self._state["tb"], self._state["model"], self._state["mf"],
                self._current_u(), offset, label)

    def _display_energy_reference(self):
        U = self._current_u()
        if self.energy_reference.value == "neutral" and U is not None:
            return 0.5 * U, "E − U/2 (eV)"
        return 0.0, "Energy (eV; raw)"

    def _print_energy_reference(self):
        offset, label = self._display_energy_reference()
        if self.energy_reference.value == "neutral" and self._current_u() is not None:
            print(f"Displayed energy: E − U/2; subtracting {offset:g} eV. This is the neutral Hubbard reference.")
        else:
            print("Displayed energy: raw Hamiltonian eigenvalues; no offset subtracted.")
        return offset, label

    def _band_channels(self, model, k_vec, offset):
        remote = self._state.get("remote_result")
        if remote is not None:
            arrays = remote[1]
            if not model.spinful:
                energies = arrays["band_energies"].copy()
                self._state["export_bands"] = {"energies_tb": energies}
                return [("TB", energies - offset, "black", "-")]
            up, down = arrays["energies_up"].copy(), arrays["energies_down"].copy()
            self._state["export_bands"] = {"energies_up": up, "energies_down": down}
            channels = []
            if self.band_spin.value in {"both", "up"}:
                channels.append(("Spin up", up - offset, "tab:red", "-"))
            if self.band_spin.value in {"both", "down"}:
                channels.append(("Spin down", down - offset, "tab:blue", "--"))
            return channels
        if not model.spinful:
            energies = np.asarray(model.solve_ham(**({"k_pts": k_vec} if k_vec is not None else {})))
            self._state["export_bands"] = {"energies_tb": energies.copy()}
            return [("TB", energies - offset, "black", "-")]
        up, down = spin_resolved_bands(model, k_vec)
        self._state["export_bands"] = {
            "energies_up": up.copy(),
            "energies_down": down.copy(),
        }
        channels = []
        if self.band_spin.value in {"both", "up"}:
            channels.append(("Spin up", up - offset, "tab:red", "-"))
        if self.band_spin.value in {"both", "down"}:
            channels.append(("Spin down", down - offset, "tab:blue", "--"))
        return channels

    def _on_plot_bands(self, _):
        self.mfh_tabs.selected_index = 1
        with self.plot_out:
            clear_output()
            try:
                energy_limits, figsize = self._band_plot_settings()
                tb, model, mf = self._ensure_solution()
                self._print_mf_summary(mf)
                offset, energy_label = self._print_energy_reference()
                dim_k = len(tb.periodic_dirs)

                if dim_k == 0:
                    channels = self._band_channels(model, None, offset)
                    plt.figure(figsize=figsize)
                    for name, levels, color, style in channels:
                        evals = np.ravel(levels)
                        plt.scatter(np.zeros_like(evals), evals, c=color, s=36)
                        for index, energy in enumerate(evals):
                            plt.plot([-0.12, 0.12], [energy, energy], color=color, ls=style,
                                     lw=1, label=name if index == 0 else None)
                    if model.spinful:
                        plt.legend(fontsize=8)
                    plt.xlim(-0.3, 0.3)
                    plt.xticks([])
                    plt.ylabel(energy_label)
                    plt.ylim(*energy_limits)
                    plt.title("Energy levels")
                    plt.tight_layout()
                    plt.show()
                    return

                k_vec, k_dist, k_node, labels = build_reduced_path(
                    tb,
                    n_kpath=int(self.n_kpts.value),
                    path_text=self.k_path.value,
                )
                channels = self._band_channels(model, k_vec, offset)
                self._state["export_bands"].update(
                    k_points=np.array(k_vec), k_distance=np.array(k_dist)
                )
                self._state.update(
                    {
                        "last_k_vec": k_vec,
                        "last_k_dist": k_dist,
                        "last_k_node": k_node,
                        "last_k_labels": labels,
                    }
                )
                self._update_wannier_availability()
                self.k_index.max = max(0, len(k_vec) - 1)
                self._update_signed_control()
                self.k_index.value = min(self.k_index.value, self.k_index.max)

                plt.figure(figsize=figsize)
                for name, energies, color, style in channels:
                    bands = bands_k_by_band(energies, len(k_vec))
                    for band in range(bands.shape[1]):
                        plt.plot(k_dist, bands[:, band], color=color, ls=style,
                                 lw=1, label=name if band == 0 else None)
                if model.spinful:
                    plt.legend(fontsize=8)
                for x_value in k_node:
                    plt.axvline(x_value, color="0.75", lw=0.8)
                plt.xticks(k_node, labels)
                plt.ylabel(energy_label)
                plt.ylim(*energy_limits)
                plt.tight_layout()
                plt.show()
            except Exception as exc:
                print(f"Could not plot bands / levels: {exc}")

    def _on_plot_spin(self, _):
        self.mfh_tabs.selected_index = 2
        self._real_space_plot = None
        with self.real_space_out:
            clear_output()
            try:
                U = self._current_u()
                if U is None:
                    raise ValueError("Spin density is available only when U is provided.")
                tb, _model, mf = self._ensure_solution()
                if mf is None:
                    raise ValueError("No mean-field result available.")
                self._print_mf_summary(mf)
                plot_site_values(tb.atoms, mf.spin_density, title="Spin density", mode="spin",
                                 percent=self.spin_weight.value, circle_scale=self.circle_size.value)
                self._real_space_plot = {"kind": "spin", "signature": self._make_signature(),
                                         "atoms": tb.atoms.copy(), "values": mf.spin_density.copy()}
            except Exception as exc:
                print(f"Could not plot spin density: {exc}")

    def _on_plot_orbital(self, _):
        self.mfh_tabs.selected_index = 2
        self._real_space_plot = None
        with self.real_space_out:
            clear_output()
            try:
                tb, model, mf = self._ensure_solution()
                self._print_mf_summary(mf)
                offset, energy_label = self._print_energy_reference()
                dim_k = len(tb.periodic_dirs)
                spinful = self._current_u() is not None
                if dim_k == 0:
                    k_vec = None
                    ik = None
                else:
                    k_path = self._state.get("last_k_vec")
                    if k_path is None:
                        raise ValueError("Plot bands first so the k-path is defined.")
                    ik = int(self.k_index.value)
                    k_vec = np.atleast_1d(np.array(k_path[ik], dtype=float))

                saved = self._state.get("remote_result")
                selection = {"band_index": int(self.band_index.value), "k_index": ik if ik is not None else 0}
                if not saved or saved[0].get("orbital_selection") != selection:
                    raise ValueError("Review and submit the selected orbital job, then Open its result. No diagonalization runs in the notebook.")
                evals, psi = saved[1]["orbital_eigenvalues"], saved[1]["orbital_vector"]
                key = f"orbital_b{int(self.band_index.value)}_k{ik if ik is not None else 0}"
                self._state.setdefault("export_orbitals", {})[key] = psi.copy()
                plot_orbital(
                    tb.atoms,
                    psi,
                    int(self.band_index.value),
                    spinful=spinful,
                    signed=bool(self.signed.value),
                    percent=self.orbital_weight.value,
                    circle_scale=self.circle_size.value,
                    is_gamma=(dim_k == 0)
                    or (k_vec is not None and np.linalg.norm(k_vec) < 1e-12),
                )
                self._real_space_plot = {
                    "kind": "orbital", "signature": self._make_signature(), "atoms": tb.atoms.copy(),
                    "psi": psi.copy(), "band_index": int(self.band_index.value), "spinful": spinful,
                    "signed": bool(self.signed.value),
                    "is_gamma": dim_k == 0 or (k_vec is not None and np.linalg.norm(k_vec) < 1e-12),
                }
                energy = np.ravel(evals)[int(self.band_index.value)] - offset
                if k_vec is None:
                    print(f"{energy_label} = {energy:.6f}")
                else:
                    print(f"k index = {ik}; k = {np.array(k_vec)}; {energy_label} = {energy:.6f}")
            except Exception as exc:
                print(f"Could not plot orbital: {exc}")

    def _on_real_space_weight_change(self, change):
        cached = self._real_space_plot
        if cached is None or cached["signature"] != self._make_signature():
            return
        expected = self.spin_weight if cached["kind"] == "spin" else self.orbital_weight
        if change["owner"] is not expected and change["owner"] is not self.circle_size:
            return
        with self.real_space_out:
            clear_output(wait=True)
            self._print_mf_summary(self._state["mf"])
            if cached["kind"] == "spin":
                plot_site_values(cached["atoms"], cached["values"], title="Spin density", mode="spin",
                                 percent=self.spin_weight.value, circle_scale=self.circle_size.value)
            else:
                plot_orbital(**{key: cached[key] for key in
                               ("atoms", "psi", "band_index", "spinful", "signed", "is_gamma")},
                             percent=self.orbital_weight.value, circle_scale=self.circle_size.value)

    @staticmethod
    def _print_mf_summary(mf):
        if mf is not None:
            status = "Converged" if mf.converged else "WARNING: NOT CONVERGED — provisional result"
            print(
                f"{status}; iterations = {mf.n_iter}; "
                f"maximum Δn = {mf.density_change:.3e}; threshold = {mf.tolerance:.3e}."
            )
            if not mf.converged:
                display(Markdown("**WARNING: Hubbard self-consistency has not converged. The following plot is provisional.**"))




def bands_k_by_band(bands, n_kpts):
    bands = np.asarray(bands, dtype=float)
    if bands.ndim == 1:
        bands = bands.reshape(1, -1)
    if bands.shape[0] == n_kpts:
        return bands
    if bands.shape[1] == n_kpts:
        return bands.T
    raise RuntimeError(f"Unexpected bands shape: {bands.shape}")




def periodic_dirs(atoms):
    return [i for i, flag in enumerate(atoms.pbc) if flag]


def structure_digest(atoms):
    hasher = hashlib.md5()
    hasher.update(np.asarray(atoms.get_atomic_numbers(), dtype=np.int16).tobytes())
    hasher.update(np.asarray(atoms.get_positions(), dtype=float).tobytes())
    hasher.update(np.asarray(atoms.cell.array, dtype=float).tobytes())
    hasher.update(np.asarray(atoms.pbc, dtype=bool).tobytes())
    return hasher.hexdigest()


def site_scatter(ax, xy, weights, colors, circle_scale=DEFAULT_CIRCLE_SCALE, edgecolor="k", alpha=0.85):
    weights = np.asarray(weights, dtype=float)
    return ax.scatter(xy[:, 0], xy[:, 1], s=circle_areas(weights, circle_scale), c=colors,
                      edgecolors=edgecolor, linewidths=0.6, alpha=alpha, zorder=2)


def plot_site_values(atoms, values, title: str, mode: str = "unsigned", percent=DEFAULT_ISOVALUE, weights=None,
                     circle_scale=DEFAULT_CIRCLE_SCALE):
    carbon_indices = [i for i, symbol in enumerate(atoms.get_chemical_symbols()) if symbol == "C"]
    xy, axes = project_positions_to_2d(atoms.get_positions()[carbon_indices])
    values = np.atleast_1d(np.asarray(values, dtype=float))
    if weights is None:
        weights = np.abs(values) if mode == "spin" else np.abs(values) ** 2
    weights = np.asarray(weights, dtype=float)
    active = relative_weight_mask(weights, percent)
    visible = weight_percent(weights, active)
    fig, ax = plt.subplots(figsize=(6, 4))
    suffix = f" · isovalue {percent:g}% of peak · shown weight {visible:.2f}%"
    if not np.any(weights):
        suffix += " (zero weight)"
    ax.set_title(title + "\n" + suffix.lstrip(" ·"), fontsize=10)
    ax.scatter(xy[:, 0], xy[:, 1], c=".8", s=CARBON_MARKER_AREA, zorder=1)
    colors = np.where(values >= 0, "red", "blue") if mode in {"spin", "signed"} else np.full(len(values), "black")
    site_scatter(ax, xy[active], weights[active], colors[active], circle_scale=circle_scale)
    ax.set_aspect("equal")
    ax.set_xlabel(f"Cartesian axis {axes[0]} (Å)")
    ax.set_ylabel(f"Cartesian axis {axes[1]} (Å)")
    plt.tight_layout()
    plt.show()
    return fig


def plot_orbital(atoms, psi, band_index: int, spinful: bool, signed: bool, is_gamma: bool, percent=DEFAULT_ISOVALUE,
                 circle_scale=DEFAULT_CIRCLE_SCALE):
    if signed and not is_gamma:
        raise ValueError("Signed orbital view is only enabled for isolated systems or at Gamma.")
    psi = np.asarray(psi)
    if spinful:
        if psi.ndim == 1:
            psi = psi.reshape(-1, 2)
        elif psi.ndim != 2 or psi.shape[1] != 2:
            raise ValueError(f"Unexpected spinful orbital shape: {psi.shape}")
        channels = [(" spin up", psi[:, 0]), (" spin down", psi[:, 1])]
    else:
        channels = [("", psi)]
    for name, coefficients in channels:
        plot_site_values(
            atoms, np.real(coefficients) if signed else np.abs(coefficients),
            title=f"Orbital {band_index}{name}" + (" (signed amplitude)" if signed else ""),
            mode="signed" if signed else "unsigned", percent=percent,
            weights=np.abs(coefficients) ** 2, circle_scale=circle_scale,
        )


def display_app():
    display(TightBindingApp())
