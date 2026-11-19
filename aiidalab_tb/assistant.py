"""Explicit chat bindings for the current tight-binding form."""

import hashlib
from pathlib import PurePath

TEXT_STRUCTURE_SUFFIXES = (".xyz", ".extxyz", ".cif", ".pdb", ".mol", ".sdf", ".cdxml")


def search_structures(query="", limit=20, offset=0):
    """Read bounded structure metadata, without returning or retaining ORM nodes."""
    from aiida import orm
    from aiidalab_ai_assistant.operations import profile_name

    profile = profile_name()
    filters = {}
    if query:
        filters["or"] = [
            {"label": {"ilike": f"%{query}%"}},
            {"description": {"ilike": f"%{query}%"}},
        ]
    qb = orm.QueryBuilder().append(
        (orm.StructureData, orm.CifData),
        filters=filters,
        tag="s",
        project=["uuid", "id", "label", "node_type", "ctime"],
    )
    total = qb.count()
    rows = (
        qb.order_by({"s": {"ctime": "desc", "id": "desc"}})
        .offset(offset)
        .limit(limit)
        .all()
    )
    return {
        "profile": profile,
        "total": total,
        "items": [
            dict(
                zip(
                    ("uuid", "pk", "label", "node_type", "created"),
                    [*row[:-1], row[-1].isoformat()],
                    strict=True,
                )
            )
            for row in rows
        ],
        "next_offset": offset + len(rows) if offset + len(rows) < total else None,
    }


def make_adapter(app):
    from aiidalab_ai_assistant.forms import FormAdapter, atoms_context
    from aiidalab_ai_assistant.tools import object_schema

    importers = getattr(app.structure_selector, "assistant_importers", {})
    cdxml = importers.get("cdxml")

    names = (
        "t_text",
        "u_text",
        "scf_tol",
        "scf_max_iter",
        "k_path",
        "n_kpts",
        "shell_tol",
        "dist_tol",
        "energy_reference",
        "band_index",
        "k_index",
        "band_spin",
    )

    def fields():
        result = {name: getattr(app, name) for name in names}
        result.update(zip(("pbc_a", "pbc_b", "pbc_c"), app.pbc_checkboxes, strict=True))
        if cdxml is not None and cdxml._cdxml_content is not None:
            result["cdxml_structure"] = cdxml.structure_selector
            for name in (
                "nunits",
                "use_clever_hydrogenation",
                "symmetrize_geometry",
                "resolve_steric_collisions",
                "steric_mode",
                "steric_margin_percent",
            ):
                result[f"cdxml_{name}"] = getattr(cdxml, name)
            result.update(
                {
                    f"cdxml_minimum_{''.join(pair)}": control
                    for pair, control in cdxml.minimum_contact_distances.items()
                }
            )
            if cdxml.equivalence_controls.layout.display != "none":
                result.update(
                    zip(
                        ("cdxml_atom_a", "cdxml_atom_b"),
                        cdxml.equivalent_atoms,
                        strict=True,
                    )
                )
            if cdxml.bracket_controls.layout.display != "none":
                result.update(
                    {
                        f"cdxml_bracket_{side}": control
                        for side, control in cdxml.bracket_shifts.items()
                    }
                )
        return result

    def context():
        try:
            signature = app._make_signature()
            current = signature is not None and app._state.get("signature") == signature
            message = ""
        except ValueError as exc:
            current, message = False, str(exc)
        atoms = app._current_atoms()
        result = {
            **atoms_context(atoms),
            "cell_angstrom": atoms.cell.array.tolist() if atoms is not None else None,
            "result_current": current,
            "validation_message": message,
            "export_source_uuid": app.openbis_export.source_uuid,
            "execution": {
                "route": "native_aiida",
                "selected_code_uuid": app.remote.code.value,
                "selected_code_label": app.remote.code.label,
                "threads": app.remote.threads.value,
                "memory_mib": app.remote.memory.value,
                "walltime_s": app.remote.walltime.value,
                "loaded_result_uuid": app.remote.opened_uuid,
                "model_job_uuid": app._state.get("model_job_uuid"),
                "native_job_controls": "Review calculation / Submit once / Open result in the GUI",
            },
            "structure_imports": list(importers),
        }
        if cdxml is not None:
            content = cdxml._cdxml_content
            result["cdxml"] = {
                "uploaded": content is not None,
                "filename": getattr(cdxml, "_cdxml_filename", None),
                "sha256": hashlib.sha256(content).hexdigest()
                if content is not None
                else None,
                "choices": list(cdxml.structure_selector.options),
                "atom_pair_needs_apply": cdxml._pair_dirty,
                "message": cdxml.output_message.value,
                "preview_message": cdxml.preview_message.value,
            }
        return result

    def calculate():
        # The historical action name is retained for existing conversations.
        # Plotting saved arrays must never become a hidden local solver/job.
        app._on_plot_bands(None)
        return {"result_current": context()["result_current"],
                "calculation_run": False, "submitted": False,
                "operation": "plot_saved_bands_or_levels"}

    def export():
        # Called on the notebook thread with the shared dispatch portal.
        app.openbis_export._record_and_review()
        return {
            "source_uuid": app.openbis_export.source_uuid,
            "status": app.openbis_export.status.value,
            "published": False,
        }

    class StructureAdapter(FormAdapter):
        def load_structure(self, identifier, expected_revision):
            from aiida import orm
            from aiidalab_ai_assistant.operations import profile_name

            self._require_revision(expected_revision)
            profile_name()
            node = orm.load_node(
                int(identifier) if identifier.isdecimal() else identifier
            )
            try:
                if not isinstance(node, (orm.StructureData, orm.CifData)):
                    raise ValueError("Choose an AiiDA StructureData or CifData node.")
                atoms, source_uuid = node.get_ase().copy(), str(node.uuid)
            finally:
                del node
            self._review = None
            # Only ASE data enters the widget; the database source stays unchanged.
            app.structure_selector.input_structure = atoms
            return {
                "status": "structure_loaded",
                "source_uuid": source_uuid,
                "state": self._state(),
                "calculation_run": False,
            }

        def import_structure(self, filename, content, expected_revision):
            self._require_revision(expected_revision)
            suffix = PurePath(filename).suffix.lower()
            if (
                PurePath(filename).name != filename
                or "\\" in filename
                or suffix not in TEXT_STRUCTURE_SUFFIXES
            ):
                raise ValueError(
                    "Use a filename with one of: " + ", ".join(TEXT_STRUCTURE_SUFFIXES)
                )
            data = content.encode("utf-8")
            if not data or len(data) > 2 * 1024 * 1024:
                raise ValueError(
                    "Supply a nonempty text structure file of at most 2 MiB."
                )
            if suffix == ".cdxml":
                if cdxml is None:
                    raise ValueError("The CDXML importer is unavailable in this view.")
                from datetime import datetime, timezone

                self._review = None
                cdxml.file_upload.value = (
                    {
                        "name": filename,
                        "type": "application/xml",
                        "size": len(data),
                        "content": memoryview(data),
                        "last_modified": datetime.now(timezone.utc),
                    },
                )
                return {
                    "status": "cdxml_uploaded",
                    "state": self._state(),
                    "message": "Inspect CDXML messages and choices, then create the model.",
                    "calculation_run": False,
                }
            importer = importers.get("file")
            if importer is None:
                raise ValueError(
                    "The standard file importer is unavailable in this view."
                )
            # The same parser/cell policy as Import from computer, including CIF.
            structure = importer._read_structure(filename, data)
            if structure is None:
                raise ValueError(
                    "The file could not be imported. "
                    + importer._status_message.message
                )
            try:
                atoms = (
                    structure.get_ase() if hasattr(structure, "get_ase") else structure
                )
                atoms = atoms.copy()
            finally:
                del structure
            self._review = None
            importer.structure = atoms
            return {
                "status": "structure_loaded",
                "state": self._state(),
                "calculation_run": False,
            }

        def cdxml_action(self, action, expected_revision):
            self._require_revision(expected_revision)
            if cdxml is None or cdxml._cdxml_content is None:
                raise ValueError("Upload a CDXML file in the structure selector first.")
            self._review = None
            if action == "create_model":
                cdxml.structure = None
                cdxml._on_button_click()
                if cdxml.structure is None:
                    raise ValueError(
                        "CDXML model was not created. " + cdxml.output_message.value
                    )
            elif action == "apply_atom_pair":
                cdxml._apply_periodic_atom_pair()
            elif action == "reset_atom_pair":
                cdxml._reset_periodic_atom_pair()
            else:
                raise ValueError("Unknown CDXML action.")
            return {
                "status": "cdxml_action_returned",
                "state": self._state(),
                "calculation_run": False,
            }

        def inspect_connectivity(self, max_bonds=100):
            """Read the same hopping graph as the solver, without solving it."""
            tb = app._build_tb()
            adjacency = [set() for _ in range(tb.n)]
            shells, shown = [], []
            total = 0
            for shell, hopping in sorted(tb.t_shell.items()):
                bonds = tb.bonds_by_shell.get(shell, [])
                coordination = [0] * tb.n
                distances = []
                for i, j, translation, distance in bonds:
                    coordination[i] += 1
                    coordination[j] += 1
                    distances.append(float(distance))
                    if hopping != 0:
                        adjacency[i].add(j)
                        adjacency[j].add(i)
                    if len(shown) < max_bonds:
                        shown.append(
                            {
                                "shell": int(shell),
                                "i": int(i),
                                "j": int(j),
                                "cell_translation": [int(v) for v in translation],
                                "distance_angstrom": float(distance),
                            }
                        )
                total += len(bonds)
                shells.append(
                    {
                        "shell": int(shell),
                        "hopping_eV": float(hopping),
                        "active": hopping != 0,
                        "bonds_per_cell": len(bonds),
                        "coordination_min": min(coordination),
                        "coordination_max": max(coordination),
                        "distance_min_angstrom": min(distances) if distances else None,
                        "distance_max_angstrom": max(distances) if distances else None,
                    }
                )
            components = None
            if not tb.periodic:
                remaining = set(range(tb.n))
                components = 0
                while remaining:
                    components += 1
                    pending = [remaining.pop()]
                    while pending:
                        new = adjacency[pending.pop()] & remaining
                        remaining.difference_update(new)
                        pending.extend(new)
            return {
                "revision": self._state()["revision"],
                "carbon_sites": tb.n,
                "source_atom_indices": list(tb.c_indices),
                "index_convention": "Zero-based carbon-site i/j; source_atom_indices maps to original atoms.",
                "periodic": bool(tb.periodic),
                "shells": shells,
                "bonds": shown,
                "bond_count": total,
                "bonds_truncated": total > len(shown),
                "finite_connected_components": components,
                "calculation_run": False,
                "meaning": "Exact current TB builder connectivity. Zero hopping shells are inactive. "
                "Connectivity is not a convergence or ground-state claim.",
            }

        def register(self, registry):
            super().register(registry)
            from aiidalab_ai_assistant.structure_editor import StructureEditorTools

            self.editor_tools = StructureEditorTools(
                self, lambda: app.structure_selector.structure,
                lambda atoms: setattr(app.structure_selector, "structure", atoms),
                lambda: app.structure_selector.viewer.selection,
            )
            self.editor_tools.register(registry)
            revision = {"expected_revision": {"type": "string"}}

            def add(name, description, properties, required, handler):
                registry.add(
                    name,
                    description,
                    object_schema(properties, required),
                    lambda **args: self.dispatch(lambda: handler(**args)),
                )

            add(
                "pythtb_inspect_connectivity",
                "Inspect the current solver's carbon hopping graph, shell counts, "
                "distances, coordination and finite connected components without "
                "running bands/SCF. Use after importing geometry or changing PBC/hoppings.",
                {"max_bonds": {"type": "integer", "minimum": 1, "maximum": 500}},
                [],
                self.inspect_connectivity,
            )
            add(
                "pythtb_search_structures",
                "Search the AiiDA structure database by label/description (empty query lists newest). Returns StructureData/CifData UUIDs; does not change the form.",
                {
                    "query": {"type": "string", "maxLength": 200},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 50},
                    "offset": {"type": "integer", "minimum": 0},
                },
                [],
                search_structures,
            )
            add(
                "pythtb_load_structure",
                "Load an AiiDA StructureData/CifData UUID or local PK into the visible PythTB selector. Does not modify the source or run a calculation.",
                {**revision, "identifier": {"type": "string", "maxLength": 100}},
                ["identifier", "expected_revision"],
                self.load_structure,
            )
            if importers:
                add(
                    "pythtb_import_structure",
                    "Import supplied text file content through PythTB's existing CDXML or standard file reader (XYZ/extXYZ/CIF/PDB/MOL/SDF). CDXML still requires inspecting the selection and creating its model. No filesystem paths or SMILES.",
                    {
                        **revision,
                        "filename": {"type": "string", "maxLength": 255},
                        "content": {"type": "string", "maxLength": 2 * 1024 * 1024},
                    },
                    ["filename", "content", "expected_revision"],
                    self.import_structure,
                )
            if cdxml is not None:
                add(
                    "pythtb_cdxml_action",
                    "Use the existing CDXML Create model, Use atom pair, or automatic matching control on the current upload and settings. Inspect returned messages; no TB calculation is run.",
                    {
                        **revision,
                        "action": {
                            "enum": [
                                "create_model",
                                "apply_atom_pair",
                                "reset_atom_pair",
                            ]
                        },
                    },
                    ["action", "expected_revision"],
                    self.cdxml_action,
                )

    return StructureAdapter(
        "pythtb",
        fields,
        context=context,
        actions={"calculate_bands_or_levels": calculate,
                 "plot_saved_bands_or_levels": calculate},
        prepare_export=export,
    )


def create_panel(app):
    try:
        from aiidalab_ai_assistant.forms import panel
    except ModuleNotFoundError as exc:
        if exc.name not in {"aiidalab_ai_assistant", "aiidalab_ai_assistant.forms"}:
            raise
        import ipywidgets as ipw

        return ipw.HTML(
            "AI assistant is optional; install aiidalab-ai-assistant to enable it."
        )
    return panel(make_adapter(app))
