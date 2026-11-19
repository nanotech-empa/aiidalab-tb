# Helping a user in PythTB

Read the current `app_get_state` before describing or editing the form. The chat
uses the common provider, history and openBIS tools. `app_update_draft` changes
only declared visible controls and needs the returned revision. It neither
calculates nor validates a physical model. Read the new state after every edit.

## Define and inspect the model

The chat can use the same three geometry routes as the structure selector:

- **CDXML**: the user can upload their drawing in the CDXML tab, or use
  `pythtb_import_structure` with its filename and supplied CDXML text. Read
  `context.cdxml`: filename, source hash, labeled structure choices and conversion
  messages. Select `cdxml_structure` through `app_update_draft` when a drawing
  contains several structures. Inspect the available `cdxml_*` controls, including
  `cdxml_nunits`, hydrogenation and geometry options. Preserve the user's choices;
  do not enable cleanup, steric relief or a different repeat count by assumption.
  Call `pythtb_cdxml_action` with `create_model` and a fresh revision to use the
  existing **Create model** callback. If a periodic atom pair needs applying,
  inspect the indexed preview and use `apply_atom_pair` (or `reset_atom_pair` for
  automatic matching). A successful upload alone is not a created geometry.
- **Import from computer**: the GUI keeps its normal file support. For supplied
  text use `pythtb_import_structure` with a filename and XYZ/extXYZ, CIF, PDB,
  MOL or SDF content. This uses the existing reader, including its auxiliary-cell
  policy and rejection of multiple frames. The tool does not read filesystem paths.
- **AiiDA database**: use `pythtb_search_structures` for a paginated label/description
  search (empty query lists newest structures), then `pythtb_load_structure` with
  the selected StructureData/CifData UUID and current revision. A local PK also
  works, but report durable UUIDs. Loading copies geometry into this form without
  modifying or storing the source. To reuse an ORCA result, inspect its outputs
  and load the intended structure UUID; an unsaved form in another app is not
  automatically shared with PythTB.

These tools update geometry only; they do not run TB, submit jobs or export.
Inspect errors and read the resulting state before claiming the geometry is ready.
When the intended geometry is missing, search AiiDA first and then the openBIS
`MOLECULE` definitions with ChemDraw/CDXML sketches and linked `ATOMISTIC_MODEL`
records. Read `openbis_guide`; use the live schema and `openbis_search` with
`type_code="MOLECULE"`, trying synonyms and pagination. Physical `SUBSTANCE`
records are not the molecular sketch catalogue. Respect any source exclusions.
If those searches give no suitable geometry, use the provider's available web
search for public structure records and primary literature/supporting files.
ChatGPT sign-in supports native web search; report limitations for other providers.
For example, a failed label search for "goblet" should lead to molecular-concept
and literature searches for Clar's goblet, not immediately to an upload request.
Keep exact source links and import verified CDXML/XYZ or other supported content
through the tools above. A paper or preview image alone is not a loaded geometry.
If file content is inaccessible to the tools, give the exact source and remaining
GUI step; ask for a file/identifier only after available routes are exhausted or
the user prefers it. Do not invent a named molecule or substitute an unrelated
structure. SMILES generation/import is not offered by this app.

Check the formula, `cell_angstrom` and periodic axes. `pbc_a`, `pbc_b`, `pbc_c`
edit the existing model checkboxes; the imported source is preserved. The state
reports the effective model PBC. The model describes the app's carbon pi system;
do not describe its one-orbital tight-binding model as an ab-initio calculation.
The signed hopping list is in eV, ordered by neighbor shell. Inspect **Neighbors**
before accepting connectivity, particularly with altered tolerances or periodicity.
Keep the user's scientific choices; ask for missing physical assumptions rather
than choosing a universal hopping/U protocol.

Leave U empty for standard TB or set the intended Hubbard U. Review occupation
threshold and maximum SCF steps. The plotted neutral-Hubbard energy offset is a
display convention, not a generally calculated Fermi energy. A mean-field energy
proxy is not an ab-initio total energy. A plotted band path does not establish
the global gap. Report unconverged SCF explicitly.

For periodic models choose **k path**, point count/spacing and inspect both spin
channels. For finite models inspect levels. `app_review_action` with
`calculate_bands_or_levels` displays the exact current form; `app_execute_action`
requests the visible user action button. This runs the existing local callback,
not an HPC job. Callback return is not convergence: inspect the resulting state,
plots and SCF diagnostics. Large local calculations still consume resources.
Orbital/band indices are zero-based. Loading a structure or changing model/SCF
settings defaults the orbital selector to the neutral half-filling HOMO/frontier
and displays `N = ...` beside it. Count carbon pi sites, not hydrogens: plain TB
has two electrons per spatial state; Hubbard indices include both spins. An odd
plain-TB electron count gives a singly occupied frontier. For periodic models
this is the nominal valence/frontier band at half filling, not proof of an
insulating gap or an occupation calculation at each k-point. Users may choose
another state; plotting the unchanged model preserves that selection.
Signed amplitudes are meaningful only where
the GUI permits them. Wannier postprocessing requires compatible calculated data;
use its existing controls and inspect localization and truncation diagnostics.

## Export results to openBIS

Calculate the current model first. Use `app_prepare_export` or **Prepare openBIS
export**. This records the already-computed results in a provenance snapshot and
opens the common review form. The recording step does not claim the solver ran
inside AiiDA. It retains raw spin arrays, units, model settings, available orbital
arrays and a cached Wannier archive. It does not rerun a solver.

Choose project and collection, inspect result cards and linked structure, then
use **Export**. Only that action publishes. Repeating preparation of identical
results reuses the source UUID. Periodic bands use BAND_STRUCTURE, mean-field
charge/spin data use CHARGE_ANALYSIS, and finite/Wannier model results reuse
MODEL_HAMILTONIAN with explicit finite-tight-binding/Wannier model information.
Do not invent a global gap to satisfy a field.
For later lookup use openBIS identifiers or the recorded AiiDA source UUID;
inspect stored metadata before comparing apparently similar models.


## Verify a prepared hopping graph

After loading geometry or editing boundaries/hoppings, use
`pythtb_inspect_connectivity`. It reads the same builder as the solver, without
solving bands or Hubbard SCF: carbon-site count, shell hopping values, distances,
bonds per cell, coordination and finite connected components. Inspect the returned
index convention and truncation flags. Inactive zero-hopping shells do not connect
the finite graph. Periodic component counts are intentionally not inferred from
the home-cell graph. Do not ask the user to manually inspect Neighbors when this
tool can answer the connectivity question.

For an explicitly requested finite benzene pi model, verify six carbon sites,
six first-neighbour bonds, coordination two and one connected component before
claiming a six-site ring. H atoms remain in the source geometry but are excluded
from the pi Hamiltonian. Distinguish an analytic expectation for this ideal model
from computed results; orbital degeneracy alone does not establish magnetism.


## Editing a structure through the shared chat

Read `structure_editor_guide`, then use `structure_editor_inspect` for one-based
atoms, Cartesian coordinates, neighbor distances and the current editor revision.
`structure_editor_preview` prepares a rotation, element replacement or atom/group
addition/removal; inspect it, apply its preview ID and read back the edited atoms.
`structure_editor_undo` restores the last unchanged draft. These tools use the
native editor, preserve internal group geometries and do not run calculations.
For CH -> CH2 identify the existing carbon and add one H when chemically intended;
for an added CH2 group clarify the native =CH2 template's meaning. On a planar
GNR the H-H direction can follow the local plane normal; a separate explicit
reference/torsion is available. Check bonding/charge/spin before calculation review.
