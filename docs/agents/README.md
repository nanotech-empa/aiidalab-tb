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
channels. For finite models inspect levels. Calculations now use the same native
AiiDA worker through `pythtb@computer`, where the computer can be localhost or a
configured remote host such as Tigu. The chat context's `execution` reports the
selected Code/resources, loaded result UUID and original model-job UUID. A Code
registration is not proof that a scientific job has completed.

Use the actual GUI **Review calculation → Submit once → Open / refresh result**
for a new model/SCF. Changed inputs/resources invalidate review. The registered
`plot_saved_bands_or_levels` action only plots saved results; the historical
`calculate_bands_or_levels` alias has the SAME plot-only meaning and submits
nothing. Never claim an HPC submission from that callback. If no saved result
matches the draft, ask the user to review/submit through the existing GUI; do not
invent an unregistered submission tool or fall back to notebook SCF. Inspect the
actual saved convergence/iteration/residual rather than equating completion with
convergence. Respect the agreed native-resource budget and one-job-at-a-time rule.

For a requested orbital use **Review orbital job**, inspect the chosen Code and
resources, **Submit once**, then **Open / refresh result** and **Plot orbital**.
This native stage references the saved graph/MF densities and does not repeat SCF.
Recompute off reopens identical stored requests. Reopen result UUIDs in a fresh
page to inspect the same stored model rather than recalculating.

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

Open the saved result matching the current model first. Use `app_prepare_export`
or **Prepare openBIS export**. For native PythTB jobs this opens the common review
on the ORIGINAL model CalcJob UUID, including orbital and Wannier jobs with exact stored
reference-result/request links. It does not create a replacement local snapshot,
rerun SCF, evaluate orbitals or fetch files from remote scratch.

Review the original model and related orbital/Wannier UUIDs, Code/computer and worker
fingerprint, effective geometry/PBC, raw energies, spin channels and convergence.
The model's effective periodicity can differ from its original input structure:
retain both identities rather than silently rewriting the source. Unknown software
versions or global gaps must not be inferred from the notebook environment or a
sampled path. Orbital site coefficients are not volumetric cubes.

Choose project and collection and inspect the existing common result cards and
previews. Only **Export** publishes. Native periodic bands use BAND_STRUCTURE,
MFH charge/spin uses CHARGE_ANALYSIS, finite levels and separately stored orbital
jobs use MODEL_HAMILTONIAN. Each main CalcJob retains its own single-root archive
and scalar WFMS_UUID; repeating preparation reuses the original scientific UUIDs.
The matching openBIS adapter is required; an unavailable connection is not a
successful export, and preparation must never be described as publication.

Wannier follows the same native Code route: open the saved periodic model,
choose its window/localization controls, click **Review Wannier job**, then
**Submit once** and **Open / refresh result**. This reuses the saved mean field;
no SCF is repeated. Inspect localization convergence, full/simplified band
validation and the downloaded ZIP. Changing the hopping cutoff changes the
reduced model and requires a newly reviewed native postprocessing request.
The exporter keeps the selected original Wannier job UUID and its exact parent
inputs, worker identity, settings and diagnostics. It does not describe this as
a notebook-local snapshot. Earlier recorded local snapshots remain readable.
For lookup use exact source UUIDs/openBIS identifiers.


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
