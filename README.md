# AiiDAlab PythTB tight-binding

Small AiiDAlab app for building pi-only tight-binding models from uploaded or selected structures with PythTB.

The app keeps carbon atoms, identifies neighbor shells, plots finite-system levels or 1D band structures, and can run a simple collinear mean-field Hubbard calculation.

The main controls are grouped by task:

- **Model & SCF:** signed hoppings, U, periodicity, neighbor detection, Hubbard
  convergence and shared k-point sampling. **Calculate & show bands** runs the
  current model and opens the band tab. Neighbor tolerances and detailed solver
  conventions are available in expandable sections.
- **Bands / Levels:** energy limits, energy reference, spin channels and figure
  dimensions. Compact width and height inputs sit beside **Plot bands**.
- **Orbitals & spin:** band/k-point selection, signed amplitude, isovalues and
  the shared circle-size control, next to a separate real-space plot.
- **Neighbors:** shell-visibility checkboxes and the neighbor plot together.
  These controls apply only to the original model's geometric shells.

Switching tabs does not run a calculation. Band and real-space outputs are
retained separately; changing the model or SCF settings clears stale results.
Wannier post-processing stays below these tabs and becomes available after
bands have been calculated. Fields use aligned labels and responsive grids.


Use the **Periodic cell vectors** checkboxes in **Model & SCF** to choose periodicity along cell vectors
**a**, **b**, and **c**. They default to the PBC flags of each uploaded or selected
geometry. For a ribbon periodic only along the first cell vector, keep **a**
checked and uncheck **b** and **c** (`T F F`). Uncheck all three for a finite
molecule. These settings apply to the tight-binding model; the imported structure
is preserved. Changing periodicity clears previous results and updates the band
and orbital controls. Band paths for 2D and 3D systems are not yet supported.

The **Band / level plot** settings control the energy window in eV (default:
**-4 to +4 eV**) and figure width and height in inches (default: **2 wide by
6 tall**). Click **Plot bands** or **Plot levels** after editing them to redraw
with the new settings. These display settings reuse the existing model solution.

For 1D structures, **Δk (Å⁻¹)** controls reciprocal-space sampling, with a
default of **0.01 Å⁻¹**. Smaller spacing gives more points. For periodic
cell-vector length `L` in Å, the Brillouin-zone length is `2π / L` in Å⁻¹.
The Γ–X–Γ path spans one BZ; Γ–X spans half. Including endpoints, the
conversion is `n kpts = round(path length / spacing) + 1`. Editing the count
updates `spacing = path length / (n kpts - 1)`.

For a **17 Å** repeat, the BZ length is **0.369599 Å⁻¹**: the default gives
**38 points along Γ–X–Γ**, while manually choosing **41 points** sets the
spacing to approximately **0.009240 Å⁻¹**. Longer real-space cells use fewer
points at the same spacing. New geometries, periodic directions, and paths
recalculate the count from the current spacing. Counts are limited to 5000 and
must include every path node. The spacing remains the requested target when
integer rounding is needed; the actual mean spacing is shown below the controls.
Segments include their high-symmetry nodes, so individual step lengths may
differ slightly from that mean when intervals cannot be divided equally.
The plotted path contains exactly the displayed number of points. This count
also controls the periodic Hubbard integration mesh, as before; that mesh spans
the full BZ without a repeated endpoint, independently of the selected plot path.

The compact **Δk** field displays four decimal places (for example, `0.0091`)
while retaining the full numerical value internally, so formatting does not
change a manually selected point count.

Click **Plot neighbors** for a separate schematic of the model's carbon atoms
and neighbor bonds: **1st red, 2nd blue, 3rd green**. The number of shells follows
the number of entered hoppings; zero hopping values still show their geometric
shell, marked **off**. The plot uses the exact bond lists used by the solver,
including periodic images in grey and both sides of boundary-crossing bonds.
The table reports shell distances, actual bond-distance ranges, unique bonds
per cell and minimum/maximum coordination per carbon. The view is a Cartesian
2D projection; distances in the table are the full 3D distances. Plotting neighbors
does not run the band or Hubbard solver and does not replace an existing band
plot. Geometry, PBC, hopping and tolerance changes clear the old diagnostic.

The **Show neighbor shells** checkboxes select any combination of the entered
shells. All start checked; uncheck all for atoms only. After **Plot neighbors**,
checkbox changes redraw immediately using the existing bond list. Hidden shells
and their unused periodic-image atoms are omitted from the picture and legend;
the view limits stay fixed to make comparisons easy. The table continues to list
all model shells. Selections affect only the diagnostic display.

Before Wannierization, **Orbital isovalue (%)** and **Spin isovalue (%)**
(default **25%**) are thresholds relative to the peak atomic weight: keep sites
with |c|² ≥ 0.25 × max(|c|²) for orbitals or |n_up − n_down| ≥ 0.25 × its maximum
for spin density. The signed red/blue spin colors are preserved. Zero percent
shows all nonzero sites; 100% shows only the peak and any equal-weight sites.
These percentages are **not cumulative weight targets**. Titles separately
report the actual fraction of total weight visible. For spinful orbital plots,
each component uses its own peak; zero components are shown explicitly.

**Maximum circle diameter (× carbon)** controls the largest filled-circle diameter
relative to a grey carbon marker, independently of the isovalue. The default
**2** means twice the carbon diameter (four times its area). Circle area
remains proportional to atomic weight. This control is synchronized between the
main section and Wannier post-processing and applies to spin density, original
orbitals, Wannier orbitals and their structure overlays. Grey geometry markers
and Wannier-center markers keep their own sizes. Both isovalue and diameter
changes redraw cached results without rerunning SCF or localization.

The **Occupation threshold Δn** input controls Hubbard self-consistency (default **1e-5**).
Convergence requires the largest change in any site's spin-resolved occupation
**after mixing** to be below this threshold. It is dimensionless, not an energy
tolerance. Both finite and periodic solvers receive this setting; changing it
invalidates the cached solution. Results report the achieved change, requested
threshold and iteration count. A stopped, unconverged calculation is prominently
marked provisional. **Maximum SCF steps**, beside the threshold, controls the
iteration limit (default **200**); increase it when the threshold is not reached.
Changing either control clears the cached Hubbard and Wannier results. Click
**Plot bands** to rerun self-consistency before Wannierization. Lower thresholds
are stricter and may require more iterations. Mixing remains 0.3. These Hubbard
controls are separate from the localization controls in Wannier post-processing.

The SCF progress bar updates after the first iteration, at each 10% milestone,
and when the solver finishes. It shows steps used out of the maximum and the
latest maximum Δn alongside the target. Percentage measures the iteration
budget used, not proximity to convergence: an early-converged run turns green
at its actual percentage. Exhausting the limit without convergence is marked
in yellow. The same status appears in Bands and Orbitals & spin; cached plots
do not rerun SCF, and changing model settings clears the old status.

**Energy reference** defaults to **E − U/2 (neutral Hubbard)** when U is entered;
for U = 3.24 eV the displayed energies are shifted down by 1.62 eV. The raw
Hamiltonian uses onsite terms `U*n_down` and `U*n_up`. This display shift applies
to bands, finite levels and printed orbital energies; it does not change the
Hamiltonian, occupations, self-consistency or eigenvectors. Select **Raw energy**
to display the unshifted eigenvalues. Without U, no offset is applied. This is an
explicit Hubbard reference, **not a computed Fermi level for arbitrary hoppings**.

Model conventions: one orbital per carbon, one electron per carbon at half
filling, signed hoppings passed directly to PythTB, zero bare onsite energies,
and no distance-dependent hopping rescaling. Periodic Hubbard calculations fix
equal total spin populations; finite calculations fill the lowest states across
both spins. Both spin channels are plotted. Initial moments are random with
seed 123 (the historical internal name `afm_random` does not mean a staggered
sublattice initialization). Different initial moments can yield different
self-consistent magnetic solutions; convergence alone does not establish the
ground state. These Hubbard settings are listed in **Occupations and solver conventions**.

The app's **Bond tolerance (Å)** in **Neighbor detection** defaults to **0.1 Å**, which includes all 140 first-neighbor
bonds in the C104H32 geometry used for the band audit. Shell membership is still
selected by distance from each detected shell's minimum distance; inspect the
neighbor diagnostic for other geometries, particularly distorted higher shells.

## Wannier post-processing

After plotting a current **1D** band calculation, open **Wannier post-processing**.
The panel reuses that calculation; it does not rerun SCF. Defaults are **four
orbitals per spin**, an energy window of **−0.5 to +0.5 eV in the selected display
reference**, and an independent **61-point uniform full-BZ mesh** without repeated
endpoints. The uploaded C104H32 nearest-neighbor example has four isolated bands
per spin in this window. A converged Hubbard result is required.

The app uses PythTB's `Wannier.project` and `Wannier.maxloc` directly. Atomic
trial orbitals are selected with SciPy pivoted QR and checked for rank throughout
the mesh. No localization algorithm is reimplemented. The only Hamiltonian
conversion is projection into PythTB's Wannier gauge followed by a NumPy Fourier
transform; the resulting onsite and hopping matrices are built into a new
PythTB `TBModel`. Validation compares it against the original model on a separate
k grid, and checks orthonormality, normalization, and Hermiticity. Localization
status comes from PythTB's convergence report; unconverged orbitals are marked
provisional. The spread threshold is independent of the Hubbard SCF threshold. Defaults
are 20000 localization iterations, spread-change threshold 1e-8 Å², PythTB
un-normalized gradient threshold 1e-2, and step size 1.0. Both criteria must
pass. The gradient threshold is explicit: the native gradient for this long
unit cell plateaus around 1.6e-3 even after the spread stops changing at about
1e-11 Å² per step. Stricter settings can therefore leave a result provisional;
accurate band reconstruction alone is not treated as proof of convergence.

- **Simplified model:** black dots are home-cell Wannier centers, grey dots are
  translated centers. Links connect retained hoppings. Color shows signed t
  when real, or |t| when complex. Onsite terms are listed in the hopping table.
- **Overlay orbital on structure**, inside **Simplified model**: show the chosen
  Wannier orbital over the original carbon structure. The **Orbital** dropdown
  is enabled when the overlay is on. The separate **Wannier orbitals** tab has
  its own **Show orbitals** selector for all orbitals or one selected orbital. Circle area represents atomic-basis weight and
  color represents phase in the same gauge as the hopping matrices and export. These are coefficients in the atomic
  pz basis, not reconstructed DFT radial wavefunctions.
- **Orbital isovalue (%)** (default **25%**): display atomic |c|² at or above
  the requested percentage of the global peak. The peak uses all computed
  cells before clipping to **Show ± cells**; titles report the actual visible
  weight and selected weight outside the view. Applies to the orbital plots
  and the overlay. **Max circle size (× C)** separately controls marker
  size, shared with the original orbital and spin-density plots. Coefficients
  are not renormalized or truncated in the model or download.
- **Log hopping colors**, inside **Simplified model**: optional logarithmic
  coloring. Real hoppings use a symmetric signed log scale (blue negative,
  red positive), linear below the smallest displayed nonzero |t| (with a floor
  of 1e-12 times the maximum). Complex hoppings use log |t|. The colorbar retains
  eV units. This changes colors only, independently of the Hamiltonian cutoff.
- **Keep |t| ≥:** remove weaker hopping terms from the simplified Hamiltonian.
  Onsite energies are always preserved and Hermitian partners are removed
  together. This does not rerun localization or SCF. The plot compares original,
  full Wannier and simplified bands and reports the maximum band errors.
- **Show ± cells:** restrict the schematic display, not the retained Hamiltonian.
- **Show spin / Compare both spins in bands:** inspect spin-up and spin-down
  independently or compare both band structures. Each spin channel has its own
  Wannier orbitals and hoppings. The main band plot also has **Spin channels:
  Up / Down / Both**, obtained by diagonalizing the collinear spin blocks rather
  than assigning alternating or degenerate eigenstates to spins.
- **Download:** ZIP with full and simplified hopping matrices, Wannier
  coefficients, centers, carbon mapping, model settings, validation and PythTB
  localization logs. `H_R` contains both R and −R; do not double-count their
  Hermitian partners when importing it elsewhere.

The Hubbard mean-field potential is included in these spin-dependent one-body
Hamiltonians. **No effective interaction U has been derived, and the atomic pz
U must not be added again.** Building an interacting reduced Hubbard model
requires projecting the interaction into a chosen Wannier basis and handling
inter-orbital terms and double counting separately.

For an isolated group, the window must select the same N bands throughout the
BZ. Optional disentanglement uses PythTB's existing public band-index API when
the outer and frozen windows select fixed band memberships. If the frozen
window already specifies all N states, ordinary projection/localization is
sufficient. PythTB 2.0.2's varying-membership 1D energy-window path has a
reproduced dimensionality error; such requests are rejected explicitly. The
four-band example does not need disentanglement. No PythTB code or dependency
versions were changed.

## Saved validation snapshot

The [2026-09-30 validation snapshot](validation/2026-09-30/SNAPSHOT.md) contains
the reference structure, numerical checks, saved reduced models, preview figures
and historical diagnostic scripts. The copied artifacts have SHA256 checksums;
the snapshot notes which earlier results are superseded and the remaining
scientific limitations. The portable regression suite is in `tests/`.

## Manual GUI qualification

See [the local manual suite](docs/testing/localhost.md) for small finite/1D,
Hubbard, neighbor, Wannier and export cases, including current persistence limits.

## Software attribution and scientific acknowledgements

Please credit [aiidalab-tb](https://github.com/nanotech-empa/aiidalab-tb) and its
[contributors](https://github.com/nanotech-empa/aiidalab-tb/graphs/contributors),
and identify the release or immutable commit used. Existing author,
contributor and funding acknowledgements remain authoritative.

Package metadata declares MIT, but this revision has no top-level licence
file. Confirm the applicable notices with the maintainers before copying
or distributing code; this citation guidance does not supply a licence.

For research using AiiDAlab, acknowledge its team and cite
[both platform papers](https://github.com/nanotech-empa/.github/blob/main/CITATION_GUIDANCE.md#aiidalab). When AiiDA workflows or
provenance also helped the research, follow the [AiiDA citation guidance](https://github.com/nanotech-empa/.github/blob/main/CITATION_GUIDANCE.md#aiida).

Credit [PythTB](https://github.com/pythtb/pythtb) and its contributors for the underlying tight-binding and Wannier implementations, together with the methods used. Preserve the distinction between this app and its numerical dependencies.

The [shared credit guide](https://github.com/nanotech-empa/.github/blob/main/CITATION_GUIDANCE.md) keeps software attribution, licence
compliance and scientific citation requests separate. Scientific citation
requests are not additional MIT licence conditions.

## Export to openBIS

Use **Prepare openBIS export** after solving the current model (or, in the
AiiDA results viewer, loading its completed result). This opens the common
openBIS review form for collection, concepts, previews and provenance; only its
explicit export action publishes. Install the companion aiidalab-openbis
version with model-result support and configure the ELN connection first.

Local solutions are recorded as immutable AiiDA snapshots of existing results;
the recording does not claim to execute the solver. Identical results reuse
their UUID. Arrays, diagnostics and units are preserved, while external
checkpoint directories remain references. No missing orbitals, checkpoints or
scientific results are computed or retrieved during export.

See the [shared result mappings](https://github.com/nanotech-empa/aiidalab-openbis/blob/master/docs/simulation_object_types.md#stored-model-and-additional-orca-results).
