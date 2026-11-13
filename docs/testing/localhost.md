# PythTB app — local manual GUI qualification

Use the maintained `nanotech-empa/aiidalab-tb` app, not the older similarly named
MFH app. This guide tests the real browser controls and scientific outputs. It
does not authorize starting before the unified campaign's readiness report and
user start. XPS, native ab-initio calculations and remote hardware are excluded.

The maintainer supplies the exact app main commit, dependency versions and
actual import/source manifest, plus a passing installation preflight. Record
those fingerprints with every case. Relevant source/dependency changes
invalidate affected qualification; old snapshots and unit tests are historical
evidence, not a new browser PASS.

## Scope, fixtures and budgets

The app exposes **Model & SCF**, **Bands/Levels**, **Orbitals & spin** and
**Neighbors**, with a separate **Wannier post-processing** section. Its models
are finite or one-dimensional carbon pz tight binding and collinear Hubbard
mean field. These are model Hamiltonians, not ab-initio C2 molecular energies.

Use the supplied [finite dimer](fixtures/c2-finite.extxyz) and
[periodic chain](fixtures/c2-chain.extxyz), imported through the actual structure
selector's file-upload control. Each contains two carbon pz sites separated by
1.42 Å. The chain repeats along a=2.84 Å; b/c are nonperiodic. Record the actual
cell/PBC after upload and after changing **Periodic cell vectors**. No CP2K
Poisson/isolated-cell setting applies to this model app.

These two-orbital cases run inside the app process, not as AiiDA native jobs.
Use one calculation at a time. Allow at most two minutes per SCF/localization
stage, 200 Hubbard steps and 200 Wannier iterations, with an initial 1 GiB
observed-memory budget and 100 MiB export/storage allowance. No hard CPU/memory
allocation control was identified: record actual observations instead of
claiming an enforced MPI/thread budget. Do not expand to large ribbons to fill
idle time or launch terminal benchmarks. A timeout/nonconvergence is evidence,
not permission to raise the budget automatically.

Every case records inputs, control states, expected/observed results, evidence,
reopening limits and an independent maintainer check. PASS requires observation;
FAIL contradicts a criterion; BLOCKED identifies a missing prerequisite; SKIPPED
names an intentionally excluded branch. Complete DOC01 as below.

## TB00 — Entry and structure/model state (no calculation)

1. Open the actual app's `tb.ipynb` from its registered launcher. Record route,
   version/source fingerprint and all four tabs. Opening must calculate nothing.
2. Upload the finite fixture through the visible structure selector. Require two
   C sites, 1.42 Å separation, 12 Å cell and all periodic-vector toggles OFF.
3. Inspect **Hoppings t₁, t₂, … (eV)** (`t shells`) = `-2.7`. Leave **Hubbard U**
   empty. Confirm controls/units and that the finite result tab is **Levels**.
4. Upload the chain fixture. Require a=2.84 Å, two sites and a-only periodicity;
   the result tab becomes **Bands**. Switch back to finite and require the
   original model/PBC to be restored, without silently reusing the chain result.

PASS: real app, correct geometry/model labels and no calculation on opening.
Missing app/dependency/structure importer is BLOCKED, not a plotting failure.

## TB01 — Finite noninteracting levels, orbitals and neighbor inspection

1. Restore the finite fixture, t=`-2.7`, U empty, and click **Calculate & show
   levels** once (the button says **bands** for a periodic model). In **Levels**, select the displayed energy reference explicitly
   and record it. For the unshifted/midgap reference expect levels
   **−2.7,+2.7 eV**, gap **5.4 eV**, tolerance 1e-8 eV.
2. Open **Orbitals & spin**. Plot level indices 0 and 1 at the finite system.
   Each normalized eigenstate has equal weights 1/2 on both carbon sites;
   bonding/antibonding have equal/opposite relative signs. A global sign change
   is immaterial. Signed amplitude must be labelled and selectable here.
3. Change **Orbital isovalue (%)** and **Maximum circle diameter (× carbon)**.
   Check the documented distinction: weight threshold versus marker diameter.
   These controls do not renormalize the model coefficients or move level energies.
4. Open **Neighbors → Plot neighbors**. The finite first shell is the single
   1.42 Å C–C bond. Hide/show its shell and verify only the drawing changes.
   Change shell tolerance, restore it, and recheck the actual bond assignments.
5. Replot unchanged inputs and compare numbers. This app has no native-job
   submission: do not manufacture an AiiDA UUID or a duplicate-job PASS.

Independent audit: inspect the two-site Hermitian hopping matrix and normalized
vectors, energy convention and plotted identities. Native termination or image
appearance alone cannot validate them. Save actual screenshots/available GUI
exports with the report; do not claim a nonexistent figure-download control.

## TB02 — One-dimensional bands and sampling

1. Upload the chain fixture. Set a-only periodicity, t=`-2.7`, U empty,
   **Band path** (`k path`) = `G X G`, **Number of k points** = 41.
   Record the corresponding **Mean spacing Δk (Å⁻¹)** and the actual path nodes.
2. Calculate once. For reduced k along a expect
   `E±(k)=±5.4 |cos(πk)| eV`: Γ=±5.4 eV and X=0 eV (tolerance 1e-8 eV).
   Check both Γ endpoints and the X crossing, with the selected energy zero.
3. Change point count, observe the coupled mean-spacing control, then change
   spacing and inspect the rounded count. Restore 41 and verify every path node
   is included. Units are reciprocal Å, not reduced-coordinate increments.
4. At Γ inspect signed orbitals; away from Γ check how complex phases are
   represented and whether the signed real-amplitude control is restricted.
   Do not interpret arbitrary Bloch gauge phases as different physical states.
5. Draft-only: inspect nonpositive/unknown path settings and unsupported
   dimensionality handling. Invalid or unsupported requests must be explicit;
   never call a two-dimensional model qualified from this one-dimensional case.

PASS requires exact endpoints/dispersion, coherent sampling controls and honest
phase/dimensionality labels. A visually smooth line without these checks fails.

## TB03 — Hubbard SCF and nonconvergence reporting

1. Use the finite fixture, t=`-2.7`, U=`8`, **Occupation threshold Δn** = 1e-6,
   **Maximum SCF steps** = 200. Inspect **Occupations and solver conventions**.
   Record the app's initialization/filling and particle-hole/energy conventions.
2. Calculate once. Require the progress/result to state whether the actual
   maximum mixed site/spin occupation change meets the threshold. Check two
   electrons total, one electron per site for the symmetric solution, equal and
   opposite site magnetizations, and zero total spin polarization.
3. For the converged antiferromagnetic two-site mean-field branch, compare
   `|n↑−n↓| = sqrt(1−(2|t|/U)^2)` per site. Global spin reversal is equivalent.
   If the app finds another stationary branch, report its initialization and
   stability separately rather than forcing the expected branch by relabelling.
   Do not equate this approximation with the exact interacting Hubbard spectrum.
4. Plot **Spin density** and Up/Down/Both bands. Require explicit collinear spin
   identities. Change spin-isovalue/marker size and verify occupations/energies
   stay unchanged. Inspect actual SCF iteration count and finite residual.
5. Separate bounded control: set **Maximum SCF steps = 1** with the same finite
   nontrivial U and recompute once. Require explicit nonconvergence or refusal;
   an unconverged density must not be labelled scientifically converged. Restore
   the valid settings afterward. Do not count a cached old solution as this test.

PASS is split into SCF/control functionality and the actual stationary-branch
scientific checks. Record unsupported diagnostics as unvalidated, not zero.

## TB04 — Wannier localization, model validation and ZIP

1. Return to the periodic U-empty chain, 41-point `G X G` bands. Open
   **Wannier post-processing** only after bands exist.
2. Set **Orbitals / spin = 2**, **W min/max = −6,+6 eV**, **Wannier k mesh = 11**,
   **Max iterations = 200**, spread threshold 1e-8, gradient threshold 1e-2,
   step size 1. Keep disentanglement/frozen window OFF. Verify that the selected
   complete two-band subspace exists throughout the full BZ mesh.
3. Click **Find Wannier orbitals** once. Inspect actual spread AND gradient
   convergence, iterations/logs, centers, coefficients and hopping matrices.
   Accurate band reconstruction alone does not establish localization convergence.
4. In **Band validation**, compare the original and full Wannier bands at the
   same k points: proposed maximum error 1e-8 eV for this complete subspace.
   Record the actual criterion before inspecting results.
5. In **Simplified model/Hoppings**, compare cutoff 0 and an intentionally large
   cutoff. Onsite terms and Hermitian R/−R partners must be handled consistently;
   the simplified-band error can increase and must be reported. This cutoff is
   not a plotting-only threshold and must not alter the full exported model.
6. Inspect Wannier orbitals and **Overlay orbital on structure**, **Show ± cells**,
   orbital-isovalue/diameter and **Log hopping colors**. The threshold uses the
   global peak over computed cells before clipping the display. No coefficient
   renormalization is implied. Log colors do not change hopping values.
   Collinear Wannier-orbital panels add vertical display space so titles, axes
   and phase bars remain readable. Physical coordinates, equal axis scale and
   coefficients are unchanged.
7. Download the actual model ZIP. Independently audit its settings, carbon
   mapping, centers, coefficients, full/simplified H_R, logs and validation.
   Require `H(−R)=H(R)†`, finite matrices and reproduction of the stored bands.
   Do not double-count the explicitly stored Hermitian partners. No effective
   interaction U has been derived; do not add atomic U again to the mean field.
8. Change U/t/PBC/energy reference or the Wannier window. Old results/download
   feedback must be cleared or clearly stale until recomputed. Try an empty
   window/too many requested orbitals only as a bounded GUI rejection control.

The periodic Hubbard-spin Wannier branch is a separate optional extension of
TB03/TB04, not covered by the nonmagnetic ZIP. Varying-membership disentanglement
and two-dimensional Wannier models remain unsupported/unvalidated unless a
reviewed new version explicitly supplies them.

## TB05 — Reopening and honest persistence limits

The current app does not expose AiiDA Save/Search/reload of a TB calculation.
Do not mark durable AiiDA-result reopening PASS. Preserve the fixture, complete
control values, observed source fingerprint and model ZIP. In a fresh app,
reimport the same fixture and reconstruct the small model through the GUI,
comparing levels/bands with the saved report. Label this reproducibility, not
reopening a stored calculation. Independent ZIP readback is export validation;
claim GUI ZIP reimport only if a real control is present and tested.

After every completed case, record the result and how to reproduce/reopen the
available evidence, then close its Chrome AiiDAlab tabs. Keep active/unfinished
and pending user-review tabs; preserve unrelated tabs and drafts. Closing tabs
must not cancel jobs or shut down shared kernels/services.

## DOC01 — Help and assistant sources

Review explanations for model PBC, hopping signs, filling/spin, SCF Δn, k-path
sampling, isovalue/size, Wannier window/convergence and simplified versus full
Hamiltonians. Record misleading/missing help and prepare focused app-owned
corrections after verified-base testing. Keep scientific limitations visible.
Identify whether AiiDAlab/in-app chat actually retrieves the app's maintained
guidance; source documentation alone does not prove chatbot integration. Keep
PythTB/authorship citations and the distinction between model and ab-initio
physics. Report PASS/FAIL/BLOCKED per observed branch, with exact environment,
inputs, results, exports, limitations and independent audit evidence.
