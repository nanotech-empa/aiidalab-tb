# Native PythTB calculations on localhost and remote computers

Choose a configured `pythtb@computer` Code in **Model & SCF → Execution**.
Localhost and remote machines use the same native AiiDA CalcJob and model
implementation. No PythonJob or inline SCF fallback is used. The native worker
must have the same numerical-source fingerprint as the app; install/register
it through the maintained EMPA setup/catalog recipe.

1. Import and store the structure; inspect the carbon-site count, cell and PBC.
   The current model supports finite carbon pz systems and one-dimensional
   periodic systems. Hydrogen atoms are displayed but are not additional pz sites.
2. Select hoppings, Hubbard U (empty for plain TB), SCF tolerance/step limit and
   the band path/k-point count. Select the Code, CPU threads, memory and walltime.
3. Click **Review calculation**, inspect the frozen model/resources, then
   **Submit once**. Any model/resource change requires a new review.
4. Use **Open / refresh result** for the returned UUID. Inspect convergence,
   actual iteration count and residual. An iteration limit is not convergence.
   Bands/levels and spin density use stored arrays, without another solve.
5. For an orbital, set its zero-based band/level and k-point indices in
   **Orbitals & spin**, then **Review orbital job**. Inspect its Code/resources
   and submit once. This separate native job reuses the saved graph and MF
   densities; it does not repeat SCF. Open its UUID, then **Plot orbital**.
   Signed amplitudes are meaningful for the finite/Γ real states supported by
   the plot; arbitrary global signs and rotations within degenerate subspaces
   are not different physical states.
6. With **Recompute identical request** off, reviewing/submitting identical
   inputs reopens the existing UUID. A fresh app page can reopen saved UUIDs
   when the numerical source matches. Changing the numerical implementation
   must not silently reinterpret old results.

One native job uses one process with the requested CPU threads. For tiny GUI
qualification use one thread, 1024 MiB and 600 s, one job at a time. Inspect
actual scheduler/native evidence rather than treating Code registration as a
successful remote calculation. Plots preserve the app's existing energy-zero
conventions; E−U/2 is a display reference, not an extra Hamiltonian term.

## Molecule: benzene

Import [benzene C6H6](fixtures/benzene.extxyz), finite PBC, hopping −2.7 eV and U empty. Its six-site ring has
levels −5.4, −2.7, −2.7, 2.7, 2.7, 5.4 eV. Compare saved localhost/remote
levels within 1e−8 eV. Plot orbital 0 and 5: they have uniform site weights
1/6; their signed amplitudes are respectively same-sign and alternating-sign,
up to a global sign. Compare nondegenerate vectors by absolute overlap, and
degenerate states by subspace/projector rather than raw vector elements.

## Ribbon: hydrogen-terminated 7-AGNR

Use the [C14H4 cell](fixtures/7-AGNR.extxyz) with seven armchair dimer lines and one-dimensional PBC.
Choose hopping −2.7 eV, U=2 eV, tolerance 1e−8, maximum 500 SCF steps and
41 points on Γ–X–Γ. Compare the exact same stored geometry and model request
on localhost and the remote Code. Check 14 electrons, convergence/residual,
spin-resolved bands and saved densities (local/remote tolerance 1e−7).
This armchair case can converge to an effectively nonmagnetic solution.
Report absolute max |n↑−n↓|: percentage-of-peak circle sizing can make tiny
numerical spin densities appear prominent and does not establish magnetism.
Request a Γ orbital from the saved MF result and confirm no repeated SCF.

Keep exact app/worker identities, Code/job UUIDs, resources, rendered GUI
screenshots and saved-array comparisons with the qualification evidence.
## Saved-model Wannier on the same Code

Open the converged periodic result and its Wannier section. Review the selected
subspace/window and localization criteria, then **Review Wannier job** and the
same **Submit once → Open / refresh result** route on localhost or Tigu. Verify
that the immutable model result/request are the reference inputs; no SCF is
repeated. Compare full reconstructed bands, convergence, coefficients/centers
and the actual downloaded ZIP. Reopen from a fresh page and test identical-request
reuse. Treat nonconvergence as an incomplete result, never a silent success.
Record the separate postprocessing engine identity as well as the base model
engine. The worker supports any one periodic cell vector: it uses a reversible
internal Cartesian frame for localization and returns centers/exports in the
original source axes. Geometry, site order and saved densities stay unchanged.
A tiny test does not establish large-system performance.
