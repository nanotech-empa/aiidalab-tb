# C104H32 tight-binding band audit — 2026-09-30

Input: `/home/jovyan/structure-pk-2124.xyz`, SHA256
`d6ad3dd5181fe696c42df6dc6175a5bf956bc1625b8722ff92c088fff261a9d6`.
136 atoms, 104 carbon orbitals. Effective PBC: T F F. Periodic length
17.312057771247 Å. User narrowed the comparison to t1 = -2.7 eV,
U = 3.24 eV, distance tolerance 0.1 Å; shell tolerance 0.12 Å and 37
full-BZ, endpoint-excluded Hubbard k points.

## Verified nearest-neighbor findings

- All 140 first-neighbor bonds are included. Bond distances range from
  1.3872551245 to 1.4746434956 Å; 32 carbon sites have degree 2 and 72 have
  degree 3. An independent ASE neighbor enumeration agrees.
- Bare onsite energies are zero. The Hubbard mean field adds U*n_opposite.
  The app had been plotting raw eigenvalues, whose half-filled bipartite
  symmetry center is U/2 = 1.62 eV.
- An independent NumPy implementation uses the full directed ASE neighbor
  list, builds Bloch matrices directly, diagonalizes each spin block separately,
  and fills equal spin populations. With the same seed, mixing, and 200
  iterations, it matches the app eigenvalues to 4.44e-14 eV and site densities
  to 1.11e-15. This validates implementation agreement for these inputs;
  it is not a quantitative comparison to the colleague's screenshot.
- At threshold 1e-8, the previous 200-iteration limit is reached without
  convergence. Independent continuation converges at iteration 263; maximum
  change in bands versus iteration 200 is 2.76e-6 eV.
- A staggered bipartite spin seed converges to a different solution with lower
  mean-field energy by about 0.00715 eV/cell and maximum band difference
  0.03999 eV. The existing app initialization is random (seed 123), despite the
  old internal name afm_random. Its behavior has not been changed.
- The requested 1e-5 occupation-change threshold converges in the real app
  widget after 42 iterations (achieved change 9.11177e-6). Maximum band
  difference versus the tighter random-seed solution is 0.000420 eV.
- The updated displayed combined-spin spectrum has E(k)+E_reverse(k) residual
  below 6.84e-14 eV. Both separately solved spin spectra in the tighter runs
  also show the symmetry and are degenerate to approximately 5e-14 eV.

## Authorized app corrections

- SCF Δn input, default 1e-5, is passed to both finite and periodic solvers.
  It means maximum per-site, per-spin occupation change **after mixing**.
- E − U/2 is the default displayed reference, with a raw-energy option.
  Bands, finite levels and printed orbital energies use the same convention.
  The Hamiltonian, self-consistency and eigenvectors are not shifted internally.
- Actual residual, threshold and iteration count are reported. Unconverged
  results are explicitly provisional. Filling, spin constraint, random seed,
  mixing and iteration limit are visible.
- App distance tolerance defaults to the user-required 0.1 Å.
- 64 regression tests pass; AiiDAlab discovery-root audits pass before/after.
  The real structure selector and app were exercised in the installed environment.

The notebook imports the Python module normally: restart its kernel and run
all cells to load these changes. Existing running widget instances retain old code.

## Artifacts

- `nearest-neighbor/updated-app-bands.png`: updated app, requested default threshold.
- `nearest-neighbor/nearest-neighbor-audit.png`: previous raw display versus
  converged centered spectra for random and staggered seeds.
- `nearest-neighbor/validation.json`: independent implementation comparisons.
- `nearest-neighbor/updated-app-validation.json`: real-widget validation.
- `reproduce_nn.py`, `independent_nn.py`, `validate_nn.py`, `widget_smoke.py`:
  diagnostic scripts. Earlier scripts/artifacts include t3 before the user
  narrowed the scope; they are not the selected nearest-neighbor comparison.

## Open scientific comparisons

No digital reference bands or colleague implementation have been supplied, so
exact reproduction of that reference has not been established. The reference
plot is labeled spin-down; the app plots both channels (degenerate here).
Magnetic initialization can matter; no global ground-state search was performed.

The existing X G X parser retraces +0.5 -> 0 -> +0.5 in reduced coordinates.
For the present real collinear model E(k)=E(-k), so this does not change the
plotted energies; the diagnostic figures explicitly use -0.5 -> 0 -> +0.5.

Before narrowing scope, the third-neighbor audit found eight candidates at
2.933–2.939 Å omitted by the min-distance-anchor tolerance of 0.1 Å; current
third shell contains 108 bonds versus 116 in the separated geometric distance
cluster. Higher-shell construction remains an open issue and was not altered.
