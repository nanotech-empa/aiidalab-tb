# Four-orbital Wannier app validation — 2026-09-30

The deployed local app now provides Wannier post-processing after a current 1D
band result is available. It uses PythTB 2.0.2's own projection/localization
routines. GitHub's latest release was verified to be v2.0.2. No dependency
versions or PythTB internals were changed. SciPy's QR is already supplied by the
app's required ASE dependency.

## User-selected example

- `/home/jovyan/structure-pk-2124.xyz`; 104 C orbitals, PBC T F F.
- t1 = -2.7 eV, U = 3.24 eV, bond tolerance = 0.1 Å.
- Existing Hubbard solution: 42 iterations at occupation-change threshold 1e-5.
- Four Wannier orbitals per spin in the displayed E−U/2 window [-0.5, 0.5] eV.
- 61 independent full-BZ points for Wannierization; no repeated endpoint.
- Native localization controls: max 20000 iterations, spread-change threshold
  1e-8 Å², gradient threshold 1e-2, step size 1.0. Both spin channels meet these
  criteria. All controls are explicit in the panel.

The four-band group is isolated. PythTB supplies the Wannier states. The app
Fourier-transforms the Hamiltonian projected into that gauge, then uses a new
PythTB TBModel for the reduced-model bands. The four-band spectra agree with the
original at 202 independent k points to within 1.71e-13 eV for both spins.
The full matrices preserve all terms. The simplification cutoff removes weak
hoppings in Hermitian pairs, always preserving onsite terms. At cutoff 0.03 eV,
the maximum band difference is approximately 0.01250 eV. Cutoff changes were
explicitly tested not to call the parent's SCF solver or rebuild its solution.

Views include spin up/down/both band selection, a Wannier-center diagram colored
by t (or magnitude for complex hoppings), an optional atomic-structure orbital
overlay, four orbital-weight plots, and hopping tables. Phases use the exported
Wannier gauge. A display-cell limit affects only the sketch. ZIP export includes
both full/simplified H_R matrices, orbital coefficients, carbon mapping, centers,
source settings and validation data. No effective interaction U is computed;
these Hamiltonians already contain the parent's frozen Hubbard mean field.

## Convergence and library limits

The initial 1000-iteration localization test did not meet the stopping criteria;
those earlier prototype results are superseded by app-validation.json and
wannier-model.zip. Accurate band reproduction alone was never used as the
localization convergence flag. The exposed un-normalized gradient threshold is
1e-2: stricter thresholds can stall, with spread changes around 1e-11 Å² and
raw gradient around 1.6e-3 at 61 k points. Tests at 31/61/101 points and step
sizes 0.5/1.0 are recorded in convergence*.log. No global-minimum claim is made.

Optional disentanglement uses the public band-index API for windows with fixed
membership. Fully frozen N-band subspaces need only projection/localization.
The native varying-membership energy-window path has a reproduced 1D indexing
error and is rejected explicitly. The requested isolated four-band case is
unaffected.

## Validation and artifacts

- 76 pytest tests pass, including analytical SSH reconstruction, cutoff atomic
  limit, exports, spin-block selection, stale-state invalidation, and refusal to
  Wannierize an unconverged Hubbard result.
- App-root audits passed before/after tests. The last audit printed PASS and
  returned 0 but also emitted an unrelated AiiDAlab background registry-cache
  deserialization EOFError; no cache or unrelated app files were modified.
- app_smoke.py exercises the actual structure selector and app in the installed
  environment. It saves app-validation.json and app-figure-*.png.
- app-figure-03.png: center/hopping diagram at the initial cutoff.
- app-figure-07.png: simplified-center diagram with orbital overlay at 0.03 eV.
- app-figure-09.png: both-spin original/full/simplified band comparison.
- wannier-model.zip: validated four-orbital models and orbitals at 0.03 eV.

Restart the notebook kernel and run all cells to load the new code; existing
widget instances do not automatically acquire the panel.
