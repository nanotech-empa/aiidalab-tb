# Validation snapshot, 2026-09-30

This directory preserves the numerical audits, saved Wannier models, preview
figures and diagnostic scripts from development of the PythTB app. SHA256SUMS.json
records the original copied bytes. The input structure is included as
inputs/carbon-ribbon-C104H32.xyz; its SHA256 is
`d6ad3dd5181fe696c42df6dc6175a5bf956bc1625b8722ff92c088fff261a9d6`.

The scripts and historical reports retain their original absolute host paths.
To rerun elsewhere, point those paths at this directory and the included input.
The files are research diagnostics, separate from the portable tests/ suite.
Generated notebook copies, caches, installed package metadata, AiiDA database
contents and runtime credentials are not part of this snapshot.

Read README.md for the nearest-neighbor scientific audit and known limitations,
including the unresolved third-shell distance-cluster boundary. Read
wannier/README.md for localization validation. Early prototype results are
superseded as described there; their successful band interpolation alone does
not establish localization convergence.

Later checks: scf-third-hopping-check.json records convergence of the current
third-neighbor model at 411 iterations, residual 9.920742863323007e-7, threshold
1e-6, with a limit of 1000 steps. wannier/visual-controls/ contains the 75% weight
and signed-log color previews generated from the saved Wannier coefficients.
