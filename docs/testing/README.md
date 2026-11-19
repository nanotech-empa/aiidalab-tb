# Manual GUI tests

Use [the localhost test guide](localhost.md) and the [same-worker local/remote
guide](tigu.md) after the unified campaign readiness
report and user start. The operator works in the browser; maintainers audit
read-only. Unit-test history does not replace manual qualification. Record exact
source/dependency/preflight fingerprints and preserve prior evidence.

## openBIS handoff regression

Launch the canonical app notebook with the matching common exporter. Prepare
an export from a completed current result and verify that the shared review form
opens without a second app-specific picker. Preparation must not publish or
start computation. Repeat preparation and check UUID reuse. Change the model
and confirm stale results cannot be exported as the new model. For a dev-only
publish test, verify previews, source UUID, units and convergence, then download
and import the single-root archive in an isolated profile. Repeat publication
through recovery and confirm that no additional result/archive is created.
