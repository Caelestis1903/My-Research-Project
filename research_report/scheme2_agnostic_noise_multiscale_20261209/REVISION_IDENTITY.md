# CODER IMPLEMENTATION REPORT

## Replay and execution identity

- `source.runtime_differences(current, reference)` compares the device UUID, GPU model, CUDA version and Torch version from the two manifests. Each changed field provides its historical and current values. The worker uses this comparison for the per-readout `EXACT_REPLAY` and `NUMERIC_REPLAY` receipts. [Source](../../experiments/scheme2_agnostic_noise_multiscale_20261209/source.py) · [Worker](../../experiments/scheme2_agnostic_noise_multiscale_20261209/worker.py)
- `source.verified_run_closure()` checks the reviewed manifest's full path set, file contents and Python import origins. The manifest covers dispatch, worker, the normal training entry point, readouts, diagnostics, preconditioning, table generation, the imported EXP085 table implementation, and local vendor dependencies and package initializers. Preflight also checks the existing historical and RecStudio locks. [Source](../../experiments/scheme2_agnostic_noise_multiscale_20261209/source.py)
- Worker preflight verifies the closure before loading input arrays and checks the digest supplied by dispatch in `SCHEME2_RUN_CLOSURE_SHA256`. The digest enters the run manifest, epoch-row and trajectory identities, and the completion receipt. The verified source map records absolute paths in worker provenance. [Worker](../../experiments/scheme2_agnostic_noise_multiscale_20261209/worker.py)

## Freeze and independent review

From the isolated worktree, freeze the complete revision after the dispatch and table edits are in place. The repository-relative path map lives in `research_report/scheme2_agnostic_noise_multiscale_20261209/RUN_CLOSURE.json`. The command publishes a complete candidate and fails if that manifest already exists.

```bash
(
  set -eu
  report_dir=research_report/scheme2_agnostic_noise_multiscale_20261209
  candidate=$(mktemp "$report_dir/.RUN_CLOSURE.XXXXXX")
  trap 'rm -f -- "$candidate"' EXIT
  /home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -B - <<'PYTHON' > "$candidate"
import json
from experiments.scheme2_agnostic_noise_multiscale_20261209 import source

print(json.dumps({name: source.baseline.sha_file(path)
                  for name, path in source.run_closure_paths().items()}, indent=2))
PYTHON
  ln -- "$candidate" "$report_dir/RUN_CLOSURE.json"
)
```

The independent reviewer checks the manifest paths against the implementation and records the SHA-256 returned by the verifier. Compare the verifier output with the raw manifest's SHA-256. Carry the reviewed digest into the runner handoff.

```bash
/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -B -c \
  'from experiments.scheme2_agnostic_noise_multiscale_20261209.source import verified_run_closure; print(verified_run_closure())'
sha256sum research_report/scheme2_agnostic_noise_multiscale_20261209/RUN_CLOSURE.json
```

## Checks and outstanding handoff

- Syntax checks passed for the two implementation files and the fixture. Both CPU tests passed. They cover missing, valid, mismatched and incomplete manifests and cross-GPU replay with an unchanged GPU model. The replay fixture also checks rejection on identical runtime identity and outside the metric tolerance. [Fixture](../../experiments/scheme2_agnostic_noise_multiscale_20261209/test_source_identity.py)
- The orchestrator will freeze the manifest after the parallel implementation revisions. The independent reviewer will verify the final manifest and combined dispatch, worker and table integration.
