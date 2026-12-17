# CODER IMPLEMENTATION REPORT

## Changes

- **Candidate events.** The exporter requires one candidate start, model setup, ordered Validation curve, fit completion and candidate completion. It derives the fit completion from the candidate summary and rejects extra events, including Test markers in discarded candidates.
- **Executable provenance.** Each group resolves through the training runner. The exporter compares both source receipts with the runner's independently computed inventories, including shared executables, candidate modules and declared dependencies.
- **MGOE graph identity.** Each role must match the pinned EXP088 source label, source file names and digests, ordered-row digest and graph-key digests. KuaiRand also binds the P3 row count and role projection digests. The fit and Test source maps must agree, and the fit receipt must match the matrix.
- **Validation diagnostics.** Every MGOE seed 2022 candidate requires its sidecar, three-domain coverage, two-task subgroup totals, timestamp boundaries and consistent timing. MMFI must supply the six numerator, denominator and fraction values at every Validation epoch. Denominators use the verified domain support and 21 MovieLens or 528 KuaiRand pairs.
- **Exposure, stopping and costs.** The exporter derives route rows, labels and optimizer calls from canonical Train counts and the approved batch size, recomputes patience from strict Validation maxima, and checks that the trajectory ends at the first permitted stop. It reconciles setup, training, refresh, Validation and CUDA totals with event timings and checks elapsed wall-time bounds for the fit, diagnostics and Test.
- **Foreground admission.** The launcher card must match the preceding admission sample for that GPU and trajectory. The exporter recomputes the session projection and physical fit, checks measured residency below 6,963.2 MiB, host RAM below 90%, and the reservation projection at or below 8192 MiB. It checks the configured thread count across the command, environment and backend. Power and process count are telemetry under the recorded launch policy.

## Checks

Syntax checks passed for both Python files, and 43 exporter and launcher tests passed in the pinned environment with CUDA hidden. The exporter fixtures exercise 30 official endpoints and 42 candidate fits, re-export a moved stage, and preserve the Validation decision under a synthetic change in Test direction. Focused mutations cover the six findings in the independent review. The eight foreground launches present during the read-only scalar compatibility check matched their admission samples. [Independent review](EXPORT_REVIEW.md)

## Review handoff

The MGOE diagnostic sidecar times its internal work, and the candidate timer also covers writing the sidecar. The exporter checks the internal CUDA sum and bounds each wall time by the measured phases it covers. Formal export and publication remain at independent review.
