# CODER IMPLEMENTATION REPORT

## Corrections

- Stage 2 audits the complete Stage 1 panel and reruns the existing gate with the current routing configuration. It requires a fresh `ADVANCE` and agreement with the saved receipt before constructing the queue. The tests reproduce an E3 collapse that preserves the selected, E10 and E50 snapshots, and exercise a changed routing threshold and a stale trajectory ID. [Dispatch](common/dispatch.py#L638) [Regression](common/tests/test_tournament.py#L101)
- The formal audit requires the exact 50 epoch files and every timing and CUDA memory field that the worker emits and dispatch consumes. The tests remove required runtime fields, add epoch 051 and remove epoch 003. [Audit](common/tournament.py#L209) [Regression](common/tests/test_tournament.py#L166)
- Formal dispatch validates all ten CUDA smokes and both 200-step benchmarks against the registered jobs, current source, GPU UUIDs and on-disk worker records. It checks step and row counts, positive timing and throughput, allocator peaks and NVML residency. It rebuilds the per-arm footprints and Stage 1 time estimate from that evidence and checks both receipt summaries. [Receipt validation](common/dispatch.py#L449) [Regression](common/tests/test_dispatch.py#L72)
- A bounded CUDA OOM requires a recorded retry reason and measured process demand. The dispatcher uses the failing allocation request, CUDA's process-residency diagnostic and recorded NVML samples when available. It pauses when the available evidence cannot establish demand. Each retry retains batch size 1024 and checks the selected GPU's CUDA-usable capacity and current free memory alongside the existing per-card, host and session limits. [OOM recovery](common/dispatch.py#L215) [Regression](common/tests/test_dispatch.py#L190)

## Checks and remaining verification

The isolated CPU suite passed 66 tests. The opt-in CUDA test was skipped. `git diff --check` passed. Live GPU checks, residency and throughput measurements remain for the supervised Stage 0 after independent review.
