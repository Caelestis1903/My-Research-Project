# Scheme 3 corrective review report

## 1. Verdict

**PASS** at `e3c6ec47bede439b81c3d50b9d44bf8f459abe92`. Both major findings from the [initial review](REVIEW.md) are closed. The runner can start Stage 0. Formal dispatch requires Stage 0 to reach `READY`.

## 2. Requirement verification

| Requirement | Verification |
|---|---|
| One trunk pass and registered dropout order | The training forward runs the trunk on natural and sampled occurrences once. For each eligible cell in `3*t+d` order, its tower receives nonempty anchors in their original order, then each used 16-row pool in negative-to-positive order. A one-label cell scores its opposing pool. A fallback cell scores both pools. These calls consume the same model-local generator in the specified order. The regression checks the trunk call count, each tower call and its source rows. [Model](model.py#L184), [sampler](pair_sampler.py#L87), [test](tests/test_scheme_3.py#L159). |
| Pair loss, masks and gradients | Concatenation preserves live scores and the layout consumed by the pair loss and retained-gradient diagnostics. The loss keeps its `16 × anchors` or 256-pair denominator and equal eligible-cell average. Gradients reach every scored chunk in the regression, and the bridge remains upstream of the tower at the shared-trunk output. The natural score scatter retains its `[B,2]` layout and the ML `d0t1` zero. The full CPU suite covers both real first batches, both one-label cases, bridge scaling and calibration isolation. [Model](model.py#L184), [loss](losses.py#L9), [tests](tests/test_scheme_3.py). |
| Stage 0 CPU evidence | The supervisor runs the prescribed suite with CUDA hidden and requires a successful process exit. It compares source, configuration and test content hashes before and after pytest and binds the successful log by SHA-256. It then runs or reuses the bounded CUDA jobs, audits the combined evidence and writes the dispatch closure. [Process checks](../common/dispatch.py#L225), [closure](../common/dispatch.py#L515). |
| Formal dispatch gate | Both stages invoke the same readiness audit before constructing the formal queue. The latest Stage 0 dispatch must be complete, record a CPU pass and match the current source and log digests. The mock-CUDA regression reaches formal queue construction with a current pass and blocks it with missing, stale, unfinished and failed CPU evidence. CUDA and shared baseline audits still run, preserving valid bounded-record reuse. [Dispatch](../common/dispatch.py#L540), [readiness audit](../common/tournament.py#L1045), [test](../common/tests/test_dispatch.py#L81). |
| Preserved experimental contract | The corrective production diff is confined to the ranking forward and the Stage 0 dispatch and readiness paths. The initial review covers architecture, fitting populations, calibration, optimizer and EMA, FP32 metrics and selection, baseline byte reuse, five-seed routing and artifact provenance. The final CPU suite reran the relevant model, worker, dispatch and routing checks. [Initial review](REVIEW.md#2-requirement-verification). |

## 3. Findings

- **MAJOR, closed.** The fused tower call altered dropout under the registered seeds. Separate calls now follow the specified anchor and pool order.
- **MAJOR, closed.** Valid CUDA and baseline evidence could previously authorize formal dispatch without current successful CPU evidence. Both formal stages now require that evidence in the latest completed Stage 0 closure.

## 4. Corrections made

This review adds the corrective review report. The implementation corrections are in the reviewed commit.

## 5. Remaining evidence

The common and Scheme 3 suite passed **66 CPU tests** in the dated Conda environment with CUDA hidden. The scoped Git whitespace check passed. The runner must produce the formal Stage 0 CPU receipt, six one-update CUDA smoke records and both 200-update CUDA benchmarks with full validation, process residency and the updated queue estimate. The pinned published ML pool is empty, so its Stage 2 qualification remains `INCOMPLETE` if the pool stays empty.

## 6. Run decision

Stage 0 is cleared. Stage 1 can launch after the readiness audit returns `READY`. Stage 2 additionally requires an audited Stage 1 `ADVANCE`.
