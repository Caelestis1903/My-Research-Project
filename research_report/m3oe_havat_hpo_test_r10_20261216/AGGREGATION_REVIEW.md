# R10 aggregation code review

**Verdict: PASS.** The reviewed table builder has SHA-256 `691c6e326eb8adf01cc23c594769fb79fe7cbfae3f6ed5090b22a53bf607a435`. Reversing the recorded patch in memory reproduced the original builder SHA-256 `89274b4a58ae2ba8e317ee309e065186604b78835e474ec9eb97dbe299d178d0`.

| Requirement | Independent verification |
| --- | --- |
| Registered scalar endpoints | The four pinned sources authenticated. The builder admitted 90 EXP068 endpoints and 20 corroborating published Test endpoints with the registered identities. It excluded the duplicate unregistered arm and rejected independently injected duplicates and missing registered keys. EXP080 selection and corroboration cover six references per KuaiRand split and seven per MovieLens split, each across seeds 2022–2026. Shared EXP068 and EXP080 endpoints agree on selected epoch and model hash. |
| Integral counts | Decimal count parsing accepts `2692.0` and preserves exact integer values. Negative, fractional, nonfinite and malformed inputs were rejected. |
| Coverage and statistics | The in-memory replay authenticated 35 trajectories, 8,750 Validation readout records, 175 selected Validation endpoints and 175 selected Test endpoints. It reproduced the frozen Validation ranking, 20 warmup parity proofs and 10 incumbent parity proofs. The 51,840 paired rows and 10,368 summaries cover Macro, Traffic, Pooled and six-cell AUC and LogLoss. Independent recalculation confirmed every summary's five seeds, paired mean, sample SD, 95% t interval, directional wins and ties. |
| Execution scope | The patch changes historical scalar indexing and count parsing in the table builder. The verified replay read frozen receipts, scalar archives and verification metadata. The saved weight count was zero. |

No blocking findings or implementation corrections in this review. The reviewed builder is approved to write the final tables from the existing receipts.
