# CODER IMPLEMENTATION REPORT

The interrupted-attempt ledger reads `cost.accelerator_seconds` from each candidate’s local `VALIDATION_DIAGNOSTICS.json`. It records the measurement in `candidate_progress` and sums it once per candidate in the attempt row’s `validation_diagnostics_accelerator_seconds` column. A missing receipt leaves the candidate value null. An attempt with zero receipts has a measured subtotal of zero. Diagnostic wall time still comes from `candidate_complete`, fit timings come from the fit and epoch records, and the ledger covers only abandoned preauthorization attempts. [Implementation](interrupted.py)

All four interrupted-ledger tests passed with CUDA hidden in the dedicated EXP088 Python environment. The relocated fixture verified 0.50 s of diagnostic CUDA, 0.75 s of diagnostic wall time, and 2.00 s of fit Validation CUDA. The tests also covered a partial candidate and an attempt without a diagnostic receipt. The abandoned MGOE receipt confirmed the schema. [Tests](test_interrupted.py) · [Accounting review](ACCOUNTING_REVIEW.md)

The interrupted ledger is ready for targeted independent review. The test run used fixture data.
