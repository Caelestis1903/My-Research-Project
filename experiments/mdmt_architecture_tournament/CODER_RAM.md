# CODER IMPLEMENTATION REPORT

## Host RAM admission

Stage 1 admitted its final worker at 88.2% measured host RAM use and paused at the 90% active limit. The dispatcher now reads `MemTotal` and `MemAvailable` from `/proc/meminfo` and requires 14 GiB of headroom below that limit before each launch. The allowance comprises 2 GiB per worker for two overlapping startups, 2 GiB for validation and runtime growth, and 8 GiB for the observed shared-host load swing. This sets admission at about 68% usage on the current host.

When RAM prevents admission, pending work stays queued and the supervisor resamples after one second with active workers or five seconds with an idle queue. The existing 90% active-worker abort, independent GPU admission predicates, and fixed 1,024-row batch budget continue to apply. The change is in [dispatch.py](common/dispatch.py).

## Checks

- All nine dispatcher tests passed in the isolated Scheme 2 Python environment with CUDA hidden and the pytest cache disabled. Simulated pressure covered waiting with an idle queue, waiting with an active worker, resumed admission on the second card, and termination at the 90% limit. [Dispatcher tests](common/tests/test_dispatch.py)
- A read-only check against the paused session and the saved Stage 0 receipt returned 20 pending Stage 1 rows and zero reused rows. All 20 matched previous launches, required a retry reason, resolved to fresh `attempt2` paths, and parsed with batch size 1024 and their registered seeds.
- Syntax, CLI help, and diff whitespace checks passed.

## Remaining verification

Concurrent host behavior under the new admission rule remains for the reviewed runner session. The 14 GiB allowance uses the recorded host-load swing and observed worker RSS.
