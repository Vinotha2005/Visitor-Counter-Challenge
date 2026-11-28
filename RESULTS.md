# Results

## Test Setup

- Video: `record_20250620_190324.mp4` (1,502 frames, 25.03 FPS, 60.0 seconds)
- Configuration: unmodified `config.json`
- Runtime: Python 3.12.6, CPUExecutionProvider
- Models: downloaded using `scripts/download_models.py`; pinned SHA-256 checks passed
- Original artifacts: `baseline/events.jsonl`, `baseline/metrics.json`, `baseline/original.json`
- Final run artifacts: `sample-output/events.jsonl`, `sample-output/metrics.json`, `sample-output/scorecard.json`
- Sample submission output: `sample-output/`

Machine: AMD Ryzen 5 5500U with Radeon Graphics (6 cores, 12 logical processors), integrated AMD Radeon(TM) Graphics (not used for inference), 8 GB RAM installed (7.3 GiB reported by Windows).

## Original Repo

| Measure | Original |
| --- | ---: |
| Throughput | 3.31 FPS (0.13x real time) |
| First / last tenth | 4.53 / 4.02 FPS |
| End-to-end wall time | 455.25 s |
| Frame latency p50 / p95 / max | 12,142.3 / 14,235.8 / 136,435.9 ms |
| CPU time / average cores | 1,293.2 s / 2.84 |
| Peak RSS | 899 MB |
| Events / unique visitors | 6 / 3 |
| Output check | PASS |

## Final

| Measure | Final clean run | Change vs original |
| --- | ---: | ---: |
| Throughput | 9.89 FPS (0.40x real time) | 2.99x (about +199%) |
| First / last tenth | 9.24 / 9.30 FPS | last tenth +131% |
| End-to-end wall time | 153.44 s | 66.3% lower |
| Frame latency p50 / p95 / max | 5,339.5 / 6,019.0 / 7,265.3 ms | p50 56.0% lower |
| CPU time / average cores | 939.3 s / 6.12 | CPU-seconds 27.4% lower |
| Peak RSS | 803 MB | 96 MB lower |
| Events / unique visitors | 6 / 3 | unchanged |
| Output check | PASS | all six baseline events matched |

Exact final-run JSONL records matched the baseline in event type, face ID, timestamp, bounding box, and crop path. The visitor count remained three. No model weights, config values, output fields, or recognition/tracking logic changed.

## Optimisation

| Item | Change | Measured result |
| --- | --- | --- |
| 1 | Reuse one CPU ONNX Runtime detector session instead of constructing a new session for every detection call. | Contributes to the final 2.99x throughput; six of six events and three visitors matched. |
| 2 | Persist each crop atomically, write its event-log/JSONL records durably before committing the DB event row, enforce a unique event identity, and reconcile event records from SQLite on startup. Close open visits on handled shutdown. | Kill-after-10-seconds test passed; all artifacts agreed immediately after termination and after replay, with six events and no duplicate event keys. |

The final run combines detector-session reuse and persistence hardening; the individual FPS gain of each change was not isolated. The scorecard compares full runs. Repeated machine load and power settings can affect CPU measurements.

## Kill/Resume Test

`scripts/test_kill_resume.py` was run with a 10-second kill point and passed:

- Immediately after termination, DB event rows, JSONL records, event-log lines, and crop files agreed.
- Rerunning the same source into the same output directory completed with six events and no duplicate event keys.
- The final uninterrupted `eval.py --baseline` run passed its output check and matched all six baseline events.