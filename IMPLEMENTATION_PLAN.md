# Visitor Counter: Inspection and Implementation Plan

## Inspection scope

At the initial inspection, read `README.md`, `config.json`, `run.py`, `eval.py`, every file in `vcount/`, and `scripts/download_models.py`. At that time the project `data/` directory was empty and model files were absent; the 23 supplied MP4s were in the sibling `Video Datasets-20261128T143010Z-1-001/Video Datasets/` directory.

The initial review preceded all edits and benchmark runs. The evaluator deletes the contents of its `--out` directory before running, so each evaluation used a dedicated directory.

## 1. Data flow and outputs

1. `run.py` parses `--source`, `--config`, and `--out`; resolves model paths relative to the config file; installs SIGINT/SIGTERM handlers that set a stop event; constructs `Store`, loads the models, constructs `Pipeline`, opens the source, and calls `vcount.pipeline.run()`.
2. `vcount.source.open_source()` selects `VideoSource` for a file or `LiveSource` for a URL. `Pipeline.run()` wraps reads in a bounded 48-frame `Prefetcher`, then calls `Pipeline.process(frame, video_time)` for each delivered frame.
3. `Pipeline.process()` applies `detection_frame_skip`, calls the YOLO detector (and retries a horizontally mirrored frame only when no detections were found), filters small detections, and updates the IoU tracker. For matched/new tracks it aligns a face, evaluates crop quality, computes an ArcFace embedding, matches/registers a visitor, and calls `Visits.seen()` / `Visits.expire()` to produce entry/exit events.
4. A new face is inserted and committed to `faces` by `Store.add_face()`. Each event is passed to `Store.add_event()`: its crop path and image are queued in memory, its database event row is inserted and committed, and a human-readable event line is sent to `events.log`. `Pipeline.process()` also calls `Store.save_frame()` for each event, writing a full-frame PNG under `logs/frames/`.
5. At the end of each detection-cycle frame, `Store.flush()` appends queued event JSON to `events.jsonl`, flushes and `fsync`s that file, then writes queued JPEG crops. The JSON object contains `face_id`, `event`, `video_time_s`, `bbox`, and `crop`. `Store.close()` flushes once more and closes the DB, JSONL file, and log handler.
6. On startup, `Store._reconcile_jsonl()` drops a torn final line and reconstructs missing JSONL lines from committed DB rows. It does not reconstruct missing crop images or log entries.
7. When a file reaches EOF, `Pipeline.finish()` closes visits and writes exit events. On a stop signal, the frame loop stops without calling `finish()`; the store still flushes in `run.py` cleanup. Open visits therefore remain without exits on interrupted runs, consistent with the README's live-stream behavior. `run.py` writes `metrics.json` through a temporary file and `os.replace()` after cleanup.

## 2. Configuration and consumers

| `config.json` setting | Current value | Consumer and effect |
| --- | ---: | --- |
| `num_threads` | `0` | `vcount/models.py:set_threads()` maps 0 to `os.cpu_count()` and calls `cv2.setNumThreads()`. The value is also applied to the recognizer ONNX session's intra/inter-op thread counts. The detector session currently does not use this setting. |
| `detection_frame_skip` | `2` | `vcount/pipeline.py:Pipeline.__init__()`; detection/tracking/recognition work runs on every Nth source frame. Other frames are skipped by the pipeline. |
| `det_input_size` | `640` | `run.py:load_config()` passes it through `vcount/models.py:load_models()` to `vcount/detector.py:Detector`; must be divisible by 32. |
| `det_conf` | `0.5` | Passed through `load_models()` into `Detector`; threshold for YOLO face scores and NMS. |
| `min_face_px` | `32` | `vcount/pipeline.py:Pipeline.process()` filters detections by their shorter box side. |
| `track_max_age_s` | `1.0` | `vcount/pipeline.py` passes it to `vcount/tracker.py:Tracker`; maximum video-time gap before a track is removed. |
| `exit_grace_s` | `2.0` | `vcount/pipeline.py` passes it to `vcount/visits.py:Visits`; a visit exits after this much video time unseen. |
| `registration_min_quality` | `0.5` | `vcount/pipeline.py:Pipeline._recognise()`; minimum of detector score, normalized face size, sharpness, and frontalness required to embed/register. |
| `match_threshold` | `0.4` | Passed to `vcount/recognition.py:Gallery`; cosine similarity threshold for an identity match. |
| `models.detector` | `models/yolov8n-face.onnx` | `run.py:load_config()` resolves it against the config directory; `vcount/models.py` supplies it to `Detector`. |
| `models.recognizer` | `models/w600k_mbf.onnx` | Resolved in the same way, then used by `vcount/models.py` to construct the CPU ArcFace ONNX session. |

## 3. `eval.py` measurements and correctness checks

- Clears prior artifacts in `--out`, starts `run.py` as a child process, samples process/child CPU time and resident memory, and reads frame latency/throughput metrics from `metrics.json`.
- Reports FPS, real-time multiple, first/last-tenth throughput, end-to-end wall time, per-frame p50/p95/max latency, CPU-seconds/average cores, peak RSS, and memory growth where enough samples exist.
- Checks JSONL parsing and required event fields; that entries have exits and exits have entries; that referenced crops exist and decode; that JSONL events and DB event rows match; that face records exist; and that every event's crop path appears in `events.log`.
- `--save-baseline` stores the scorecard and event objects in a JSON file. `--baseline` compares speed and matches sorted entry/exit timestamps within 0.25 seconds. This comparison does **not** compare face IDs, bounding boxes, crop content, or exact event order.
- `--kill-after` kills the first process after a subsequent DB-file change, checks DB/JSONL/crop consistency immediately, reruns the source into the same output directory, then checks the final output. On Windows the kill is `TerminateProcess`, so Python cleanup handlers do not run.

## 4. Performance bottlenecks

| Location | Why it can be slow or heavy |
| --- | --- |
| `vcount/detector.py:Detector.detect()` | Creates a fresh `onnxruntime.InferenceSession` on every detection call, then performs CPU inference. This repeats model/session initialization in the hottest path. Empty detection results trigger a second full detector invocation on a copied contiguous mirrored frame. |
| `vcount/models.py:_session()` / `set_threads()` | Thread options are configured for the recognizer but not the detector. `ORT_PARALLEL` plus using all logical cores (`num_threads: 0`) can oversubscribe a laptop when combined with OpenCV and other CPU work. |
| `vcount/pipeline.py:Pipeline.process()` / `_recognise()` | Face alignment, Laplacian sharpness, embedding inference, and gallery matching repeat per eligible track on each detection cycle. There is no batch embedding path. |
| `vcount/detector.py:Detector.detect()` | Frame resize, padded canvas, `blobFromImage`, NumPy decode arrays, Python lists passed to OpenCV NMS, and mirrored-frame contiguous conversion allocate/copy data. |
| `vcount/tracker.py:iou()` / `Tracker.update()` | IoU matrix computation is vectorized, but candidate pairs are sorted and greedily matched in Python. Usually smaller than model inference; dense scenes increase pair sorting work. |
| `vcount/recognition.py:Gallery.match()` | Matrix dot products are vectorized, but the cached gallery matrix is invalidated on every `add()` and rebuilt by stacking embeddings on the next match. Cost grows with registered visitors/embeddings. |
| `vcount/pipeline.py:Prefetcher` and `vcount/source.py:LiveSource` | A queue can retain up to 48 decoded frames, increasing memory. The live source already retains only a latest frame; another queue can accumulate delayed frames when processing is slow. These threads are bounded, but shutdown joins are limited to five seconds. |
| `vcount/store.py:Store.add_event()` / `flush()` / `save_frame()` | Synchronous DB commit per event, JSONL `fsync` on each processed detection cycle with pending lines, and synchronous JPEG plus full-frame PNG writes can stall the frame loop. Full-frame PNGs under `logs/frames/` are additional disk and CPU work beyond the documented event crops. |

## 5. Output and implementation risks

- Preserve JSONL keys and meanings exactly: `face_id`, `event`, `video_time_s`, `bbox`, `crop`.
- A visit should produce one entry and one exit when it naturally closes; an interrupted run may intentionally leave an open visit without an exit. Do not silently duplicate events during recovery/replay.
- Original hard-kill behavior was inconsistent: the DB row could be committed before its crop/JSONL had been persisted, and replay could insert duplicate rows. The final implementation reverses the write ordering, writes crops through a temporary file and atomic replace, adds a unique event identity, and reconstructs event records from DB rows on startup. The kill/resume regression test now verifies this behavior.
- `eval.py`'s baseline match can pass despite identity, box, crop, or ordering changes, so a separate exact comparison of event types/timestamps/unique visitor counts is required for the requested acceptance check.
- `eval.py`'s kill path replays the source from its beginning. Recovery can therefore create duplicate visits unless the implementation's persistence/replay semantics prevent them; its final output check is not itself a proof of duplicate-free resume.
- Keep model files and weights unchanged, CPU provider only, no input-video-specific branches, and preserve the CLI and modular boundaries. Don't claim a gain or full consistency until measured.

## 6. Ranked optimization candidates

1. **Reuse a single CPU detector ONNX session.** Construct it once during `Detector`/model initialization and reuse it for each inference. The current per-call session construction is directly in the hot path. Keep preprocessing, postprocessing, thresholds, provider, and model weights unchanged. Measure event equivalence and end-to-end performance against baseline before accepting.
2. **Tune CPU thread settings after measuring.** Make detector session options honor `num_threads` and compare sequential/parallel execution and reasonable thread caps. Avoid changing the default config without evidence; CPU oversubscription can make laptop performance worse.
3. **Reduce avoidable image allocations.** Profile before changing canvas/blob/mirror/crop handling; validate detections and exact event output because pixel transforms can affect predictions.
4. **Reduce synchronous storage overhead carefully.** Profile DB commits, fsyncs, JPEG writes, and extra full-frame PNGs. Any batching or asynchronous writer changes must preserve crash recovery and artifact consistency; defer until that contract has a passing kill/resume test.
5. **Optimize gallery and tracker work only if profiles show it matters.** Potentially avoid repeated gallery matrix rebuilding and Python pair sorting, with identity/event equivalence tests.
6. **Revisit prefetch depth/threading.** Bound memory and live-stream lag with measurements; avoid altering frame delivery semantics without event-equivalence tests.

### Implemented and validated

The detector's CPU ONNX session is reused across calls. Event persistence is hardened so crops, logs, JSONL, and DB rows stay consistent under the tested hard-kill/replay sequence; duplicate event identities are rejected, and handled stop signals close open visits. Model weights, thresholds, frame skipping, recognition logic, and JSONL schema remain unchanged. See `RESULTS.md` for measured scores and test outcomes.

The final baseline, sample output, and README were validated; benchmark details and recovery-test results are recorded in `RESULTS.md`.
