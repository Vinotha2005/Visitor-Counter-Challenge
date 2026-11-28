"""Exercise hard-kill consistency and rerun behavior on a video file.

Run from the repository root after installing requirements and downloading models:
    python scripts/test_kill_resume.py --source data/record_20250620_190324.mp4
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import eval as scorecard_eval


def event_key(event):
    return (event.get("face_id"), event.get("event"), round(float(event.get("video_time_s", -1)), 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", required=True, help="video file used for the test")
    parser.add_argument("--config", default=str(ROOT / "config.json"))
    parser.add_argument("--out", default=str(ROOT / "kill-test-out"), help="test output directory; cleared first")
    parser.add_argument("--kill-after", type=float, default=10.0)
    args = parser.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    scorecard_eval.clear_outputs(out)

    interrupted = scorecard_eval.run_pipeline(args.source, args.config, out, kill_after=args.kill_after)
    if not interrupted["killed"]:
        raise AssertionError(f"run.py was not killed after about {args.kill_after:g} seconds")

    problems, open_at_kill = scorecard_eval.check_after_kill(out)
    partial, malformed = scorecard_eval.read_events(out)
    if malformed:
        problems.append(f"invalid JSONL lines after kill: {malformed}")
    log = (out / "events.log").read_text(encoding="utf-8", errors="replace") if (out / "events.log").exists() else ""
    try:
        rows, _ = scorecard_eval.db_events(out)
        json_rows = Counter((event.get("face_id"), event.get("event"),
                             round(float(event.get("video_time_s", -1)), 2), event.get("crop"))
                            for event in partial)
        db_rows = Counter((row[0], row[1], round(float(row[2]), 2), row[3]) for row in rows)
        if json_rows != db_rows:
            problems.append("events.jsonl and database rows disagree after kill")
        for face_id, event, video_time_s, crop in rows:
            marker = f"t={float(video_time_s):.2f} {event} face_id={face_id}"
            if marker not in log or f"crop={crop}" not in log:
                problems.append(f"database event {face_id}/{event}/{video_time_s} has no events.log line after kill")
    except Exception as error:
        problems.append(f"could not verify database/log agreement after kill: {error}")

    resumed = scorecard_eval.run_pipeline(args.source, args.config, out)
    if resumed["returncode"] != 0:
        problems.append(f"resume exited with code {resumed['returncode']}")
    final_problems, _ = scorecard_eval.check_output(out, open_at_kill)
    problems.extend(final_problems)

    events, malformed = scorecard_eval.read_events(out)
    counts = Counter(event_key(event) for event in events)
    duplicates = [key for key, count in counts.items() if count != 1]
    if duplicates:
        problems.append(f"duplicate events after resume: {duplicates[:5]}")
    if malformed:
        problems.append(f"invalid JSONL lines after resume: {malformed}")

    if problems:
        print("FAIL: kill/resume consistency checks")
        for problem in problems:
            print(f"- {problem}")
        return 1
    print(f"PASS: killed after about {args.kill_after:g}s; {len(events)} events remain consistent without duplicates")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())