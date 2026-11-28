"""Everything written to --out: visitors.db, events.jsonl, events.log and the face crops."""
import json
import logging
import os
import re
import sqlite3
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS faces(face_id INTEGER PRIMARY KEY, created_video_s REAL, created_at TEXT, embedding BLOB);
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, face_id INTEGER, event TEXT, video_time_s REAL,
    x1 INTEGER, y1 INTEGER, x2 INTEGER, y2 INTEGER, crop TEXT, created_at TEXT);
"""


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


class Store:
    def __init__(self, out_dir):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.out / "visitors.db")
        self.db.executescript(SCHEMA)
        self._migrate_event_identity()
        self._reconcile_jsonl()
        self._reconcile_event_log()
        self.jsonl = open(self.out / "events.jsonl", "a", encoding="utf-8")
        self.pending_lines = []

        self.log = logging.getLogger(f"vcount.{self.out.resolve()}")
        self.log.setLevel(logging.INFO)
        self.log.propagate = False
        self._handler = logging.FileHandler(self.out / "events.log", encoding="utf-8")
        self._handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        self.log.addHandler(self._handler)

    def _migrate_event_identity(self):
        """Collapse legacy replay duplicates and make event identity unique in SQLite."""
        self.db.execute(
            "DELETE FROM events WHERE id NOT IN ("
            "SELECT MIN(id) FROM events GROUP BY face_id, event, video_time_s)"
        )
        self.db.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS events_identity "
            "ON events(face_id, event, video_time_s)"
        )
        self.db.commit()

    def _event_rows(self):
        return self.db.execute(
            "SELECT face_id, event, video_time_s, x1, y1, x2, y2, crop "
            "FROM events ORDER BY id"
        ).fetchall()

    @staticmethod
    def _event_json(row):
        face_id, event, t, x1, y1, x2, y2, crop = row
        return json.dumps({
            "face_id": face_id,
            "event": event,
            "video_time_s": t,
            "bbox": [x1, y1, x2, y2],
            "crop": crop,
        })

    @staticmethod
    def _event_message(row):
        face_id, event, t, x1, y1, x2, y2, crop = row
        bbox = [x1, y1, x2, y2]
        return f"t={t:.2f} {event} face_id={face_id} bbox={bbox} crop={crop}"

    def _reconcile_jsonl(self):
        """Rebuild the JSONL event stream atomically from the committed database rows."""
        path = self.out / "events.jsonl"
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.writelines(self._event_json(row) + "\n" for row in self._event_rows())
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    def _reconcile_event_log(self):
        """Keep one event log line per committed row, preserving the other diagnostic lines."""
        path = self.out / "events.log"
        rows = self._event_rows()
        messages = [self._event_message(row) for row in rows]
        expected = set(messages)
        seen = set()
        retained = []
        event_line = re.compile(r"t=\d+(?:\.\d+)? (?:entry|exit) face_id=\d+ bbox=\[[^]]*\] crop=\S+")

        if path.exists():
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True):
                match = event_line.search(line)
                if match:
                    message = match.group(0)
                    if message not in expected or message in seen:
                        continue
                    seen.add(message)
                retained.append(line if line.endswith("\n") else line + "\n")

        formatter = logging.Formatter("%(asctime)s %(message)s")
        for message in messages:
            if message not in seen:
                record = logging.LogRecord("vcount", logging.INFO, "", 0, message, (), None)
                retained.append(formatter.format(record) + "\n")

        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.writelines(retained)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    def load_faces(self):
        rows = self.db.execute("SELECT face_id, embedding FROM faces ORDER BY face_id").fetchall()
        return [(fid, np.frombuffer(blob, dtype=np.float32).copy()) for fid, blob in rows]

    def add_face(self, emb, video_s):
        cur = self.db.execute(
            "INSERT INTO faces(created_video_s, created_at, embedding) VALUES (?, ?, ?)",
            (round(video_s, 2), now_iso(), emb.astype(np.float32).tobytes()),
        )
        self.db.commit()
        return cur.lastrowid

    def add_event(self, ev):
        t = round(float(ev.video_time_s), 2)
        bbox = [int(round(v)) for v in ev.bbox]
        existing = self.db.execute(
            "SELECT crop FROM events WHERE face_id=? AND event=? AND video_time_s=?",
            (ev.face_id, ev.event, t),
        ).fetchone()
        if existing:
            rel = existing[0]
        else:
            folder = "entries" if ev.event == "entry" else "exits"
            rel = f"logs/{folder}/{datetime.now():%Y-%m-%d}/{ev.face_id}_{ev.event}_{t:.2f}.jpg"

        self._write_crop(self.out / rel, ev.crop)
        if existing:
            return

        row = (ev.face_id, ev.event, t, *bbox, rel)
        message = self._event_message(row)
        self._append_durable(self.out / "events.jsonl", self._event_json(row) + "\n")
        self.log.info(message)
        self._handler.flush()
        os.fsync(self._handler.stream.fileno())

        self.db.execute(
            "INSERT INTO events(face_id, event, video_time_s, x1, y1, x2, y2, crop, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (ev.face_id, ev.event, t, *bbox, rel, now_iso()),
        )
        self.db.commit()

    @staticmethod
    def _append_durable(path, text):
        with open(path, "a", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())

    @staticmethod
    def _write_crop(path, crop):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp" + path.suffix)
        try:
            if not cv2.imwrite(str(tmp), crop, [cv2.IMWRITE_JPEG_QUALITY, 90]):
                raise OSError(f"failed to write event crop {path}")
            with open(tmp, "r+b") as f:
                os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()

    def flush(self):
        """Flush any queued event lines (events are normally persisted synchronously)."""
        if self.db.in_transaction:
            self.db.commit()
        if self.pending_lines:
            self.jsonl.write("".join(self.pending_lines))
            self.jsonl.flush()
            os.fsync(self.jsonl.fileno())
            self.pending_lines = []

    def close(self):
        self.flush()
        self.db.close()
        self.jsonl.close()
        self.log.removeHandler(self._handler)
        self._handler.close()

    def save_frame(self, frame, ev):
        path = self.out / f"logs/frames/{datetime.now():%Y-%m-%d}/{ev.face_id}_{ev.event}_{ev.video_time_s:.2f}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), frame)
