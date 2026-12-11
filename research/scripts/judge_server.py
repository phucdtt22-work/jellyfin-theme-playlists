"""Local blind-judging page for the search experiments.

    python scripts/judge_server.py      # then open http://127.0.0.1:8765

Shows one (theme, track) pair at a time, with three 30 s audio clips from the
local cache and an optional lyrics excerpt. Labels go to
data/judging/judgments.jsonl, one line per judgment, so stopping and resuming
is safe. Which method found a track is never shown.
"""

import io
import json
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

from playlist_lab.text import lyrics_to_text

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache"
JUDGING = ROOT / "data" / "judging"
POOL = json.loads((JUDGING / "pool.json").read_text())
LABELS = JUDGING / "judgments.jsonl"

tracks = pd.read_parquet(CACHE / "tracks.parquet").set_index("id")
lyrics_raw = json.loads((CACHE / "lyrics.json").read_text())
ITEMS = POOL["items"]
THEME_ORDER = [t for t, _ in POOL["themes"]]


def load_labels() -> dict[tuple[str, str], int]:
    out = {}
    if LABELS.exists():
        for line in LABELS.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("undo"):
                    out.pop((r["theme_id"], r["track_id"]), None)
                else:
                    out[(r["theme_id"], r["track_id"])] = r["label"]
    return out


def _text(v) -> str:
    return v if isinstance(v, str) and v else "-"


def state() -> dict:
    done = load_labels()
    per_theme = {t: [0, 0] for t in THEME_ORDER}
    nxt = None
    for idx, it in enumerate(ITEMS):
        per_theme[it["theme_id"]][1] += 1
        if (it["theme_id"], it["track_id"]) in done:
            per_theme[it["theme_id"]][0] += 1
        elif nxt is None:
            nxt = idx
    item = None
    if nxt is not None:
        it = ITEMS[nxt]
        t = tracks.loc[it["track_id"]]
        item = {
            "index": nxt, "theme_id": it["theme_id"], "theme": it["theme"], "track_id": it["track_id"],
            # missing tags come back as NaN, which is not valid JSON and froze the page
            "title": _text(t["title"]), "artist": _text(t["artist"]), "album": _text(t["album"]),
            "genre": ", ".join(list(t["genres"])) or "-", "year": None if pd.isna(t["year"]) else int(t["year"]),
            "lyrics": lyrics_to_text(lyrics_raw.get(it["track_id"]), max_chars=900),
        }
    judged = sum(v[0] for v in per_theme.values())  # only items in the current pool
    return {"done": judged, "total": len(ITEMS), "per_theme": per_theme, "item": item}


def wav_bytes(track_id: str, clip: int) -> bytes:
    z = np.load(CACHE / "audio" / f"{track_id}.npz")
    keys = sorted(k for k in z.files if k.startswith("clip_"))
    pcm = z[keys[min(clip, len(keys) - 1)]]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16_000); w.writeframes(pcm.tobytes())
    return buf.getvalue()


PAGE = (Path(__file__).with_name("judge_page.html")).read_text()


class Handler(BaseHTTPRequestHandler):
    def _send(self, body: bytes, ctype: str, code: int = 200) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/":
            return self._send(PAGE.encode(), "text/html; charset=utf-8")
        if u.path == "/api/state":
            return self._send(json.dumps(state(), ensure_ascii=False, allow_nan=False).encode(), "application/json")
        if u.path == "/audio":
            q = parse_qs(u.query)
            tid = q["id"][0]
            if tid not in tracks.index:
                return self._send(b"not found", "text/plain", 404)
            return self._send(wav_bytes(tid, int(q.get("clip", ["1"])[0])), "audio/wav")
        self._send(b"not found", "text/plain", 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path == "/api/label":
            if body.get("label") not in (0, 1, 2):
                return self._send(b"bad label", "text/plain", 400)
            rec = {"theme_id": body["theme_id"], "track_id": body["track_id"], "label": body["label"], "ts": time.time()}
        elif self.path == "/api/undo":
            # undo the most recent judgment that is still active
            active = load_labels()
            last = None
            for line in LABELS.read_text().splitlines() if LABELS.exists() else []:
                r = json.loads(line)
                if not r.get("undo") and (r["theme_id"], r["track_id"]) in active:
                    last = r
            if last is None:
                return self._send(b"{}", "application/json")
            rec = {"theme_id": last["theme_id"], "track_id": last["track_id"], "undo": True, "ts": time.time()}
        else:
            return self._send(b"not found", "text/plain", 404)
        with LABELS.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._send(json.dumps(state(), ensure_ascii=False).encode(), "application/json")

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print("judging page: http://127.0.0.1:8765")
    ThreadingHTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
