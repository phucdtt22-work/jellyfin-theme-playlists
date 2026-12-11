"""Local demo: type a theme, get a playlist from your own library.

    python scripts/demo_server.py      # then open http://127.0.0.1:8766

Uses the architecture chosen in notebooks 03 and 04: the query is embedded with
EmbeddingGemma 2, its English→Vietnamese direction is removed, and tracks are
ranked by fusing (RRF) their best-matching 30 s audio clip with their metadata
text. Other branches can be picked on the page to compare. Needs the caches
built by notebooks 01–03 and scripts/fetch_audio_clips.py.
"""

import io
import json
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from playlist_lab.language import CALIBRATION_PAIRS_EN_VI, project_out, query_language_basis
from playlist_lab.search import max_sim, prf, ranks, rrf, unit, zfuse
from playlist_lab.text import is_music, lyrics_chunks

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache"
PORT = 8766
LANGS = {"vi": "Vietnamese", "en/latin": "English", "ko": "Korean"}

load_dotenv(ROOT / ".env")
tracks = pd.read_parquet(CACHE / "tracks.parquet")
for col in ["genres", "album_tags"]:
    tracks[col] = tracks[col].map(list)
N = len(tracks)
MUSIC = np.array([is_music(g, a) for g, a in zip(tracks.genres, tracks.album)])
lyrics_raw = json.loads((CACHE / "lyrics.json").read_text())

E_meta = np.load(CACHE / "emb2_text_metadata.npy")
A_clips = unit(np.load(CACHE / "emb2_audio_clips.npy"))          # (n, 3, 768)
E_audio = unit(A_clips.mean(1))
E_chunks = np.load(CACHE / "emb2_lyrics_chunks.npy")
chunk_owner = np.array([i for i, r in enumerate(tracks.itertuples()) for _ in lyrics_chunks(lyrics_raw.get(r.id))])
assert len(chunk_owner) == len(E_chunks), "lyrics chunk cache is stale: re-run notebook 03"

DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
t0 = time.time()
model = SentenceTransformer("google/embeddinggemma-2", device=DEVICE, config_kwargs={"vision_config": None})
_lock = threading.Lock()  # one encode at a time on the GPU


def enc(x):
    with _lock:
        return model.encode(x, prompt_name="SearchQuery", normalize_embeddings=True, convert_to_numpy=True)



QB = query_language_basis(enc([t for pair in CALIBRATION_PAIRS_EN_VI for t in pair]).reshape(-1, 2, 768))
print(f"model ready on {DEVICE} in {time.time() - t0:.1f}s · {MUSIC.sum()} music tracks")

METHODS = {
    "fused": "Audio + metadata (default)",
    "audio": "Audio only (best clip)",
    "meta": "Metadata only (title, artist, genre)",
    "lyrics": "Lyrics only",
    "prf": "Audio + metadata + feedback",
}


def _text(v) -> str:
    return v if isinstance(v, str) and v else ""


def search(query: str | None, seed: str | None, method: str, lang: str, size: int, debias: float) -> dict:
    t = time.time()
    if seed:  # Instant Mix (notebook 05): 0.7 audio + 0.3 metadata, at most 3 songs per artist
        i = int(np.flatnonzero(tracks.id.values == seed)[0])
        clip_s = A_clips @ E_audio[i]
        per = {"audio": E_audio @ E_audio[i], "meta": E_meta @ E_meta[i]}
        scores = zfuse([per["audio"], per["meta"]], weights=[0.7, 0.3])
        scores[i] = -np.inf
        label = f"mix from “{tracks.title.iloc[i]}”"
    else:
        q = enc([query])[0]
        # debias = 1 removes the whole English→Vietnamese direction (the setting measured in notebook 03);
        # smaller values remove part of it
        q = unit(q + debias * (project_out(q, QB) - q))
        clip_s = A_clips @ q                       # (n, 3): which part of each song matches
        per = {"audio": clip_s.max(1), "meta": E_meta @ q}
        if method == "lyrics":
            per["lyrics"] = max_sim(E_chunks, chunk_owner, q, N)
        scores = {
            "fused": lambda: rrf([per["audio"], per["meta"]]),
            "audio": lambda: per["audio"],
            "meta": lambda: per["meta"],
            "lyrics": lambda: per["lyrics"],
            "prf": lambda: rrf([per["audio"], per["meta"], prf(per["meta"], E_audio, 20)]),
        }[method]()
        label = query
    ok = MUSIC.copy()
    if lang != "all":
        ok &= tracks.lyrics_lang.values == lang
    scores = np.where(ok, scores, -np.inf)
    branch_rank = {k: ranks(np.where(MUSIC, v, -np.inf)) + 1 for k, v in per.items()}
    order = [int(i) for i in np.argsort(-scores) if np.isfinite(scores[i])]
    if seed:  # keep the mix varied: at most 3 songs per artist
        seen, capped = {}, []
        for i in order:
            a = str(tracks.artist.iloc[i]).lower()
            seen[a] = seen.get(a, 0) + 1
            if seen[a] <= 3:
                capped.append(i)
        order = capped
    order = order[:size]
    best_clip = clip_s.argmax(1)
    out = []
    for i in order:
        r = tracks.iloc[i]
        out.append({
            "id": r.id, "title": _text(r.title), "artist": _text(r.artist), "album": _text(r.album),
            "genre": ", ".join(r.genres), "year": None if pd.isna(r.year) else int(r.year),
            "lang": LANGS.get(r.lyrics_lang, ""), "duration": None if pd.isna(r.duration_s) else int(r.duration_s),
            "clip": int(best_clip[i]), "ranks": {k: int(v[i]) for k, v in branch_rank.items()},
        })
    return {"label": label, "results": out, "ms": round((time.time() - t) * 1000), "pool": int(ok.sum())}


def wav_bytes(track_id: str, clip: int) -> bytes:
    z = np.load(CACHE / "audio" / f"{track_id}.npz")
    keys = sorted(k for k in z.files if k.startswith("clip_"))
    pcm = z[keys[min(clip, len(keys) - 1)]]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16_000); w.writeframes(pcm.tobytes())
    return buf.getvalue()


PAGE = Path(__file__).with_name("demo_page.html")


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
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path == "/":
            return self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
        if u.path == "/api/meta":
            return self._send(json.dumps({"methods": METHODS, "langs": LANGS, "tracks": int(MUSIC.sum())}).encode(),
                              "application/json")
        if u.path == "/api/search":
            if not q.get("q", "").strip() and not q.get("seed"):
                return self._send(b'{"error": "empty query"}', "application/json", 400)
            if q.get("seed") and q["seed"] not in set(tracks.id):
                return self._send(b'{"error": "unknown track"}', "application/json", 404)
            res = search(q.get("q", "").strip() or None, q.get("seed"), q.get("method", "fused") if q.get("method") in METHODS else "fused",
                         q.get("lang", "all"), max(5, min(100, int(q.get("size", 20)))), min(1.0, max(0.0, float(q.get("debias", 1)))))
            return self._send(json.dumps(res, ensure_ascii=False, allow_nan=False).encode(), "application/json")
        if u.path == "/audio":
            tid = q.get("id", "")
            if tid not in set(tracks.id) or not (CACHE / "audio" / f"{tid}.npz").exists():
                return self._send(b"not found", "text/plain", 404)
            return self._send(wav_bytes(tid, int(q.get("clip", 1))), "audio/wav")
        self._send(b"not found", "text/plain", 404)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print(f"demo on http://127.0.0.1:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
