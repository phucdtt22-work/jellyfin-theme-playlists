"""Build the blind judging pool: for each theme, the top 10 tracks of every search
architecture plus a few random tracks, deduplicated and shuffled.

The pool records which methods found each track (for scoring later), but the
judging page never shows it.

    python scripts/build_judging_pool.py          # writes data/judging/pool.json
"""

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from playlist_lab.language import CALIBRATION_PAIRS_EN_VI, project_out, query_language_basis
from playlist_lab.search import max_sim, prf, rrf, unit
from playlist_lab.text import is_music, lyrics_chunks

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache"
OUT = ROOT / "data" / "judging"
TOP = 10
RANDOM_PER_THEME = 3

# Themes as a user would type them, mixing Vietnamese and English.
THEMES = [
    ("sad", "nhạc buồn thất tình, chia tay người yêu"),
    ("sleep", "calm, soft songs to fall asleep to"),
    ("gym", "nhạc tập gym mạnh, dồn dập, máu lửa"),
    ("chill_evening", "chill, laid-back songs for a quiet evening"),
    ("money", "songs about money, luxury and flexing"),
    ("romantic", "nhạc tình yêu lãng mạn, ngọt ngào"),
    ("happy", "happy feel-good songs that lift your mood"),
    ("focus", "nhạc nền nhẹ để tập trung làm việc"),
    ("nostalgia", "nostalgic songs about memories and growing up"),
    ("party", "nhạc quẩy party sôi động"),
]


def main() -> None:
    load_dotenv(ROOT / ".env")
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    tracks = pd.read_parquet(CACHE / "tracks.parquet")
    for col in ["genres", "album_tags"]:
        tracks[col] = tracks[col].map(list)
    n = len(tracks)
    lyrics_raw = json.loads((CACHE / "lyrics.json").read_text())
    music = np.array([is_music(g, a) for g, a in zip(tracks.genres, tracks.album)])
    print(f"excluding {(~music).sum()} non-music items (podcasts)")

    E_meta = np.load(CACHE / "emb2_text_metadata.npy")
    E_tags = np.load(CACHE / "emb2_text_tags.npy")
    E_chunks = np.load(CACHE / "emb2_lyrics_chunks.npy")
    A_clips = np.load(CACHE / "emb2_audio_clips.npy")
    E_audio = unit(A_clips.mean(1))
    clips_flat = unit(A_clips.reshape(-1, 768))
    clip_owner = np.repeat(np.arange(n), 3)
    chunk_owner = np.array([i for i, r in enumerate(tracks.itertuples()) for _ in lyrics_chunks(lyrics_raw.get(r.id))])
    assert len(chunk_owner) == len(E_chunks), "lyrics chunk cache is stale: re-run notebook 03"

    model = SentenceTransformer("google/embeddinggemma-2", device=device, config_kwargs={"vision_config": None})
    enc = lambda x: model.encode(x, prompt_name="SearchQuery", normalize_embeddings=True, convert_to_numpy=True)
    calib = enc([t for pair in CALIBRATION_PAIRS_EN_VI for t in pair]).reshape(-1, 2, 768)
    QB = query_language_basis(calib)
    Q = {tid: project_out(v, QB) for (tid, _), v in zip(THEMES, enc([t for _, t in THEMES]))}

    def first_stage(q):
        s = {
            "meta": E_meta @ q,
            "tags": E_tags @ q,
            "lyrics": max_sim(E_chunks, chunk_owner, q, n),
            "audio_best_clip": max_sim(clips_flat, clip_owner, q, n),
            "audio": E_audio @ q,
        }
        s["rrf_all4"] = rrf([s["meta"], s["tags"], s["lyrics"], s["audio"]])
        text_first = rrf([s["meta"], s["tags"], s["lyrics"]])
        s["combo_clip_meta_prf"] = rrf([s["audio_best_clip"], s["meta"], prf(text_first, E_audio, 20)])
        for k in s:  # podcasts never reach a ranking
            s[k] = np.where(music, s[k], -np.inf)
        return s

    scores = {tid: first_stage(Q[tid]) for tid, _ in THEMES}

    # Cross-encoder rerankers were dropped: in notebook 03 they took 8-25 s per query for no reliable gain.
    methods = ["meta", "lyrics", "audio_best_clip", "rrf_all4", "combo_clip_meta_prf"]
    rng = random.Random(42)
    # keep the random control tracks of an earlier pool, so judgments already made stay useful
    old_random = {}
    if (OUT / "pool.json").exists():
        for it in json.loads((OUT / "pool.json").read_text())["items"]:
            if it["sources"] == ["random"]:
                old_random.setdefault(it["theme_id"], []).append(it["track_id"])
    id2idx = {tid: i for i, tid in enumerate(tracks.id)}
    pool, rankings = [], {}
    for tid, text in THEMES:
        found: dict[int, list[str]] = {}
        rankings[tid] = {}
        for m in methods:
            order = np.argsort(-scores[tid][m])
            rankings[tid][m] = [tracks.id.iloc[i] for i in order[:50]]
            for i in order[:TOP]:
                found.setdefault(int(i), []).append(m)
        keep = [id2idx[t] for t in old_random.get(tid, []) if music[id2idx[t]] and id2idx[t] not in found]
        rest = [i for i in range(n) if i not in found and music[i] and i not in keep]
        for i in keep + rng.sample(rest, max(0, RANDOM_PER_THEME - len(keep))):
            found.setdefault(i, ["random"])
        items = list(found.items())
        rng.shuffle(items)
        for i, srcs in items:
            pool.append({"theme_id": tid, "theme": text, "track_id": tracks.id.iloc[i], "sources": srcs})
        print(f"{tid:<14} {len(items):>3} tracks to judge")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pool.json").write_text(json.dumps({"themes": THEMES, "methods": methods, "top": TOP,
                                               "items": pool, "rankings": rankings}, ensure_ascii=False, indent=1))
    print(f"total {len(pool)} judgments → {(OUT / 'pool.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
