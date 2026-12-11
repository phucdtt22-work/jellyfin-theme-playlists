"""Cache 3 x 30 s clips (16 kHz mono) per track from Jellyfin into data/cache/audio/.

Run after notebook 01 (needs data/cache/tracks.parquet):
    python scripts/fetch_audio_clips.py --workers 4
Resumable: tracks already cached are skipped.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

from playlist_lab.audio import cache_track_clips
from playlist_lab.jellyfin import JellyfinClient

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4, help="parallel transcodes on the server")
    ap.add_argument("--clip-seconds", type=float, default=30.0)
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    jf = JellyfinClient.from_env()
    tracks = pd.read_parquet(ROOT / "data/cache/tracks.parquet")
    out = ROOT / "data/cache/audio"
    out.mkdir(parents=True, exist_ok=True)

    failed = []
    with ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(cache_track_clips, jf, r.id, r.duration_s, out, args.clip_seconds): r.id
                for r in tracks.itertuples()}
        for f in tqdm(as_completed(futs), total=len(futs), desc="clips"):
            try:
                f.result()
            except Exception as e:  # keep going; report at the end
                failed.append((futs[f], repr(e)[:120]))
    print(f"done: {len(tracks) - len(failed)} ok, {len(failed)} failed")
    for item_id, err in failed:
        print("  ", item_id, err)


if __name__ == "__main__":
    main()
