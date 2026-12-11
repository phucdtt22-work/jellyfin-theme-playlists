"""Fetch short 16 kHz mono clips of each track from Jellyfin.

EmbeddingGemma 2 wants 16 kHz mono audio and reads about 30 s per input, so
instead of downloading whole files we ask Jellyfin to transcode on the fly
(`/Audio/{id}/stream.wav`) starting at a chosen offset, read exactly
`clip_s` seconds of PCM, and close the connection.
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path

import numpy as np

from .jellyfin import JellyfinClient

SR = 16_000
WAV_HEADER = 44  # Jellyfin/ffmpeg writes a canonical 44-byte RIFF header


def fetch_clip(jf: JellyfinClient, item_id: str, start_s: float, clip_s: float = 30.0,
               retries: int = 3) -> np.ndarray:
    """Return int16 PCM, 16 kHz mono, `clip_s` seconds from `start_s` (shorter at the end of a track)."""
    params = {
        "audioCodec": "pcm_s16le", "audioSampleRate": SR, "audioChannels": 1, "maxAudioChannels": 1,
        "startTimeTicks": int(start_s * 1e7), "static": "false",
        # A fresh session id per request: otherwise Jellyfin reuses the running
        # transcode job for this item and ignores the new start offset.
        "playSessionId": uuid.uuid4().hex, "deviceId": "playlist-lab",
    }
    want = WAV_HEADER + int(clip_s * SR) * 2
    for attempt in range(retries):
        try:
            with jf.session.get(f"{jf.base_url}/Audio/{item_id}/stream.wav", params=params,
                                stream=True, timeout=60) as r:
                r.raise_for_status()
                buf = bytearray()
                for chunk in r.iter_content(64 * 1024):
                    buf += chunk
                    if len(buf) >= want:
                        break
            pcm = bytes(buf[WAV_HEADER:want])
            return np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype="<i2").copy()
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))


def clip_offsets(duration_s: float, clip_s: float = 30.0, positions=(0.2, 0.5, 0.8)) -> list[float]:
    """Start times so that clips are centred at the given fractions of the track."""
    if duration_s <= clip_s:
        return [0.0]
    return [float(np.clip(p * duration_s - clip_s / 2, 0, duration_s - clip_s)) for p in positions]


def cache_track_clips(jf: JellyfinClient, item_id: str, duration_s: float, out_dir: Path,
                      clip_s: float = 30.0) -> Path:
    """Fetch the clips for one track and save them as an int16 .npz (one array per clip)."""
    path = out_dir / f"{item_id}.npz"
    if path.exists():
        return path
    offsets = clip_offsets(duration_s, clip_s)
    clips = {f"clip_{i}": fetch_clip(jf, item_id, s, clip_s) for i, s in enumerate(offsets)}
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, offsets=np.array(offsets), **clips)
    tmp.rename(path)
    return path


def load_clips(path: Path) -> list[np.ndarray]:
    """float32 clips in [-1, 1], ready for the model."""
    z = np.load(path)
    return [z[k].astype(np.float32) / 32768.0 for k in sorted(k for k in z.files if k.startswith("clip_"))]
