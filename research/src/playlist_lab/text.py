"""Turn a track record into text an embedding model can read.

Several "views" of a track are defined so the notebooks can measure which
signals actually help (an ablation study), instead of guessing.
"""

from __future__ import annotations

import re
import unicodedata

# --- language / script heuristic ------------------------------------------
# A dependency-free guess that is good enough for a library mixing
# Vietnamese, Korean, Japanese, Chinese and English lyrics.
_VI_CHARS = set("ăâđêôơưàảãáạằẳẵắặầẩẫấậèẻẽéẹềểễếệìỉĩíịòỏõóọồổỗốộờởỡớợùủũúụừửữứựỳỷỹýỵ")


def guess_language(text: str) -> str:
    if not text or not text.strip():
        return "none"
    letters = [c for c in text.lower() if c.isalpha()]
    if not letters:
        return "none"
    n = len(letters)
    hangul = sum("가" <= c <= "힣" for c in letters)
    kana = sum("぀" <= c <= "ヿ" for c in letters)
    han = sum("一" <= c <= "鿿" for c in letters)
    vi = sum(c in _VI_CHARS for c in letters)
    # K-pop and J-pop lyrics mix in a lot of English, so a small share of
    # Hangul / Kana is already a strong signal.
    if hangul / n > 0.05:
        return "ko"
    if kana / n > 0.05:
        return "ja"
    if han / n > 0.3:
        return "zh"
    if vi / n > 0.05:
        return "vi"
    latin = sum(unicodedata.name(c, "").startswith("LATIN") for c in letters)
    return "en/latin" if latin / n > 0.8 else "other"


# --- album tags ---------------------------------------------------------------
# MusicBrainz folksonomy tags mix real styles ("dream pop") with chart, review-site
# and cover-art bookkeeping ("offizielle charts", "ph_2_stars", "animal on cover").
_TAG_NOISE = re.compile(
    r"chart|wochen|\.de$|^ph_|on cover|^english$|self-titled|^me \d|stars?$|^\d", re.I)


def clean_tags(tags) -> list[str]:
    return [t for t in (tags or []) if not _TAG_NOISE.search(t)]


# --- lyrics ------------------------------------------------------------------
_TAG_RE = re.compile(r"^\s*\[?(verse|chorus|intro|outro|bridge|hook|pre-chorus)[^\]]*\]?\s*$", re.I)


def lyrics_to_text(lines: list[dict] | None, max_chars: int = 1200) -> str:
    """Join LRC lines, drop section tags and repeated lines (choruses), truncate."""
    if not lines:
        return ""
    seen, kept = set(), []
    for line in lines:
        t = (line.get("Text") or "").strip()
        if not t or _TAG_RE.match(t):
            continue
        key = t.lower()
        if key in seen:
            continue
        seen.add(key)
        kept.append(t)
    return " / ".join(kept)[:max_chars]


# --- document views ----------------------------------------------------------
def _meta(row) -> str:
    parts = [f"artist: {row['artist']}", f"album: {row['album']}"]
    if row.get("genres"):
        parts.append(f"genre: {', '.join(row['genres'])}")
    year = row.get("year")
    if year and year == year:  # skip None and NaN
        parts.append(f"year: {int(year)}")
    return " | ".join(parts)


def doc_view(row, view: str) -> str:
    """Build the EmbeddingGemma document string: 'title: {t} | text: {body}'.

    views:
      title_only   - just the song title
      metadata     - title + artist/album/genre/year
      meta_tags    - metadata + MusicBrainz album tags (styles like 'dream pop')
      meta_lyrics  - metadata + lyrics excerpt
      full         - metadata + tags + lyrics excerpt
    """
    title = row["title"]
    if view == "title_only":
        body = title
    elif view == "metadata":
        body = _meta(row)
    elif view == "meta_tags":
        body = _meta(row) + (f" | tags: {', '.join(row['album_tags'])}" if row.get("album_tags") else "")
    elif view == "meta_lyrics":
        body = _meta(row) + (f" | lyrics: {row['lyrics']}" if row.get("lyrics") else "")
    elif view == "full":
        body = _meta(row)
        if row.get("album_tags"):
            body += f" | tags: {', '.join(row['album_tags'])}"
        if row.get("lyrics"):
            body += f" | lyrics: {row['lyrics']}"
    else:
        raise ValueError(view)
    return f"title: {title} | text: {body}"


VIEWS = ["title_only", "metadata", "meta_tags", "meta_lyrics", "full"]


def lyrics_chunks(lines: list[dict] | None, chunk_chars: int = 300, max_chunks: int = 12) -> list[str]:
    """Deduplicated lyrics split into ~chunk_chars pieces on line boundaries.

    Embedding each chunk separately (and scoring a track by its best chunk)
    keeps a theme that only appears in the bridge or the last verse findable.
    """
    text = lyrics_to_text(lines, max_chars=10**9)
    if not text:
        return []
    chunks, cur = [], ""
    for line in text.split(" / "):
        if cur and len(cur) + len(line) + 3 > chunk_chars:
            chunks.append(cur)
            cur = line
        else:
            cur = f"{cur} / {line}" if cur else line
    if cur:
        chunks.append(cur)
    return chunks[:max_chunks]


# --- music vs. spoken word --------------------------------------------------------
# Jellyfin music libraries often hold podcasts or audiobooks as well (found in the
# author's library: 10 podcast episodes). They are not music and must never land in
# a themed playlist.
NON_MUSIC_GENRES = {"podcast", "podcasts", "audiobook", "audiobooks", "spoken word", "speech", "talk", "audio drama"}


def is_music(genres, album: str | None = None) -> bool:
    if any(str(g).strip().lower() in NON_MUSIC_GENRES for g in (genres or [])):
        return False
    return "podcast" not in (album if isinstance(album, str) else "").lower()
