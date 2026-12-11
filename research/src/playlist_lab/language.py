"""Remove the 'which language is this' direction from embeddings.

In EmbeddingGemma 2's shared space the language of a song (sung or written)
and the language of the query are strong, aligned directions: a Vietnamese
query pulls Vietnamese songs regardless of mood, and an English query almost
never returns them. Projecting those directions out of both the track vectors
and the query vector makes retrieval about meaning, and leaves language to an
explicit filter instead.
"""

from __future__ import annotations

import numpy as np


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def language_basis(track_emb: np.ndarray, track_lang: np.ndarray, reference: str = "en/latin",
                   query_pairs: np.ndarray | None = None, min_tracks: int = 10) -> np.ndarray:
    """Orthonormal basis (d, k) of language directions.

    * one direction per language: centroid(lang) - centroid(reference), from the library itself
    * optionally the mean difference of translated query pairs, shape (n, 2, d) as [english, other]
    """
    ref = track_emb[track_lang == reference].mean(0)
    dirs = [track_emb[track_lang == lang].mean(0) - ref
            for lang in np.unique(track_lang)
            if lang != reference and (track_lang == lang).sum() >= min_tracks]
    if query_pairs is not None:
        dirs.append((query_pairs[:, 1] - query_pairs[:, 0]).mean(0))
    basis, _ = np.linalg.qr(np.stack(dirs).T)
    return basis


def project_out(x: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Remove the span of `basis` from x (rows) and re-normalise."""
    return unit(x - (x @ basis) @ basis.T)


def query_language_basis(query_pairs: np.ndarray) -> np.ndarray:
    """Basis (d, 1) of the query-language shift only: mean(other - english) over
    translated query pairs, shape (n, 2, d).

    Notebook 03 found this is the part worth removing. Projecting it out of the
    *query* makes English and Vietnamese queries agree, while track vectors keep
    their language information, which carries real musical meaning (a
    Vietnamese ballad sounds different from US rap). Removing the library's own
    language directions as well (`language_basis`) hurt the text branches.
    """
    d = (query_pairs[:, 1] - query_pairs[:, 0]).mean(0)
    return (d / np.linalg.norm(d))[:, None]


# Generic English/Vietnamese music-query pairs used to estimate the query-language
# direction. Deliberately separate from the evaluation queries in the notebooks,
# so the direction is not fitted on the test set; the plugin can ship these.
CALIBRATION_PAIRS_EN_VI = [
    ("songs for a road trip", "nhạc nghe khi đi phượt"),
    ("music for a rainy afternoon", "nhạc cho buổi chiều mưa"),
    ("songs to sing along with friends", "nhạc hát cùng bạn bè"),
    ("background music for a coffee shop", "nhạc nền cho quán cà phê"),
    ("songs about missing someone", "bài hát về nỗi nhớ một người"),
    ("happy summer songs", "nhạc mùa hè vui tươi"),
    ("music for studying late at night", "nhạc học bài khuya"),
    ("songs about growing up", "bài hát về tuổi trưởng thành"),
    ("party music for a birthday", "nhạc tiệc sinh nhật"),
    ("songs for a long drive at night", "nhạc lái xe đêm"),
    ("nostalgic songs from my childhood", "nhạc hoài niệm tuổi thơ"),
    ("songs about friendship", "bài hát về tình bạn"),
    ("music to cook dinner to", "nhạc nghe khi nấu ăn"),
    ("songs about chasing dreams", "bài hát về theo đuổi ước mơ"),
    ("slow dance songs", "nhạc khiêu vũ chậm"),
    ("songs for a morning run", "nhạc chạy bộ buổi sáng"),
    ("music for a quiet Sunday", "nhạc cho ngày chủ nhật yên bình"),
    ("songs about leaving home", "bài hát về xa nhà"),
    ("energetic songs to clean the house", "nhạc sôi động khi dọn nhà"),
    ("songs about first love", "bài hát về mối tình đầu"),
]
