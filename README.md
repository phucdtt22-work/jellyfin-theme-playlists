# Jellyfin Theme Playlists *(working title)*

> Type a theme such as *"late-night chill"*, *"nhạc buồn thất tình"* or *"gym hype with heavy bass"*, and get a playlist built from **your own** Jellyfin music library. Tracks are matched on what they **sound** like and what they are **about**.

**Status: research (Phase 0) complete, plugin not started.** This repository documents the experiments that test whether an open embedding model can build theme playlists and Instant Mixes from a real Jellyfin library, plus a local demo to try it. See [docs/ROADMAP.md](docs/ROADMAP.md).

---

## Why

Jellyfin can shuffle by genre or artist, but genres are coarse store labels (`Pop`, `Hip-Hop/Rap`) and say nothing about mood, activity or topic. Building a themed playlist by hand takes a long time in a large or multilingual library.

The idea is to embed every track into a vector space, once, using both its **audio** and its **text** (title, artist, style tags, lyrics). A theme query is then embedded into the same space and the nearest tracks are returned. Everything runs locally, next to the media server.

## Results at a glance

![Share of top-10 results that fit the theme, by search architecture, judged blind](docs/img/human_judgments_top10.png)

- **9 in 10 songs fit the theme.** Searching by the sound of a track, 95% of the top 10 fit the theme (88% clearly), against 53% (37%) for random songs from the same library.
- **The model hears the theme in raw audio.** Audio-only search beats title/artist/genre search (nDCG@10 0.90 vs 0.82) and is first or tied first in every evaluation.
- **2.3× better than random** at recovering the owner's own playlists from a one-line description, in English or Vietnamese.
- **A better Instant Mix than Jellyfin's.** From one seed song, 22% of the first 20 songs belong in the seed's playlist vs 14% for Jellyfin's built-in mix (better for 70% of seeds), with at most 3 songs per artist. No model runs at click time.
- **~20 ms per query** on an Apple M5 for 568 tracks, with no reranker.

<sub>One person's 568-track library (English, Vietnamese, Korean), 10 themes judged blind by the owner, 8 of the owner's playlists (457 seed songs for the mix). A sanity check, not a benchmark.</sub>

## Research notebooks

| Notebook | What it covers |
|---|---|
| [01 · Jellyfin API exploration](research/notebooks/01_jellyfin_api_exploration.ipynb) | Which endpoints and fields carry music meaning, how complete they are, lyrics coverage and languages, filtering out podcasts, existing playlists as ground truth |
| [02 · EmbeddingGemma 2: audio + metadata search](research/notebooks/02_embeddinggemma2_audio_metadata_search.ipynb) | What the model hears in raw audio, text vs audio vs fused retrieval benchmarked against real playlists, seeds, Matryoshka truncation, speed |
| [03 · Search architectures](research/notebooks/03_search_architectures.ipynb) | Metadata, lyrics, tags and audio crossed: early vs late fusion, learned weights, cross-modal feedback, graph smoothing, reranking, language debiasing |
| [04 · Blind human judgments](research/notebooks/04_human_judgments.ipynb) | 354 pooled tracks over 10 themes labelled 0/1/2 without knowing the source; checks whether the playlist benchmark told the truth |
| [05 · Instant Mix](research/notebooks/05_instant_mix.ipynb) | One seed song → a mix: 20 architectures against Jellyfin's built-in Instant Mix, with accuracy and artist variety |

### What we learned

- **EmbeddingGemma 2 hears more than tags say.** From raw audio alone it recognises the vocal language (93% zero-shot), groups songs by artist and production, and separates rap from sung music. It does **not** tell finer genres apart: it is a speech-and-sound encoder, not a music model.
- **Score audio by its best 30 s clip.** Three clips per track, keeping the best match, beat averaging them and beat every text branch.
- **Query language hijacks results.** A Vietnamese query returns up to 86% Vietnamese songs, an English one 0–3%, whatever the mood. Removing one "English→Vietnamese" direction from the query, estimated from 20 calibration pairs, fixes it and improves every branch.
- **Simple beats clever.** Early fusion, lyric chunking, style tags and learned weights add nothing reliable. Cross-encoder rerankers gained +0.2× at 8–25 s per query and were dropped.
- **Playlists mix theme with taste.** The fusion that won the playlist benchmark was only fourth under blind judging; audio search was top two in both, so it is the backbone.
- **Five example songs beat any description** (2.7×), which points to a "like these songs, but…" interface.
- **256-d vectors lose nothing** compared with 768-d: about 20 MB per 10k tracks.

## How it works (current design)

```mermaid
flowchart LR
    subgraph Jellyfin server
        API["REST API<br/>/Items · /Audio/{id}/Lyrics · /Playlists"]
        TX["Transcoder<br/>/Audio/{id}/stream.wav<br/>16 kHz mono"]
    end
    API -->|metadata, style tags, lyrics| TXT[Text document<br/>title · artist · genre · tags · lyrics]
    TX -->|3 × 30 s clips| AUD[Audio clips]
    TXT --> EG[EmbeddingGemma 2<br/>shared text–audio space]
    AUD --> EG
    EG --> IDX[(Two indexes<br/>text vectors · audio vectors)]
    Q[Theme query<br/>any language] --> EG2[EmbeddingGemma 2<br/>+ language debias] --> S{Search both<br/>in parallel}
    IDX --> S --> F[Rank fusion<br/>audio best clip + metadata] --> P[Playlist]
```

## Open questions

The results work but are far from perfect: some mixes and theme searches still feel random. Suspected bottlenecks, not yet tested:

- **The model is a general audio encoder, not a music model.** It recognises vocal language very well (93%) but genre poorly (52%), so nearest neighbours may follow voice and language more than tempo or energy. Next: compare a music model (CLAP, MERT, MusiCNN as used by AudioMuse-AI) on the same evaluation.
- **No explicit musical features.** Tempo, energy and brightness are not used directly.
- **Raw embedding space.** Centering, whitening or hubness correction were not tried.
- **No personal taste.** Playlists mix theme with taste; a small projection learned from the user's own playlists could close part of the gap.
- **No head-to-head with AudioMuse-AI** on the same library.
- **Language balance.** Full query-language debiasing over-corrects English queries (65–75% Vietnamese results for some); a partial setting looks better but is unmeasured.

## Repository layout

```
research/                         Phase 0: experiments (see research/README.md)
  notebooks/                      notebooks 01–05, outputs kept so they render on GitHub
  src/playlist_lab/               code the notebooks import
    jellyfin.py                   read-only Jellyfin REST client
    text.py                       track → text views, tag cleaning, lyrics, music filter
    audio.py                      server-side transcoding of 30 s clips
    language.py                   query-language debiasing
    search.py                     fusion, feedback, graph smoothing, metrics
  scripts/
    fetch_audio_clips.py          cache audio clips for the whole library (resumable)
    build_judging_pool.py         pool the top results of each architecture for blind judging
    judge_server.py               local page to label the pool (keyboard-driven)
    demo_server.py                local demo: theme search and Instant Mix
  data/judging/                   judging pool and labels
  data/cache/                     local cache (git-ignored: lyrics, audio, embeddings)
docs/
  ROADMAP.md                      phases and open ideas
  img/                            charts used in this README
```

## Reproduce

Requires Python 3.11+, a Jellyfin 10.9+ server with a music library, and a Hugging Face account.

```bash
cd research
python -m venv .venv && source .venv/bin/activate
pip install -e ".[notebooks]" "sentence-transformers[image,audio]" torchvision
cp .env.example .env   # fill in JELLYFIN_URL, JELLYFIN_API_KEY, HF_TOKEN
```

```bash
jupyter nbconvert --execute --inplace notebooks/01_jellyfin_api_exploration.ipynb
```

```bash
python scripts/fetch_audio_clips.py --workers 4
```

```bash
jupyter nbconvert --execute --inplace notebooks/02_embeddinggemma2_audio_metadata_search.ipynb notebooks/03_search_architectures.ipynb
```

Optional, to judge results yourself (opens a page at http://127.0.0.1:8765), then run notebook 04:

```bash
python scripts/build_judging_pool.py && python scripts/judge_server.py
```

Try the search and Instant Mix yourself (opens a page at http://127.0.0.1:8766):

```bash
python scripts/demo_server.py
```

Everything against the server is read-only. Audio clips are transcoded by Jellyfin, so the original files never leave it.

## Data and privacy

- The notebooks show track titles and artists from the author's library. They never print lyrics, which are copyrighted, and never print server URLs, user names or keys.
- The judging page and pool stay local; `data/` holds your labels.
- `.env` and `data/cache/` (lyrics, audio clips, embeddings) are git-ignored.

## Licence

[GPL-3.0](LICENSE). You may use, study, change and share this code, including commercially, but anything you distribute that is built on it must be released under the GPL-3.0 with its source. Jellyfin plugins must be GPL-compatible, and the future plugin will use the same licence.
