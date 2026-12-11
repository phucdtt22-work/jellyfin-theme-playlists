# Roadmap

The project is built in phases. Each phase ends with something that can be shown and evaluated, and its results decide the next one.

## Phase 0: Research (done)

Goal: find out whether a small open embedding model can turn a free-text theme into a good playlist from a real Jellyfin library, and which signals matter.

- [x] Map the Jellyfin REST API for music: items, albums, artists, lyrics, playlists, user data (notebook 01)
- [x] Measure data coverage on a real library (568 music tracks, multilingual; podcasts filtered out)
- [x] Turn the user's existing playlists into an evaluation set (8 themed playlists)
- [x] Fetch 16 kHz audio clips server-side through Jellyfin's transcoder (`scripts/fetch_audio_clips.py`)
- [x] EmbeddingGemma 2: audio-only, text-only and fused search, benchmarked against the playlists (notebook 02)
- [x] Found and corrected query-language bias (query-only debiasing)
- [x] Write up findings (notebook 02, README)
- [x] Search architectures: fusion, feedback, graph, learned weights, reranking (notebook 03)
- [x] Blind human judgments of 10 themes (notebook 04)
- [x] Instant Mix from one seed song vs Jellyfin's built-in mix (notebook 05)
- [x] Local demo page for theme search and Instant Mix
- [ ] Follow-ups: music-specific model vs EmbeddingGemma 2, head-to-head with AudioMuse-AI, CPU indexing speed, partial language debiasing, taste learned from playlists
- [ ] Pick the architecture (decision record in `docs/`)

## Phase 1: Prototype service

- Python indexing service: embed new and changed tracks (audio clips and text), store the vectors (SQLite with a vector extension, or a flat `.npy` file at this scale)
- `POST /playlist {theme, size, seeds?}` → ranked track ids
- CLI and a small web demo; evaluation harness in CI so changes are compared against the benchmark

## Phase 2: Jellyfin plugin

- C# plugin (.NET, the Jellyfin plugin template): settings page, a "Create playlist from theme" action, scheduled task for incremental indexing
- Inference: call the Phase 1 service at first; evaluate ONNX Runtime in-process later
- Creates a real Jellyfin playlist through the server API

## Phase 3: Open source release

- Licence (GPL-2.0-compatible, as required for Jellyfin plugins), contribution guide, plugin repository manifest
- Docker image for the indexing service
- Documentation for running on typical home-server hardware (CPU only)

## Ideas to explore (could become the standout feature)

- **Language-fair search**: debias by default, language as an explicit filter (first evidence in notebook 02)
- **Hybrid query = description + seed songs**: "like these 3 songs, but calmer"
- **Playlist continuation**: extend an existing playlist with songs that sound and read like it
- **Explainable picks**: show why each track was chosen (audio match, lyric theme, style tag)
- **Mood arcs**: order a playlist along an energy curve (warm-up → peak → cool-down) using audio embeddings
