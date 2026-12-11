# Research

Experiments that decide how the plugin searches a music library. Results and the reasoning behind them are in the
[project README](../README.md) and in each notebook's Findings section.

| Path | What it is |
|---|---|
| `notebooks/` | Notebooks 01–04, outputs kept so they render on GitHub |
| `src/playlist_lab/` | Code the notebooks import: Jellyfin client, text views, audio clips, language debiasing, search and metrics |
| `scripts/` | Audio clip cache, blind-judging pool and judging page |
| `data/judging/` | The judging pool and the owner's labels (used by notebook 04) |
| `data/cache/` | Local cache of lyrics, audio and embeddings (git-ignored) |

Run everything from this folder, with `.env` next to this file (copy `.env.example`).
