# Research

Experiments that decide how the plugin searches a music library. Results and the reasoning behind them are in the
[project README](../README.md) and in each notebook's Findings section.

| Path | What it is |
|---|---|
| `notebooks/` | Notebooks 01–05, outputs kept so they render on GitHub |
| `src/playlist_lab/` | Code the notebooks import: Jellyfin client, text views, audio clips, language debiasing, search and metrics |
| `scripts/` | Audio clip cache, blind-judging pool and judging page, local demo |
| `data/judging/` | The judging pool and the owner's labels (used by notebook 04) |
| `data/cache/` | Local cache of lyrics, audio and embeddings (git-ignored) |

Run everything from this folder, with `.env` next to this file (copy `.env.example`).

## Try it

```bash
python scripts/demo_server.py      # then open http://127.0.0.1:8766
```

Type a theme in any language and listen to the part of each song that matched. The page also offers "more like this",
a language filter, the other search branches for comparison, and a language-balance slider.
