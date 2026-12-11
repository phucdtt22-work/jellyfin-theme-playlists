"""Minimal read-only Jellyfin REST client used by the research notebooks.

Only the endpoints needed to build a music catalogue are wrapped. Everything is
read-only: this module never creates, edits or deletes anything on the server.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import requests

# Fields requested from /Items. Jellyfin returns a trimmed object unless asked.
TRACK_FIELDS = [
    "Genres", "Tags", "Overview", "People", "ProductionYear", "PremiereDate",
    "Studios", "ProviderIds", "MediaStreams", "Path", "DateCreated", "UserData",
    "Container", "SortName",
]


@dataclass
class JellyfinClient:
    base_url: str
    api_key: str
    user_id: str | None = None
    timeout: int = 30
    session: requests.Session = field(default_factory=requests.Session, repr=False)

    @classmethod
    def from_env(cls) -> "JellyfinClient":
        client = cls(
            base_url=os.environ["JELLYFIN_URL"].rstrip("/"),
            api_key=os.environ["JELLYFIN_API_KEY"],
            user_id=os.environ.get("JELLYFIN_USER_ID") or None,
        )
        if not client.user_id:
            client.user_id = client._default_user_id()
        return client

    def __post_init__(self) -> None:
        self.session.headers.update({
            # Jellyfin's documented auth header; the token is an API key.
            "Authorization": f'MediaBrowser Token="{self.api_key}"',
            # Some reverse proxies (e.g. Cloudflare) reject the default python UA.
            "User-Agent": "jellyfin-playlist-lab/0.1",
        })

    # --- low level ---------------------------------------------------------
    def get(self, path: str, **params) -> dict | list:
        params = {k: v for k, v in params.items() if v is not None}
        r = self.session.get(f"{self.base_url}{path}", params=params, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def _default_user_id(self) -> str:
        users = self.get("/Users")
        admins = [u for u in users if u.get("Policy", {}).get("IsAdministrator")]
        return (admins or users)[0]["Id"]

    # --- catalogue ---------------------------------------------------------
    def server_info(self) -> dict:
        return self.get("/System/Info")

    def views(self) -> list[dict]:
        return self.get(f"/Users/{self.user_id}/Views")["Items"]

    def count(self, item_type: str) -> int:
        return self.get("/Items", userId=self.user_id, IncludeItemTypes=item_type,
                        Recursive="true", Limit=0)["TotalRecordCount"]

    def items(self, item_type: str, fields: list[str] | None = None, page_size: int = 500) -> list[dict]:
        """All items of one type, paged."""
        out, start = [], 0
        while True:
            page = self.get("/Items", userId=self.user_id, IncludeItemTypes=item_type,
                            Recursive="true", Fields=",".join(fields or []),
                            StartIndex=start, Limit=page_size, SortBy="SortName")
            out += page["Items"]
            start += page_size
            if start >= page["TotalRecordCount"]:
                return out

    def tracks(self) -> list[dict]:
        return self.items("Audio", TRACK_FIELDS)

    def lyrics(self, item_id: str) -> list[dict] | None:
        try:
            return self.get(f"/Audio/{item_id}/Lyrics").get("Lyrics")
        except requests.HTTPError:
            return None

    def lyrics_many(self, item_ids: list[str], workers: int = 8) -> dict[str, list[dict] | None]:
        with ThreadPoolExecutor(workers) as pool:
            return dict(zip(item_ids, pool.map(self.lyrics, item_ids)))

    def playlist_items(self, playlist_id: str) -> list[dict]:
        return self.get(f"/Playlists/{playlist_id}/Items", userId=self.user_id)["Items"]

    def instant_mix(self, item_id: str, limit: int = 100) -> list[str]:
        """Track ids of Jellyfin's built-in Instant Mix for a seed item, in the order the server returns them."""
        res = self.get(f"/Items/{item_id}/InstantMix", userId=self.user_id, limit=limit)
        return [it["Id"] for it in res["Items"]]
