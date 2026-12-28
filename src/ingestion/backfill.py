from datetime import datetime, timedelta, timezone
from pathlib import Path
import time
import pandas as pd
import requests

ALGOLIA_URL = "https://hn.algolia.com/api/v1/search_by_date"


def fetch_window(start_ts: int, end_ts: int, pause_s: float = 0.2) -> list[dict]:
    # Paginate inside a narrow timestamp window to stay under Algolia's hit cap
    rows: list[dict] = []
    page = 0

    while True:
        params = {
            "tags": "story",
            "hitsPerPage": 1000,
            "page": page,
            "numericFilters": f"created_at_i>={start_ts},created_at_i<{end_ts}",
        }
        response = requests.get(ALGOLIA_URL, params=params, timeout=30)
        response.raise_for_status()
        payload = response.json()

        hits = payload.get("hits", [])
        if not hits:
            break

        for hit in hits:
            created_at_i = hit.get("created_at_i")
            rows.append(
                {
                    "object_id": str(hit.get("objectID")),
                    "created_at_i": created_at_i,
                    "created_at": (
                        datetime.fromtimestamp(created_at_i, tz=timezone.utc).isoformat()
                        if created_at_i is not None
                        else None
                    ),
                    "title": hit.get("title"),
                    "url": hit.get("url"),
                    "author": hit.get("author"),
                    "points": hit.get("points"),
                    "num_comments": hit.get("num_comments"),
                }
            )

        nb_pages = payload.get("nbPages", 0)
        page += 1
        if page >= nb_pages:
            break

        time.sleep(pause_s)

    return rows


def run_backfill(days: int = 90, step_hours: int = 6, output_path: str = "data/raw/hn_90d.parquet") -> Path:
    now = datetime.now(timezone.utc)
    start = now - timedelta(days=days)

    all_rows: list[dict] = []
    cursor = start
    step = timedelta(hours=step_hours)

    while cursor < now:
        window_end = min(cursor + step, now)
        window_rows = fetch_window(int(cursor.timestamp()), int(window_end.timestamp()))
        all_rows.extend(window_rows)
        print(f"{cursor.isoformat()} -> {window_end.isoformat()} : {len(window_rows)} stories")
        cursor = window_end

    df = pd.DataFrame(all_rows).drop_duplicates(subset=["object_id"]).sort_values("created_at_i")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"Saved {len(df)} unique stories to {out}")
    return out


if __name__ == "__main__":
    run_backfill()
