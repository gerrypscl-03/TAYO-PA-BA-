"""mapillary_fetch.py - download street-level frames via Mapillary API v4."""
import argparse
import csv
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import requests

# ---------------- CONFIG ----------------
API_URL = "https://graph.mapillary.com/images"
TOKEN_ENV = "MAPILLARY_TOKEN"
IMAGE_FIELD = "thumb_2048_url"
FIELDS = ["id", "captured_at", "compass_angle", "geometry",
          "is_pano", "sequence", "creator", IMAGE_FIELD]
CELL_DEG = 0.009          # bbox cell size; lower it if the API rejects the box
PAGE_LIMIT = 2000         # max results per request
DEFAULT_SPACING_M = 15    # min distance between kept frames in a sequence
DEFAULT_OUT = "data/raw/mapillary"
TIMEOUT_S = 30
MAX_RETRIES = 4
BACKOFF_S = 2
PAUSE_S = 0.2             # politeness delay between requests
EARTH_R_M = 6_371_000
LICENSE = "CC BY-SA 4.0"
RETRY_CODES = {429, 500, 502, 503, 504}
# ----------------------------------------


def http_get(session, url, params=None):
    for attempt in range(MAX_RETRIES):
        r = session.get(url, params=params, timeout=TIMEOUT_S)
        if r.status_code == 200:
            return r
        if r.status_code in RETRY_CODES:
            time.sleep(BACKOFF_S * 2 ** attempt)
            continue
        break
    r.raise_for_status()
    return r


def grid_cells(west, south, east, north, step):
    lon = west
    while lon < east:
        lat = south
        while lat < north:
            yield (lon, lat, min(lon + step, east), min(lat + step, north))
            lat += step
        lon += step


def haversine_m(a, b):
    (lon1, lat1), (lon2, lat2) = a, b
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_R_M * math.asin(math.sqrt(h))


def fetch_cell(session, token, bbox):
    params = {
        "access_token": token,
        "fields": ",".join(FIELDS),
        "bbox": ",".join(f"{v:.6f}" for v in bbox),
        "limit": PAGE_LIMIT,
    }
    data = http_get(session, API_URL, params).json().get("data", [])
    if len(data) >= PAGE_LIMIT:
        print(f"  warning: cell {bbox} hit the {PAGE_LIMIT} cap; lower CELL_DEG")
    return data


def thin_by_spacing(records, spacing_m):
    by_seq = defaultdict(list)
    for r in records:
        by_seq[r["sequence"]].append(r)
    kept = []
    for items in by_seq.values():
        items.sort(key=lambda r: r["captured_at"])
        last = None
        for r in items:
            pt = tuple(r["geometry"]["coordinates"])
            if last is None or haversine_m(last, pt) >= spacing_m:
                kept.append(r)
                last = pt
    return kept


def download(session, rec, out_dir):
    path = out_dir / f"{rec['id']}.jpg"
    if not path.exists():
        path.write_bytes(http_get(session, rec[IMAGE_FIELD]).content)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bbox", nargs=4, type=float, required=True,
                    metavar=("W", "S", "E", "N"))
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--spacing", type=float, default=DEFAULT_SPACING_M)
    ap.add_argument("--max-images", type=int, default=0, help="0 = no cap")
    args = ap.parse_args()

    token = os.environ.get(TOKEN_ENV)
    if not token:
        sys.exit(f"Set {TOKEN_ENV} first.")

    out_dir = Path(args.out)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    found = {}
    cells = list(grid_cells(*args.bbox, CELL_DEG))
    for i, cell in enumerate(cells, 1):
        for rec in fetch_cell(session, token, cell):
            if not rec.get("is_pano") and rec.get("sequence") and rec.get(IMAGE_FIELD):
                found[rec["id"]] = rec
        print(f"cell {i}/{len(cells)}: {len(found)} unique non-pano images")
        time.sleep(PAUSE_S)

    kept = thin_by_spacing(list(found.values()), args.spacing)
    if args.max_images:
        kept = kept[:args.max_images]
    print(f"kept {len(kept)} of {len(found)} after {args.spacing} m thinning")

    rows = []
    for i, rec in enumerate(kept, 1):
        try:
            path = download(session, rec, img_dir)
        except requests.RequestException as e:
            print(f"  skip {rec['id']}: {e}")
            continue
        lon, lat = rec["geometry"]["coordinates"]
        rows.append({
            "id": rec["id"], "sequence": rec["sequence"],
            "captured_at": rec["captured_at"], "lon": lon, "lat": lat,
            "compass_angle": rec.get("compass_angle"),
            "creator": (rec.get("creator") or {}).get("username"),
            "license": LICENSE, "file": str(path),
        })
        if i % 25 == 0:
            print(f"  downloaded {i}/{len(kept)}")
        time.sleep(PAUSE_S)

    meta = out_dir / "metadata.csv"
    with meta.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["id"])
        w.writeheader()
        w.writerows(rows)
    print(f"done: {len(rows)} images, metadata -> {meta}")


if __name__ == "__main__":
    main()