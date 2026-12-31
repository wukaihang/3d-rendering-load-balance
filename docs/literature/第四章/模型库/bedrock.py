"""Pin public STAC entries and fetch only verified swissBEDROCK3D tiles (©swisstopo)."""

import argparse
import csv
import hashlib
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLLECTION = "ch.swisstopo.geologie-swissbedrock"
API = f"https://data.geo.admin.ch/api/stac/v1/collections/{COLLECTION}/items"
TILES = HERE / "基岩瓦片.csv"


def check(ok, err):
    if not ok:
        raise ValueError(err)


def request(url, limit):
    check(url.startswith("https://data.geo.admin.ch/"), url)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=70) as stream:
                raw = stream.read(limit + 1)
            check(len(raw) <= limit, url)
            return raw
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def discover(path):
    rows = {}
    seen = set()
    url = API
    while url:
        check(url not in seen and url.split("?")[0] == API, "bad STAC pagination")
        seen.add(url)
        result = json.loads(request(url, 20_000_000))
        for obj in result["features"]:
            hit = re.fullmatch(r"geologie-swissbedrock_(\d{4})-(\d{4})", obj["id"])
            check(hit and obj["collection"] == COLLECTION, obj["id"])
            x, y = map(int, hit.groups())
            check((x, y) not in rows and x % 10 == y % 10 == 0, "tile index")
            name = obj["id"] + "_10_2056.tif"
            a = obj["assets"][name]
            check(a["gsd"] == 10 and a["proj:epsg"] == 2056, name)
            digest = a["file:checksum"].lower()
            check(re.fullmatch("1220[0-9a-f]{64}", digest), name)
            rows[x, y] = (
                x,
                y,
                obj["properties"]["datetime"],
                a["updated"],
                a["href"],
                digest[4:],
            )
        url = next((ln["href"] for ln in result["links"] if ln["rel"] == "next"), None)
    check(rows, "empty catalogue")
    with path.open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["east_km", "north_km", "date", "updated", "url", "sha256"])
        writer.writerows(rows[k] for k in sorted(rows))
    print("Selected", len(rows), "tiles from", len(seen), "pages", flush=True)


def tile_path(row, directory, fetch=False):
    key = f"geologie-swissbedrock_{int(row['east_km'])}-{int(row['north_km'])}"
    file = key + "_10_2056.tif"
    url = f"https://data.geo.admin.ch/{COLLECTION}/{key}/{file}"
    check(row["url"] == url, key)
    path = directory / file
    if not path.exists() and fetch:
        raw = request(url, 90_000_000)
        check(
            hashlib.sha256(raw).hexdigest() == row["sha256"],
            "STAC version changed for " + file,
        )
        with path.open("xb") as f:
            f.write(raw)
    with path.open("rb") as f:
        check(
            hashlib.file_digest(f, "sha256").hexdigest() == row["sha256"],
            "digest " + file,
        )
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument(
        "--discover", type=Path, help="write a separate new STAC inventory"
    )
    parser.add_argument("--fetch", action="store_true", help="retrieve missing files")
    args = parser.parse_args()
    if args.discover:
        discover(args.discover)
    with (args.discover or TILES).open() as f:
        rows = list(csv.DictReader(f))
    args.cache.mkdir(parents=True, exist_ok=True)
    total = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, path in enumerate(
            pool.map(lambda row: tile_path(row, args.cache, args.fetch), rows), 1
        ):
            total += path.stat().st_size
            if i % 25 == 0 or i == len(rows):
                print(i, "verified tiles,", total, "bytes", flush=True)


if __name__ == "__main__":
    main()
