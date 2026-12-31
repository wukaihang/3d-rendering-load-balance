"""Build disjoint geologic scene windows for the Chapter 3 renderer (©swisstopo)."""

import argparse
import csv
import hashlib
import io
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import tifffile
from bedrock import HERE, TILES, check, tile_path

ROOT = HERE.parents[2]
GEO = ROOT / "ch3/data/GeoMol17"
DX, DY = 2800, 3250
X0, Y0 = 2485410.23922, 1297524.83672


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_layer(pair):
    directory, row = pair
    cx, cy = float(row.get("x0", X0)), float(row.get("y0", Y0))
    expected_shape = {"omm": (10867, 16819), "usm": (13385, 22346)}.get(
        row["id"].split("_")[-1], (18789, 28882)
    )
    path = directory / Path(row["url"]).name
    check(digest(path) == row["sha256"], path)
    with zipfile.ZipFile(path) as z:
        (tif,) = [name for name in z.namelist() if name.lower().endswith(".tif")]
        (tfw,) = [name for name in z.namelist() if name.lower().endswith(".tfw")]
        w = list(map(float, z.read(tfw).split()))
        check(np.allclose(w, [10, 0, 0, -10, cx, cy], atol=1e-4, rtol=0), tfw)
        with io.BytesIO(z.read(tif)) as f, tifffile.TiffFile(f) as t:
            p = t.pages[0]
            check(p.shape == expected_shape and p.dtype == np.dtype("<f4"), tif)
            check(tuple(p.tags[33550].value[:2]) == (10, 10), tif)
            check(
                np.allclose(
                    p.tags[33922].value[3:5], [cx - 5, cy + 5], atol=1e-4, rtol=0
                ),
                tif,
            )
            check(float(p.tags[42113].value) < -1e30, tif)
            raw = p.asarray(maxworkers=2)
            raw[~np.isfinite(raw) | (raw <= -1e30)] = np.nan
            print("Verified", tif, flush=True)
            return raw


def bem(row, directory):
    path = tile_path(row, directory)
    x, y = int(row["east_km"]), int(row["north_km"])
    with tifffile.TiffFile(path) as t:
        p = t.pages[0]
        check(p.shape == (1000, 1000, 11) and p.dtype == np.dtype("<f4"), path)
        check(t.geotiff_metadata["ProjectedCSTypeGeoKey"] == 2056, path)
        check(t.geotiff_metadata["GTRasterTypeGeoKey"] == 1, path)
        check(tuple(p.tags[33550].value[:2]) == (10, 10), path)
        check(tuple(p.tags[33922].value[3:5]) == (x * 1000, (y + 10) * 1000), path)
        meta = ElementTree.fromstring(p.tags[42112].value)
        check(meta.findtext("./Item[@sample='0'][@role='description']") == "BEM", path)
        check(float(p.tags[42113].value) == -9999, path)
        tile = p.asarray(maxworkers=2)[::-1, :, 0].copy()
    tile[tile == -9999] = np.nan
    return tile


def quad_masks(planes):
    masks = []
    for z in planes:
        check(np.nanmax(np.abs(z), initial=0) < 20000, "invalid height")
        v = np.isfinite(z)
        masks.append(v[1:, 1:] & v[1:, :-1] & v[:-1, 1:] & v[:-1, :-1])
    return np.stack(masks, axis=1)


def pack(planes, mask, path=None):
    """Match the original (south-to-north row, horizon, column) ordering."""
    h, w = planes[0].shape
    xo, yo = (DX - w) // 2, (DY - h) // 2
    check(xo >= 0 and yo >= 0, "input larger than renderer grid")
    z = np.stack(planes)
    z *= np.float32(10)
    sha = hashlib.sha256()
    stream = path.open("xb") if path else None
    try:
        for i in range(0, h - 1, 128):
            y, layer, x = np.nonzero(mask[i : i + 128])
            y += i
            cells = np.empty((len(x), 5), dtype="<f4")
            cells.view("<u4")[:, 0] = (DY * layer + y + yo) * DX + x + xo
            for k, (dx, dy) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1)), 1):
                cells[:, k] = z[layer, y + dy, x + dx]
            sha.update(cells)
            if stream:
                stream.write(cells)
    finally:
        if stream:
            stream.close()
    if path:
        check(path.stat().st_size == 20 * int(mask.sum()), path)
    return sha.hexdigest()


def add_model(
    rows, key, family, quads, sha, sw_x="", sw_y="", width=DX, height=DY, layers=""
):
    cells = 20 * quads
    bounds = 28 * ((quads + 127) // 128)
    rows.append(
        {
            "model": key,
            "source": family,
            "sw_x": sw_x,
            "sw_y": sw_y,
            "width": width,
            "height": height,
            "quads_per_layer": layers,
            "quads": quads,
            "triangles": 2 * quads,
            "cell_bytes": cells,
            "box_bytes": bounds,
            "static_bytes": cells + bounds,
            "sha256": sha,
        }
    )


def swiss(rows, out, directory):
    with (GEO / "layers.csv").open() as f:
        layers = [r["layer"] for r in csv.DictReader(f)]
    with (GEO / "sources.csv").open() as f:
        items = {r["id"].split("hoehe_")[1]: r for r in csv.DictReader(f)}
    check(len(layers) == len(items) == 7, "unexpected horizons")
    with ThreadPoolExecutor(max_workers=2) as pool:
        maps = list(pool.map(read_layer, [(directory, items[key]) for key in layers]))

    def window(x, y):
        return [r[y : y + DY, x : x + DX][::-1] for r in maps]

    control = window(10059, 8128)
    check(
        pack(control, quad_masks(control))
        == (GEO / "geometry.sha256").read_text().split()[0],
        "failed G0 regression against original packed geometry",
    )
    print("G0 matches Chapter 3", flush=True)
    total = 0
    for y in range(0, maps[0].shape[0] - 1, DY - 1):
        for x in range(0, maps[0].shape[1] - 1, DX - 1):
            planes = window(x, y)
            h, w = planes[0].shape
            mask = quad_masks(planes)
            counts = mask.sum(axis=(0, 2))
            total += int(counts.sum())
            if (counts >= 100000).sum() < 4:
                continue
            key = f"G_{x // (DX - 1):02d}_{y // (DY - 1):02d}"
            sha = pack(planes, mask, out / f"{key}.bin")
            add_model(
                rows,
                key,
                "GeoMol17",
                int(counts.sum()),
                sha,
                round(X0 + 10 * x, 5),
                round(Y0 - 10 * (y + h - 1), 5),
                w,
                h,
                "|".join(map(str, counts)),
            )
            print(key, int(counts.sum()), flush=True)
    check(total == 972995901, "GeoMol17 quad count changed")


def molasse(rows, out, directory):
    with (GEO / "catalog.csv").open() as f:
        items = {r["id"].split("hoehe_")[1]: r for r in csv.DictReader(f)}
    for family, expected in (("OMM", 42720765), ("USM", 72454585)):
        item = items["top_" + family.lower()]
        z = read_layer((directory, item))
        total = 0
        for y in range(0, z.shape[0] - 1, DY - 1):
            for x in range(0, z.shape[1] - 1, DX - 1):
                piece = z[y : y + DY, x : x + DX][::-1]
                h, w = piece.shape
                mask = quad_masks([piece])
                n = int(mask.sum())
                total += n
                if n < 100000:
                    continue
                key = f"{family}_{x // (DX - 1):02d}_{y // (DY - 1):02d}"
                sha = pack([piece], mask, out / f"{key}.bin")
                add_model(
                    rows,
                    key,
                    family,
                    n,
                    sha,
                    round(float(item["x0"]) + 10 * x, 5),
                    round(float(item["y0"]) - 10 * (y + h - 1), 5),
                    w,
                    h,
                    str(n),
                )
        check(total == expected, family)


def bedrock(rows, out, directory):
    tiles = defaultdict(list)
    with TILES.open() as f:
        for row in csv.DictReader(f):
            x, y = int(row["east_km"]), int(row["north_km"])
            tiles[(2530 + (x - 2530) // 20 * 20, 1140 + (y - 1140) // 30 * 30)].append(
                row
            )
    for (east, north), items in sorted(tiles.items()):
        z = np.full((3000, 2000), np.nan, dtype="<f4")
        seen = set()
        for row in items:
            x, y = int(row["east_km"]), int(row["north_km"])
            check((x, y) not in seen, "overlapping tiles")
            seen.add((x, y))
            i, j = (y - north) * 100, (x - east) * 100
            z[i : i + 1000, j : j + 1000] = bem(row, directory)
        mask = quad_masks([z])
        n = int(mask.sum())
        if n < 100000:
            continue
        key = f"B_{east}_{north}"
        sha = pack([z], mask, out / f"{key}.bin")
        add_model(
            rows,
            key,
            "BEM",
            n,
            sha,
            east * 1000 + 5,
            north * 1000 + 5,
            2000,
            3000,
            str(n),
        )
        print(key, n, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geomol", type=Path)
    parser.add_argument("bedrock", type=Path)
    parser.add_argument(
        "out", type=Path, help="new directory, allow 27 GB for derived geometry"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    hashes = (ROOT / "ch3/results/validation/freeze/models.sha256").read_text().splitlines()
    for i, (model, count) in enumerate([("REGIS", 83769368), ("DGM", 34869844)]):
        add_model(rows, model, model, count, hashes[i].split()[0])
    swiss(rows, args.out, args.geomol)
    molasse(rows, args.out, args.geomol)
    bedrock(rows, args.out, args.bedrock)
    check(len({r["sha256"] for r in rows}) == len(rows), "duplicated geometry")
    with (args.out / "models.csv").open("x") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for src in ["REGIS", "DGM", "GeoMol17", "OMM", "USM", "BEM", "all"]:
        data = [r for r in rows if src == "all" or r["source"] == src]
        print(
            src,
            len(data),
            {
                k: sum(r[k] for r in data)
                for k in ("quads", "triangles", "static_bytes")
            },
        )


if __name__ == "__main__":
    main()
