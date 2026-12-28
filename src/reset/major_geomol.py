"""Export an LV95 clip of co-registered 10 m GeoMol17 horizon rasters, ©swisstopo.

The source ZIPs and packed geometry are intentionally external. This script
does not request the network unless --fetch is specified. Ignore the TIFF
overview. Original grid values are used directly, with no interpolation.
"""

from pathlib import Path
import hashlib, csv, argparse, io, shutil, urllib.request, zipfile
import numpy as np
import tifffile

ORDER = (
    "top_omm",
    "top_usm",
    "basis_kaenozoikum",
    "top_kreide",
    "top_oberer_malm",
    "top_unterer_malm",
    "top_dogger",
    "top_lias",
    "top_keuper",
    "top_muschelkalk",
    "basis_mesozoikum",
)
CENTRE = 2600000, 1200000
DX, DY = 2800, 3250
WINDOWS = {"G0": (10059, 8128), "G1": (6059, 9628), "G2": (14059, 6628)}
PREFLIGHT = Path("docs/第三章小论文/预审/留出窗口预检.csv")


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verified(item, source, fetch):
    path = source / Path(item["url"]).name
    if not path.is_file() and fetch:
        source.mkdir(parents=True, exist_ok=True)
        if not item["url"].startswith("https://data.geo.admin.ch/ch.swisstopo.geologie-geomol_hoehe_"):
            raise ValueError("unexpected source domain")
        tmp = path.with_suffix(".download")
        with urllib.request.urlopen(item["url"], timeout=300) as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 20)
        if digest(tmp) != item["sha256"]:
            raise ValueError("archive version changed: " + str(path))
        tmp.rename(path)
    if not path.is_file() or path.stat().st_size != int(item["zip_bytes"]) or digest(path) != item["sha256"]:
        raise ValueError("missing or changed archive: " + str(path))
    return path


def crop(path, window="G0"):
    with zipfile.ZipFile(path) as z:
        (tif,) = [x for x in z.namelist() if x.lower().endswith(".tif")]
        (tfw,) = [x for x in z.namelist() if x.lower().endswith(".tfw")]
        w = list(map(float, z.read(tfw).split()))
        assert w[:4] == [10, 0, 0, -10]
        # TIFF offsets are far apart. Read a single member once rather than
        # repeatedly seeking and inflating the large ZIP member.
        with io.BytesIO(z.read(tif)) as f, tifffile.TiffFile(f) as t:
            p = t.pages[0]
            assert p.ndim == 2 and p.dtype == np.dtype("<f4")
            assert tuple(p.tags[33550].value[:2]) == (10, 10)
            origin = p.tags[33922].value[3:5]
            assert abs(origin[0] + 5 - w[4]) < 1e-4 and abs(origin[1] - 5 - w[5]) < 1e-4
            # The invalid sentinel in GDAL_NODATA may differ from the actual
            # float32 sentinel by one ULP. Neither is a physical elevation.
            assert float(p.tags[42113].value) < -1.0e30
            x0, y0 = WINDOWS[window]
            if window == "G0":
                assert x0 == round((CENTRE[0] - w[4]) / 10) - DX // 2
                assert y0 == round((w[5] - CENTRE[1]) / 10) - (DY - 1 - DY // 2)
            assert x0 >= 0 and y0 >= 0 and x0 + DX <= p.shape[1] and y0 + DY <= p.shape[0]
            sw_x = w[4] + 10 * x0
            sw_y = w[5] - 10 * (y0 + DY - 1)
            raw = p.asarray(maxworkers=2)
            values = raw[y0 : y0 + DY, x0 : x0 + DX][::-1].copy()
            return values, sw_x, sw_y, tif, x0, y0


def export(source, manifest, out, fetch, window="G0", preflight=PREFLIGHT):
    if window not in WINDOWS:
        raise ValueError("unknown GeoMol17 window")
    checked = {}
    if window != "G0":
        with preflight.open(encoding="utf-8-sig") as f:
            checked = {r["原图层"]: r for r in csv.DictReader(f) if r["窗口"] == window}
    with manifest.open() as f:
        records = {r["id"].split("geomol_hoehe_")[1]: r for r in csv.DictReader(f)}
    assert set(records) <= set(ORDER) and len(records) >= 4
    if window != "G0" and set(checked) != set(records):
        raise ValueError("incomplete window preflight")
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(manifest, out / "sources.csv")
    (out / "window.txt").write_text(f"{window} {WINDOWS[window][0]} {WINDOWS[window][1]} {DX} {DY}\n")
    rows = [[] for _ in range(DY)]
    origin = None
    with (out / "layers.csv").open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "group",
                "layer",
                "member",
                "col",
                "row",
                "sw_x",
                "sw_y",
                "points",
                "quads",
                "min_m",
                "max_m",
                "source_sha256",
            ]
        )
        for layer, key in enumerate(k for k in ORDER if k in records):
            item = records[key]
            path = verified(item, source, fetch)
            z, xo, yo, member, x0, y0 = crop(path, window)
            if checked:
                row = checked[key]
                actual = hashlib.sha256(z.astype("<f4", copy=False).tobytes()).hexdigest()
                if (
                    actual != row["原始窗口南向北行序小端FP32_SHA256"]
                    or item["sha256"] != row["源ZIP_SHA256"]
                    or (x0, y0) != (int(row["零起始列"]), int(row["零起始行"]))
                ):
                    raise ValueError("window identity mismatch: " + key)
            if origin is None:
                origin = (xo, yo)
            assert np.allclose(origin, (xo, yo), rtol=0, atol=1.0e-4), (origin, xo, yo)
            valid = np.isfinite(z) & (z > -1.0e30)
            assert (np.abs(z[valid]) < 20000).all()
            low = float(z[valid].min()) if valid.any() else ""
            high = float(z[valid].max()) if valid.any() else ""
            # Multiply all physical lengths by ten. The renderer uses a
            # fixed 100-unit increment; the source grid is 10 m in both axes.
            z[valid] *= np.float32(10)
            n = 0
            for y in range(DY - 1):
                x = np.flatnonzero(valid[y, :-1] & valid[y, 1:] & valid[y + 1, :-1] & valid[y + 1, 1:])
                if not x.size:
                    continue
                q = np.empty((x.size, 5), dtype="<f4")
                q.view("<u4")[:, 0] = (layer * DY + y) * DX + x
                for j, (u, v) in enumerate([(0, 0), (1, 0), (1, 1), (0, 1)], 1):
                    q[:, j] = z[y + v, x + u]
                n += len(x)
                rows[y].append(q)
            if checked and (n, int(valid.sum())) != (int(row["有效四边形"]), int(row["有效格点"])):
                raise ValueError("window population mismatch: " + key)
            writer.writerow(
                [layer + 1, key, member, x0, y0, xo, yo, int(valid.sum()), n, low, high, item["sha256"]]
            )
            f.flush()
            print(key, int(valid.sum()), n, low, high, flush=True)
    with (out / "cells.bin").open("xb") as f:
        for row in rows:
            if row:
                np.concatenate(row).tofile(f)
    hashes = [f"{digest(out / name)}  {name}\n" for name in ("cells.bin", "layers.csv")]
    (out / "geometry.sha256").write_text("".join(hashes))
    print("triangles", (out / "cells.bin").stat().st_size // 10, *hashes)
    expected = manifest.parent / ("geometry.sha256" if window == "G0" else window + ".sha256")
    if window == "G0" and not expected.exists():
        raise ValueError("missing original G0 digest")
    if expected.exists() and expected.read_text() != "".join(hashes):
        raise ValueError("export failed frozen digest check")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--manifest", type=Path, default=Path("data/GeoMol17/sources.csv"))
    ap.add_argument("--window", choices=WINDOWS, default="G0")
    ap.add_argument("--preflight", type=Path, default=PREFLIGHT)
    ap.add_argument("--fetch", action="store_true", help="retrieve missing swisstopo archives")
    opt = ap.parse_args()
    export(opt.source, opt.manifest, opt.out, opt.fetch, opt.window, opt.preflight)
