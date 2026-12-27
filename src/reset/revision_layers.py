"""Planar area and overlap of the four script-controlled layer footprints."""

import csv
import sys
from pathlib import Path

import numpy as np

models = Path(sys.argv[1])
out = Path(sys.argv[2])
with (out / "layers.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        [
            "model",
            "label",
            "group",
            "name",
            "area_km2",
            "iou_A",
            "iou_B",
            "iou_C",
            "iou_D",
        ]
    )
    for model, directory in [("REGIS", models), ("DGM", models / "dgm")]:
        with (directory / "layers.csv").open() as stream:
            layers = [
                row for row in csv.DictReader(stream) if int(row["quads"]) >= 100000
            ][:4]
        loc = np.memmap(directory / "cells.bin", dtype="<u4", mode="r").reshape(-1, 5)[
            :, 0
        ]
        size = 2800 * 3250
        masks = np.zeros((4, size), bool)
        for start in range(0, len(loc), 2000000):
            indices = loc[start : start + 2000000]
            groups = indices // size + 1
            for mask, row in zip(masks, layers):
                mask[indices[groups == int(row["group"])] % size] = True
        for label, row, mask in zip("ABCD", layers, masks):
            assert mask.sum() == int(row["quads"])
            w.writerow(
                [
                    model,
                    label,
                    row["group"],
                    row["layer"],
                    round(mask.sum() * 0.01, 2),
                    *(round((mask & b).sum() / (mask | b).sum(), 6) for b in masks),
                ]
            )
