"""Fixed plans. Holdout never reads measured timings."""

import math
import csv
from pathlib import Path
import sys
from major_states import HOLDOUT

STATES = ["", "H1", "H1|F30", "H1|F30|F38", "F30|F38|M1", "M1"]


def build(dst, kind):
    with (dst / (kind + ".txt")).open("x") as cases, (dst / (kind + ".csv")).open("x") as f:
        writer = csv.writer(f, lineterminator="\n")

        def case(name, zoom, dwell, angles=(213, 250), el=57, phase=0, reverse=False, length=180, rate=5):
            print(name, zoom, length, file=cases)
            for i in range(length):
                view = i // dwell
                idx = (4 - i // rate if reverse else i // rate) % 6
                writer.writerow(
                    [
                        name,
                        "W6",
                        i,
                        view,
                        i % dwell,
                        "edit" if i % dwell else "new_view",
                        angles[view % len(angles)],
                        el,
                        "1|2|0.2",
                        0.59 + 0.23 * math.sin(2 * math.pi * (i + phase) / 60),
                        STATES[idx],
                        0,
                        0,
                    ]
                )

        if kind == "holdout":
            for z in [1, 4]:
                for d in HOLDOUT:
                    case(f"h{z}d{d}", z, d, (167, 298), 48, 13, True)
        elif kind == "height":
            # A fresh test, disjoint from all earlier training and rankings.
            for label, angles, el in [("a", (121, 319), 54), ("b", (304, 66), 27)]:
                for z in [1, 4]:
                    for d in [1, 2, 5, 10, 15, 30, 45, 90]:
                        case(f"{label}{z}d{d}", z, d, angles, el, 19, True)
        elif kind == "normals":
            # Keep camera, geometry, projection and hide schedule identical.
            # The open case tests the cost of a rejection test with no rejects.
            for z in [1, 4]:
                for angle in [213, 250]:
                    for mode in ["oblique", "horizontal", "open"]:
                        name = f"{mode}{z}a{angle}"
                        print(name, z, 180, file=cases)
                        normal = "0|0|1" if mode == "horizontal" else "1|2|0.2"
                        for i in range(180):
                            r = 1.0 if mode == "open" else 0.59 + 0.23 * math.sin(2 * math.pi * i / 60)
                            writer.writerow(
                                [
                                    name,
                                    "W6",
                                    i,
                                    0,
                                    i,
                                    "edit" if i else "new_view",
                                    angle,
                                    57,
                                    normal,
                                    r,
                                    STATES[i % 6],
                                    0,
                                    0,
                                ]
                            )
        elif kind == "policy":
            for z in [1, 4]:
                for tag, spans in [
                    ("streak", [x for x in [1, 3, 6, 10, 20, 50] for j in range(4)]),
                    ("alternating", [1, 50, 3, 20, 6, 10] * 4),
                ]:
                    name = f"{tag}{z}"
                    assert sum(spans) == 360 and len(spans) == 24
                    print(name, z, sum(spans), file=cases)
                    i = 0
                    for j, span in enumerate(spans):
                        for k in range(span):
                            writer.writerow(
                                [
                                    name,
                                    "W6",
                                    i,
                                    j,
                                    k,
                                    "edit" if k else "new_view",
                                    (186, 269)[j % 2],
                                    63,
                                    "1|2|0.2",
                                    0.59 + 0.23 * math.sin(2 * math.pi * (i + 7) / 60),
                                    STATES[i // 5 % 6],
                                    0,
                                    0,
                                ]
                            )
                            i += 1
        elif kind == "isolate":
            # The maximum threshold is first. No hiding, so each remote
            # occupancy set is contained in the first, even for the new orders.
            for zoom, el in [(1, 7), (2, 42), (4, 88)]:
                for step in (1, 13, 57):
                    name = f"z{zoom}e{el}p{step}"
                    order = [0] + [1 + (k * step) % 118 for k in range(118)] + [119]
                    assert sorted(order) == list(range(120))
                    print(name, zoom, 120, file=cases)
                    for i, k in enumerate(order):
                        writer.writerow(
                            [
                                name,
                                "W6",
                                i,
                                0,
                                i,
                                "edit" if i else "new_view",
                                213,
                                el,
                                "1|2|0.2",
                                0.85 - 0.50 * k / 119,
                                "",
                                0,
                                0,
                            ]
                        )
        elif kind == "screen":
            for z in [1, 4]:
                for d in [1, 15, 180]:
                    case(f"s{z}d{d}", z, d)
        elif kind == "representative":
            case("low", 1, 60, el=7, length=60)
            case("high", 4, 60, el=88, length=60)
            case("rapid", 2, 60, el=42, length=60, rate=1)
        else:
            raise ValueError(kind)


if __name__ == "__main__":
    build(Path(sys.argv[1]), sys.argv[2])
