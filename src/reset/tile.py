import gzip
import sys
from pathlib import Path

import numpy as np

z = np.frombuffer(
    gzip.decompress(
        Path(
            sys.argv[2] if len(sys.argv) > 2 else "data/Rockies/N35W112.hgt.gz"
        ).read_bytes()
    ),
    ">i2",
).reshape(3601, 3601)[::-1]
assert (z != -32768).all()
out = np.empty((3600, 3600, 5), "<f4")
y = np.arange(3600)[:, None]
out.view("<u4")[:, :, 0] = (y // 900 * 3600 + y) * 3600 + np.arange(3600)
for i, (a, b) in enumerate([(0, 0), (0, 1), (1, 1), (1, 0)], 1):
    out[:, :, i] = z[a : a + 3600, b : b + 3600] * np.float32(3.24)
out.tofile(sys.argv[1])
