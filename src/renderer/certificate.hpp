#pragma once
// Exact per-tile validity certificate (the old "C1" method).
//
// A tile is provably reusable when a clipping-plane advance or a visibility
// (hide/show) change cannot alter any of its pixels.  The certificate records,
// per tile, the tallest clip height of the anchor winners (`a`) and the nearest
// clip height at which any *other* group would poke through (`thresholds`, the
// three smallest `tau` values).  `validCert` refuses reuse the moment the new
// clip plane cuts the anchor winners (`clip < a`) or lets a non-hidden group
// through (`clip >= threshold[i]`).
//
// This is strictly stronger than the weak summary (visible-group bitmask +
// min/max depth), which cannot see a clip change that removes pixels of a flat
// group without altering the group set or the depth interval (see
// `src/renderer/tile_case.cpp`).
#include "geometry.hpp"

struct CertRecord {
    unsigned a = 0xffffffffu;
    unsigned wins[64] = {0};
    unsigned thresholds[3] = {~0u, ~0u, ~0u};
    int group[3] = {-1, -1, -1};
};

BOTH inline void summarizeCert(const CertRaw& raw, int t, CertRecord& r, bool exact) {
    r.a = raw.low[t];
    for (int i = 0; i < 64; i++) r.wins[i] = raw.wins[64 * t + i];
    for (int i = 0; i < 3; i++) { r.thresholds[i] = ~0u; r.group[i] = -1; }
    if (!exact) return;
    for (int g = 1; g < 2048; g++) {
        unsigned h = raw.tau[t * 2048 + g];
        if (h >= r.thresholds[2]) continue;
        int i = 2;
        while (i && r.thresholds[i - 1] > h) {
            r.thresholds[i] = r.thresholds[i - 1];
            r.group[i] = r.group[i - 1];
            --i;
        }
        r.thresholds[i] = h;
        r.group[i] = g;
    }
}

BOTH inline bool hidesCert(const Camera& c, int g) {
    return g == c.hidden[0] || g == c.hidden[1] || g == c.hidden[2];
}

BOTH inline bool validCert(const CertRecord& r, const Camera& c, bool exact) {
    if (c.hidden[2] || orderedHeight(c.d) < r.a) return false;
    for (int g : c.hidden)
        if (g && (r.wins[g / 32] & (1u << (g % 32)))) return false;
    if (!exact) return true;
    for (int i = 0; i < 3; i++)
        if (r.thresholds[i] <= orderedHeight(c.d) && !hidesCert(c, r.group[i])) return false;
    return true;
}

BOTH inline bool sameViewCert(const Camera& a, const Camera& b) {
    for (auto v : {minus3(a.r, b.r), minus3(a.u, b.u), minus3(a.n, b.n)})
        if (v.x || v.y || v.z) return false;
    return a.w == b.w && a.h == b.h;
}

#ifdef __CUDACC__
__global__ void certificateKernel(const Tri* tris, int n, Camera c, CertRaw raw) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) raster<true>(tris[i], i, c, {nullptr, nullptr, 0, c.w * c.h}, raw);
}

__global__ void reduceKernel(CertRaw raw, int n, CertRecord* r, bool exact) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) summarizeCert(raw, i, r[i], exact);
}
#endif
