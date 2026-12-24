// CPU counterexample for the Chapter 3 pre-render tile determination.
//
// The weak per-tile summary (visible-group bitmask + min/max winner depth)
// emitted by `tileSummary` is *not* a sufficient condition for pixel-identical
// reuse.  A clipping-plane advance can remove a whole strip of a flat group
// (pixels become background) while the visible-group set and the min/max depth
// interval stay exactly the same, so the weak summary declares the tile
// reusable even though its pixels changed.
//
// The exact certificate of the old `cache.cu` (C1) stores, per tile, the
// tallest clip height of the anchor winners (`low`) and the nearest clip height
// at which any other group would poke through (`tau`).  Its `valid` check
// refuses reuse the moment `clip_d < low`, catching this case.
//
// Build (no CUDA needed; uses the renderer's CPU raster path):
//   g++ -O2 -std=c++17 -I src/renderer src/renderer/tile_case.cpp -o /tmp/tile_case
//   /tmp/tile_case
#include "geometry.hpp"

namespace {

constexpr int TILE = 32;

struct Record {
    unsigned a = 0xffffffffu;
    unsigned wins[64] = {0};
    unsigned thresholds[3] = {~0u, ~0u, ~0u};
    int group[3] = {-1, -1, -1};
};

void summarize(const CertRaw& raw, int t, Record& r, bool exact) {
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

bool hides(const Camera& c, int g) {
    return g == c.hidden[0] || g == c.hidden[1] || g == c.hidden[2];
}

bool valid(const Record& r, const Camera& c, bool exact) {
    if (c.hidden[2] || orderedHeight(c.d) < r.a) return false;
    for (int g : c.hidden)
        if (g && (r.wins[g / 32] & (1u << (g % 32)))) return false;
    if (!exact) return true;
    for (int i = 0; i < 3; i++)
        if (r.thresholds[i] <= orderedHeight(c.d) && !hides(c, r.group[i])) return false;
    return true;
}

void render(const vector<Tri>& tris, const Camera& cam, Image img) {
    for (unsigned i = 0; i < tris.size(); i++) raster(tris[i], i, cam, img);
}

// Weak summary: per-tile visible-group mask and min/max winner depth.
void weakSummary(const Image& img, const vector<Tri>& tris, int w, int nx, int ny,
                 unsigned* gmask, unsigned* dmin, unsigned* dmax) {
    for (int ty = 0; ty < ny; ty++) {
        for (int tx = 0; tx < nx; tx++) {
            unsigned lo = 0xffffffffu, hi = 0u;
            for (int y = ty * TILE; y < (ty + 1) * TILE; y++) {
                for (int x = tx * TILE; x < (tx + 1) * TILE; x++) {
                    int idx = y * w + x;
                    Key k = img.keys[idx];
                    if (k == ~Key(0)) continue;
                    unsigned depth = unsigned(k >> 32), id = unsigned(k);
                    lo = std::min(lo, depth);
                    hi = std::max(hi, depth);
                    int g = tris[id].group;
                    gmask[ty * nx + tx] |= 1u << (g % 32);
                }
            }
            dmin[ty * nx + tx] = lo;
            dmax[ty * nx + tx] = hi;
        }
    }
}

}  // namespace

int main() {
    // Camera: screen x = p.x + w/2, screen y = p.y + h/2,
    // clip height h = p.x (normal n = {1,0,0}), depth = 2 + p.z (eye = {0,0,-1}).
    // Depth and clip height are therefore independent.
    const int w = 32, h = 32;
    Camera base{};
    base.r = {1.f, 0.f, 0.f};
    base.u = {0.f, 1.f, 0.f};
    base.n = {1.f, 0.f, 0.f};
    base.eye = {0.f, 0.f, -1.f};
    base.w = w; base.h = h;
    base.d = 10.f;                 // anchor: clip far away, whole group visible
    base.hidden[0] = base.hidden[1] = base.hidden[2] = 0;

    Camera cand = base;
    cand.d = 0.f;                  // candidate: clip advances, removes right strip

    // A flat vertical wall (group 1) at p.z = 0 (constant depth = 2),
    // spanning p.x in [-8, 8] (clip height  -8 .. 8) and full height in p.y.
    vector<Tri> tris = {
        {{{-8.f, -16.f, 0.f}, {8.f, -16.f, 0.f}, {8.f, 16.f, 0.f}}, 1},
        {{{-8.f, -16.f, 0.f}, {8.f, 16.f, 0.f}, {-8.f, 16.f, 0.f}}, 1},
    };

    vector<Key> aKeys(w * h, ~Key(0)), cKeys(w * h, ~Key(0));
    vector<unsigned> aCol(w * h, 0), cCol(w * h, 0);
    Image aImg{aKeys.data(), aCol.data(), 0, w * h};
    Image cImg{cKeys.data(), cCol.data(), 0, w * h};
    render(tris, base, aImg);
    render(tris, cand, cImg);

    // Weak summary (single tile).
    const int nx = 1, ny = 1;
    unsigned gA = 0, gC = 0, dminA = 0, dmaxA = 0, dminC = 0, dmaxC = 0;
    weakSummary(aImg, tris, w, nx, ny, &gA, &dminA, &dmaxA);
    weakSummary(cImg, tris, w, nx, ny, &gC, &dminC, &dmaxC);

    // Count visible pixels and changed pixels.
    int visA = 0, visC = 0, changed = 0;
    for (int p = 0; p < w * h; p++) {
        if (aKeys[p] != ~Key(0)) visA++;
        if (cKeys[p] != ~Key(0)) visC++;
        if (aKeys[p] != cKeys[p] || aCol[p] != cCol[p]) changed++;
    }

    // Exact certificate computed from the anchor, checked against the candidate.
    const int nt = nx * ny;
    vector<unsigned> low(nt, 0u), wins(nt * 64, 0u), tau(nt * 2048, ~0u);
    CertRaw raw{aKeys.data(), low.data(), wins.data(), tau.data(), TILE, nx};
    for (unsigned i = 0; i < tris.size(); i++)
        raster<true>(tris[i], i, cand, {nullptr, nullptr, 0, w * h}, raw);
    Record rec;
    summarize(raw, 0, rec, /*exact=*/true);

    bool weakSame = (gA == gC) && (dminA == dminC) && (dmaxA == dmaxC);
    bool certReuse = valid(rec, cand, /*exact=*/true);

    std::cout << "visible_pixels   anchor=" << visA << " candidate=" << visC << "\n";
    std::cout << "group_mask       anchor=0x" << std::hex << gA
              << " candidate=0x" << gC << std::dec << "\n";
    std::cout << "depth_interval   anchor=[" << dminA << "," << dmaxA
              << "] candidate=[" << dminC << "," << dmaxC << "]\n";
    std::cout << "changed_pixels   " << changed << "\n";
    std::cout << "weak_summary     " << (weakSame ? "REUSE (declares reusable)" : "re-render") << "\n";
    std::cout << "C1_certificate   " << (certReuse ? "reuse" : "RE-RENDER (correct)") << "\n";

    if (!weakSame || certReuse) {
        std::cerr << "FAIL: expected weak summary to falsely reuse while C1 re-renders\n";
        return 1;
    }
    std::cout << "PASS: weak summary is insufficient; C1 certificate catches the change\n";
    return 0;
}
