// A flat surface loses pixels while its group mask and depth interval stay constant.
// Exercise the same certificate routines used by the GPU renderer.
#include "certificate.hpp"

namespace {
constexpr int TILE = 32;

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
        raster<true>(tris[i], i, base, {nullptr, nullptr, 0, w * h}, raw);
    CertRecord rec;
    summarizeCert(raw, 0, rec);

    bool weakSame = (gA == gC) && (dminA == dminC) && (dmaxA == dmaxC);
    bool certReuse = validCert(rec, cand);

    std::cout << "visible_pixels   anchor=" << visA << " candidate=" << visC << "\n";
    std::cout << "group_mask       anchor=0x" << std::hex << gA
              << " candidate=0x" << gC << std::dec << "\n";
    std::cout << "depth_interval   anchor=[" << dminA << "," << dmaxA
              << "] candidate=[" << dminC << "," << dmaxC << "]\n";
    std::cout << "changed_pixels   " << changed << "\n";
    std::cout << "weak_summary     " << (weakSame ? "REUSE (declares reusable)" : "re-render") << "\n";
    std::cout << "C1_certificate   " << (certReuse ? "reuse" : "RE-RENDER (correct)") << "\n";

    if (!changed || !weakSame || certReuse || !validCert(rec, base)) {
        std::cerr << "FAIL: expected weak summary to falsely reuse while C1 re-renders\n";
        return 1;
    }
    std::cout << "PASS: weak summary is insufficient; C1 certificate catches the change\n";
    return 0;
}
