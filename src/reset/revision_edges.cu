// Exercise production kernels with controlled winners. Four distinct GPU
// partitions.
#define COORD_LIBRARY
#include "coord.cu"

__global__ void thin(Image image, Camera c) {
    // At a tile edge, put a vertex exactly on a pixel center.
    V v{.5f, .5f, 0}, a{.50001f, .5f, 0};
    raster(Tri{{v, a, {.5f, .50002f, 0}}, 1}, 7, c, image);
    raster(Tri{{v, a, {.5f, .500005f, 0}}, 1}, 3, c, image);
}
int main(int argc, char **argv) {
    vector<Cell> data;
    for (int g = 0; g < 4; g++) {
        float z = g == 0 ? 300 : g == 1 ? 100 : 200;
        unsigned loc = (g * DY + DY / 2) * DX + DX / 2;
        data.insert(data.end(), CLUSTER, Cell{loc, z, z, z, z});
    }
    Bench b(data, 4);
    b.audit = true;
    Plan p(argc > 1 ? argv[1] : "final");
    Camera c{{0, 2200, 0}, {2200, 0, 0}, {0, 0, 1}, {0, 0, 1}, 1, W, H, {}};
    constexpr int pixel = H / 2 * W + W / 2;
    auto test = [&](int winner, bool reset = false) {
        auto img = b.frame(c, p, reset, false);
        Key k;
        CU(cudaMemcpy(&k, img.keys + pixel, 8, cudaMemcpyDeviceToHost));
        require(winner < 0 ? k == ~Key(0) : unsigned(k) == 2u * winner * CLUSTER, "unexpected winner");
        return k;
    };
    test(0, true);
    c.hidden[0] = 2;
    test(0); // hidden remote erasure under global occlusion
    c.hidden[1] = 1;
    test(2); // tie between groups 3 and 4
    c.hidden[0] = 3;
    c.hidden[2] = 4;
    test(1);
    c.hidden[0] = 0;
    test(2); // nearer newcomer
    c.hidden[0] = 3;
    test(1); // restore second best
    c.d = nextafterf(100.f / Scale, -INFINITY);
    test(-1);
    c.d = 100.f / Scale;
    auto before = test(1);
    c.d = nextafterf(c.d, INFINITY);
    test(1);
    c.eye = {0, 0, -1};
    auto after = test(1);
    require(before != after && unsigned(before) == unsigned(after), "same-ID depth");
    std::fill(begin(c.hidden), end(c.hidden), 0);
    c.u = {0, 1, 0};
    c.r = {1, 0, 0};
    c.d = 1;
    auto img = b.gpu[0].image;
    CU(cudaMemset(img.keys, 255, N * 8));
    thin<<<1, 1>>>(img, c);
    Key k;
    CU(cudaMemcpy(&k, img.keys + pixel, 8, cudaMemcpyDeviceToHost));
    require(unsigned(k) == 7, "determinant cutoff");
    cout << "edge checks passed\n";
}
