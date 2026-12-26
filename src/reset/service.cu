// One FIFO and one independent host upload stream per device.
// The caller owns slot lifetime, including readers queued on the host.
#include "transfer.cuh"
#include "geometry.hpp"
constexpr int W = 3840, H = 2160, N = W * H;
struct Cell {
    unsigned loc;
    float z[4];
};
struct Device {
    Cell *slot[16];
    cudaStream_t streams[2];
    Image image;
    unsigned *rgbaHost;
} gpu[4];

__global__ void draw(const Cell *data, int n, bool dem, Camera cam, Image image) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n)
        return;
    auto q = data[i];
    int w = dem ? 3600 : 2800, h = dem ? 3600 : 3250;
    int x = q.loc % w, y = q.loc / w % h;
    int group = dem ? 1 + y / 900 : 1 + q.loc / (w * h);
    float step = 1.f / 2600.f, z = step / (dem ? 30.f : 100.f);
    float l = (x - w / 2) * step, r = l + step, b = (y - h / 2) * step, t = b + step;
    V a{l, b, q.z[0] * z}, v{r, b, q.z[1] * z}, c{r, t, q.z[2] * z}, d{l, t, q.z[3] * z};
    raster(Tri{{a, v, c}, group}, 2 * i, cam, image);
    raster(Tri{{a, c, d}, group}, 2 * i + 1, cam, image);
}
__global__ void shadeBlock(const Cell *data, bool dem, Image frame) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N)
        return;
    Key k = frame.keys[i];
    unsigned loc = k == ~Key(0) ? 0 : data[unsigned(k) / 2].loc;
    frame.color[i] = k == ~Key(0) ? 0xff261e17u : rgba(1 + (dem ? loc / 3600 / 900 : loc / (2800 * 3250)));
}
extern "C" void *host(size_t bytes) { return allocatePinned(bytes); }
extern "C" void init(int slots, int bytes) {
    require(slots <= 16, "slot overflow");
    for (int g = 0; g < 4; g++) {
        selectGpu(g);
        auto &d = gpu[g];
        for (auto &stream : d.streams)
            CU(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        for (int j = 0; j < slots; j++)
            d.slot[j] = (Cell *)allocateGpu(bytes);
        d.image = {(Key *)allocateGpu(8ull * N), (unsigned *)allocateGpu(4ull * N), 0, N};
        d.rgbaHost = (unsigned *)allocatePinned(4ull * N);
    }
}
extern "C" void upload(int g, int j, void *data, int bytes) {
    selectGpu(g);
    auto &d = gpu[g];
    CU(cudaMemcpyAsync(d.slot[j], data, bytes, cudaMemcpyHostToDevice, d.streams[1]));
}
extern "C" int peer(int from, int to, int bytes) {
    selectGpu(from);
    int can;
    CU(cudaDeviceCanAccessPeer(&can, from, to));
    CU(cudaMemcpyPeerAsync(gpu[to].slot[0], to, gpu[from].slot[0], from, bytes, gpu[from].streams[1]));
    CU(cudaStreamSynchronize(gpu[from].streams[1]));
    return can;
}
extern "C" int done(int g, int stream) {
    selectGpu(g);
    auto e = cudaStreamQuery(gpu[g].streams[stream]);
    if (e == cudaErrorNotReady)
        return 0;
    CU(e);
    return 1;
}
extern "C" void serve(int g, int j, int bytes, int dem, int state) {
    selectGpu(g);
    auto &d = gpu[g];
    auto s = d.streams[0];
    float a = (state % 19) * .17f;
    Camera cam{{700 * cosf(a), 700 * sinf(a), -1350},
               {-1520 * sinf(a), 1520 * cosf(a), 0},
               {1, .5f, .2f},
               {.88f * cosf(a), .88f * sinf(a), .475f},
               .65f - .09f * abs(state % 16 - 8),
               W,
               H,
               {state % 5, 0, 0}};
    CU(cudaMemsetAsync(d.image.keys, 255, 8ull * N, s));
    int n = bytes / sizeof(Cell);
    draw<<<(n + 127) / 128, 128, 0, s>>>(d.slot[j], n, dem, cam, d.image);
    shadeBlock<<<(N + 255) / 256, 256, 0, s>>>(d.slot[j], dem, d.image);
    CU(cudaGetLastError());
    CU(cudaMemcpyAsync(d.rgbaHost, d.image.color, 4ull * N, cudaMemcpyDeviceToHost, s));
}
