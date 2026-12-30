struct Packet {
    int tile, pad;
    Key k[B * B];
    unsigned col[B * B];
};
__global__ void packKernel(Image img, int w, int nx, const unsigned char *reuse, Packet *packets,
                           int *count) {
    int tile = blockIdx.x;
    if (reuse[tile])
        return;
    __shared__ int active, slot;
    if (threadIdx.x == 0)
        active = 0;
    __syncthreads();
    int x0 = tile % nx * B, y0 = tile / nx * B;
    for (int p = threadIdx.x; p < B * B; p += blockDim.x) {
        int x = x0 + p % B, y = y0 + p / B;
        if (x < w && y * w + x < img.size && img.keys[y * w + x] != ~Key(0))
            atomicExch(&active, 1);
    }
    __syncthreads();
    if (!active)
        return;
    if (threadIdx.x == 0) {
        slot = atomicAdd(count, 1);
        packets[slot].tile = tile;
        packets[slot].pad = 0;
    }
    __syncthreads();
    for (int p = threadIdx.x; p < B * B; p += blockDim.x) {
        int x = x0 + p % B, y = y0 + p / B, i = y * w + x;
        bool inside = x < w && i < img.size;
        packets[slot].k[p] = inside ? img.keys[i] : ~Key(0);
        packets[slot].col[p] = inside ? img.color[i] : 0u;
    }
}
__global__ void initializeKernel(Image dst, Image local, Image anchor, const unsigned char *mask, int w,
                                 int nx) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= local.size)
        return;
    Image source = mask[(p / w / B) * nx + (p % w) / B] ? anchor : local;
    dst.keys[p] = source.keys[p];
    dst.color[p] = source.color[p];
}
__global__ void unpackKernel(Image dst, const Packet *packets, int w, int nx) {
    const Packet &q = packets[blockIdx.x];
    for (int j = threadIdx.x; j < B * B; j += blockDim.x) {
        int x = (q.tile % nx) * B + j % B, y = (q.tile / nx) * B + j / B;
        int p = y * w + x;
        if (x >= w || p >= dst.size)
            continue;
        if (q.k[j] < dst.keys[p]) {
            dst.keys[p] = q.k[j];
            dst.color[p] = q.col[j];
        }
    }
}
