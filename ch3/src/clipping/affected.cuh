// Adapted input invalidation. Mark every tile intersecting a cluster whose
// eligibility may have changed, then restore all current candidates there.
__global__ void affected(const Bounds *boxes, int firstBlock, int blocks, Camera c, Camera prior,
                         unsigned *mask, unsigned *counts) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= blocks)
        return;
    Bounds box = boxes[firstBlock + b];
    float h = dot3(c.n, box.center), r = projectedExtent(c.n, box.radius) + 1.e-5f;
    bool mixed = box.group < 0;
    bool now = mixed || !hidesCert(c, box.group), before = mixed || !hidesCert(prior, box.group);
    bool changed = mixed ? (c.hidden[0] != prior.hidden[0] || c.hidden[1] != prior.hidden[1] ||
                            c.hidden[2] != prior.hidden[2])
                         : now != before;
    bool band = c.d != prior.d && h + r >= min(c.d, prior.d) && h - r <= max(c.d, prior.d);
    if (!(changed || band) || (discard(box, c) && discard(box, prior)))
        return;
    if (counts && !discard(box, c) && (changed || (band && c.d > prior.d))) {
        atomicAdd(counts, 1u);
        if (dirty(box, c, (unsigned char *)mask))
            atomicAdd(counts + 1, 1u);
    }
    if (counts)
        return;
    float x = W * .5f + dot3(box.center, c.r), y = H * .5f + dot3(box.center, c.u);
    float dx = 1 + projectedExtent(c.r, box.radius), dy = 1 + projectedExtent(c.u, box.radius);
    for (int j = max(0, int((y - dy) / B)); j <= min(NT / NX - 1, int((y + dy) / B)); j++)
        for (int i = max(0, int((x - dx) / B)); i <= min(NX - 1, int((x + dx) / B)); i++)
            atomicExch(mask + j * NX + i, 1u);
}
__global__ void clearAffected(const unsigned *mask, unsigned char *reuse, Key *image) {
    int tile = blockIdx.x;
    if (!threadIdx.x)
        reuse[tile] = !mask[tile];
    if (!mask[tile])
        return;
    for (int q = threadIdx.x; q < B * B; q += blockDim.x) {
        int x = tile % NX * B + q % B, y = tile / NX * B + q / B;
        if (x < W && y < H)
            image[y * W + x] = ~Key(0);
    }
}
__global__ void compareTiles(const Key *old, const Key *now, unsigned *counts, unsigned char *changes) {
    int tile = blockIdx.x;
    bool any = false;
    for (int q = threadIdx.x; q < B * B; q += blockDim.x) {
        int x = tile % NX * B + q % B, y = tile / NX * B + q / B;
        if (x < W && y < H) {
            int p = y * W + x;
            changes[p] = old[p] != now[p];
            any |= changes[p];
        }
    }
    int changed = __syncthreads_or(any);
    if (changed && !threadIdx.x)
        atomicAdd(counts, 1u);
}
