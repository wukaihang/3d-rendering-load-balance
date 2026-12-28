// Direct non-delta control. A warp reserves its full local payload with one
// atomicAdd in encode(). Runs of that warp therefore occupy one consecutive
// interval, even though different warps may be packed in any order.
struct PackedView {
    const Key *data;
    unsigned *mask, *base;
    __device__ Key at(unsigned p) const {
        unsigned bits=mask[p/32], bit=1u<<(p&31);
        if (!(bits&bit)) return ~Key(0);
        return data[base[p/32]+__popc(bits&(bit-1))];
    }
};
__global__ void indexCurrent(const uint2 *runs, unsigned n, PackedView view) {
    unsigned i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i>=n) return;
    uint2 run=runs[i];
    checkRun(run);
    unsigned p=run.x>>5;
    unsigned live=(~0u>>(31-(run.x&31)))<<(p&31);
    atomicOr(view.mask+p/32,live);
    atomicMin(view.base+p/32,run.y);
}
__global__ void mergeCurrent(Image dst,const Cell *cells,const Key *local,
                             PackedView a,PackedView b,PackedView c) {
    unsigned p=blockDim.x*blockIdx.x+threadIdx.x;
    Key k=min(min(local[p],a.at(p)),min(b.at(p),c.at(p)));
    dst.keys[p]=k;
    dst.color[p]=k==~Key(0) ? 0xff261e17u : rgba(1+cells[cellOfKey(unsigned(k))].loc/(DX*DY));
}
__global__ void auditCurrent(const Key *sent,PackedView v,unsigned *errors) {
    unsigned p=blockDim.x*blockIdx.x+threadIdx.x;
    if (sent[p]!=v.at(p)) atomicAdd(errors,1u);
}
