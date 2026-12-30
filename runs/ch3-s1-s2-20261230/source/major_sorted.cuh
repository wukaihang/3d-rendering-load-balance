// Included after revision.cuh. Sort exactly the fragments counted before clipping.
// The view fixes both the FP32 depth bits and the stable tie-breaking identifier.
__device__ inline void siftDown(Fragment *a, unsigned root, unsigned size) {
    Fragment x = a[root];
    while (root < size / 2) {
        unsigned child = 2 * root + 1;
        if (child + 1 < size && a[child + 1].key > a[child].key)
            ++child;
        if (x.key >= a[child].key)
            break;
        a[root] = a[child];
        root = child;
    }
    a[root] = x;
}

__global__ void orderLists(const unsigned *offset, Fragment *pool) {
    const unsigned p = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned begin = offset[p], count = offset[p+1] - begin;
    // One lane per short segment. No further storage or count truncation.
    if (count > 1 && count <= 8) {
        Fragment *a = pool + begin;
        for (unsigned i = 1; i < count; ++i) {
            Fragment x = a[i];
            unsigned j = i;
            while (j && x.key < a[j-1].key) {
                a[j] = a[j-1];
                --j;
            }
            a[j] = x;
        }
    }
    // A warp cooperates on each medium segment. Padding by the reserved
    // background key keeps empty lanes out of the sorted output.
    constexpr unsigned full = 0xffffffffu;
    int lane = threadIdx.x & 31;
    for (unsigned jobs = __ballot_sync(full, count > 8 && count <= 32);
         jobs; jobs &= jobs - 1) {
        int owner = __ffs(jobs) - 1;
        unsigned base = __shfl_sync(full, begin, owner);
        unsigned size = __shfl_sync(full, count, owner);
        Fragment f = lane < size ? pool[base+lane] : Fragment{~Key(0),0.f,0};
#pragma unroll
        for (int k = 2; k <= 32; k *= 2) {
#pragma unroll
            for (int d = k/2; d; d >>= 1) {
                Fragment other{__shfl_xor_sync(full,f.key,d), __shfl_xor_sync(full,f.h,d),
                               __shfl_xor_sync(full,f.group,d)};
                bool wantSmall = ((lane & k) == 0) == ((lane & d) == 0);
                if (wantSmall ? other.key < f.key : other.key > f.key)
                    f = other;
            }
        }
        if (lane < size)
            pool[base+lane] = f;
    }
    // Rare high-depth pixels use in-place heapsort. No fixed layer limit.
    if (count > 32) {
        Fragment *a = pool + begin;
        for (unsigned i=count/2; i; --i) siftDown(a,i-1,count);
        for (unsigned i=count-1; i; --i) {
            Fragment x=a[0]; a[0]=a[i]; a[i]=x;
            siftDown(a,0,i);
        }
    }
}

// Compute the minimum over the whole, unfiltered interval. This pass only runs
// when rebuilding sortedH or listH. The reference uses the original heights.
__global__ void listMinimum(const unsigned *offset, const Fragment *pool, unsigned *minimum) {
    unsigned p = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned low = ~0u;
    for (unsigned i = offset[p]; i < offset[p+1]; ++i)
        low = min(low, orderedHeight(pool[i].h));
    minimum[p] = low;
}

BOTH inline bool skipInterval(unsigned minimum, float d) {
    return minimum > orderedHeight(d);
}

// Q is the number of logical tests, not the number of executed warp instructions.
template<bool audit, bool bounded = false, bool ordered = true>
__global__ void firstEligible(Camera c, const unsigned *offset, const Fragment *pool,
                              Key *out, unsigned *counts, const unsigned *minimum = nullptr) {
    unsigned p=blockIdx.x*blockDim.x+threadIdx.x;
    bool skip = false;
    if constexpr (bounded) {
        skip = skipInterval(minimum[p],c.d);
        if constexpr (!audit) {
            if (skip) {
                out[p] = ~Key(0);
                return;
            }
        }
    }
    const unsigned start=offset[p], stop=offset[p+1];
    Key key=~Key(0);
    unsigned q=0;
    for (unsigned i=start;!skip && i<stop;i++) {
        Fragment f=pool[i];
        if constexpr (audit) ++q;
        if (f.h<=c.d && !hidesCert(c,f.group)) {
            if constexpr (ordered) {
                key=f.key;
                break;
            } else {
                // Same minimum-height gate, but every unpruned record must
                // be visited. This isolates sorting and early termination.
                key = min(key, f.key);
            }
        }
    }
    out[p]=key;
    if constexpr (audit) {
        unsigned total=__reduce_add_sync(~0u,q);
        unsigned active=__ballot_sync(~0u,start!=stop);
        unsigned exhausted=__ballot_sync(~0u,start!=stop && key==~Key(0));
        unsigned full=__reduce_add_sync(~0u,stop-start);
        unsigned maxSize=__reduce_max_sync(~0u,stop-start);
        if constexpr (bounded) {
            unsigned pruned=__ballot_sync(~0u,skip && start!=stop);
            unsigned saved=__reduce_add_sync(~0u, skip ? stop-start : 0u);
            if ((threadIdx.x&31)==0 && pruned) {
                atomicAdd(counts+8,__popc(pruned));
                atomicAdd(counts+9,saved);
            }
        }
        if ((threadIdx.x&31)==0 && active) {
            atomicAdd(counts,full);
            atomicAdd(counts+1,__popc(active));
            atomicAdd(counts+2,total);
            atomicAdd(counts+3,__popc(exhausted));
            atomicMax(counts+4,maxSize);
        }
    }
}

// Separate full scan for audit only. Count changes to the complete eligible set,
// including previously hidden and now admitted candidates that never win.
__global__ void checkOrder(Camera c, Camera prior, bool moved, const unsigned *offset,
                           const Fragment *pool, const Key *output, unsigned *counts,
                           const unsigned *minimum = nullptr, bool ordered = true) {
    unsigned p=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned start=offset[p],stop=offset[p+1];
    unsigned bad=0,eligible=0,admitted=0;
    float low = start == stop ? 0.f : pool[start].h;
    Key best=~Key(0),last=0;
    for (unsigned i=start;i<stop;i++) {
        auto f=pool[i];
        low = fminf(low, f.h);
        bad += ((ordered && f.key<=last) || f.key==~Key(0));
        last=f.key;
        if (f.h<=c.d && !hidesCert(c,f.group)) {
            ++eligible;
            admitted+=!moved && (f.h>prior.d || hidesCert(prior,f.group));
            best=min(best,f.key);
        }
    }
    bad += best!=output[p];
    if (minimum)
        bad += minimum[p] != (start==stop ? ~0u : orderedHeight(low));
    unsigned a=__reduce_add_sync(~0u,eligible), b=__reduce_add_sync(~0u,admitted);
    unsigned e=__reduce_add_sync(~0u,bad);
    if ((threadIdx.x&31)==0) {
        if (a) atomicAdd(counts+5,a);
        if (b) atomicAdd(counts+6,b);
        if (e) atomicAdd(counts+7,e);
    }
}

// Regression only. Exercise the production gate at three different thresholds
// for every nonempty interval, including +/-0 and subnormal neighbours.
template<bool sorted>
__global__ void thresholdEdges(const unsigned *offset,const Fragment *pool,const unsigned *minimum,
                               unsigned *checks) {
    unsigned p=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned first=offset[p], last=offset[p+1];
    if (first==last) return;
    float m=pool[first].h;
    for (unsigned i=first+1;i<last;i++) m=fminf(m,pool[i].h);
    for (int step=-1;step<=1;step++) {
        float d = step==0 ? m : nextafterf(m, step<0 ? -INFINITY : INFINITY);
        Key best=~Key(0), found=~Key(0);
        for (unsigned i=first;i<last;i++) {
            auto f=pool[i];
            if (f.h<=d) best=min(best,f.key);
        }
        if (!skipInterval(minimum[p],d)) {
            for (unsigned i=first;i<last;i++) {
                auto f=pool[i];
                if (f.h<=d) {
                    found=min(found,f.key);
                    if constexpr (sorted) break;
                }
            }
        }
        if (best!=found || ((step<0)!=(found==~Key(0)))) atomicAdd(checks+1,1u);
        atomicAdd(checks,1u);
    }
}
