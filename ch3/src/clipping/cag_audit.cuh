#pragma once
// Fail at the first affected replay. Keep the first mismatching pixel and
// both full keys even when only the colors differ.
struct PixelAudit {
    unsigned keys, colors, first, expectedColor, actualColor;
    Key expected, actual;
};
template<bool colors>
__global__ void compareAudit(Image ref, Image got, PixelAudit *out) {
    unsigned p=blockIdx.x*blockDim.x+threadIdx.x;
    bool k=ref.keys[p]!=got.keys[p];
    bool c=colors && ref.color[p]!=got.color[p];
    if (k) atomicAdd(&out->keys,1u);
    if (c) atomicAdd(&out->colors,1u);
    if ((k || c) && atomicCAS(&out->first,0u,p+1)==0) {
        out->expected=ref.keys[p];
        out->actual=got.keys[p];
        if constexpr (colors) {
            out->expectedColor=ref.color[p];
            out->actualColor=got.color[p];
        }
    }
}
template<bool colors>
static PixelAudit verifyImage(Image ref, Image got, PixelAudit *device, const char *level, int gpu,
                              cudaStream_t stream=nullptr) {
    CU(cudaMemsetAsync(device,0,sizeof(PixelAudit),stream));
    compareAudit<colors><<<N/256,256,0,stream>>>(ref,got,device);
    PixelAudit v;
    CU(cudaMemcpyAsync(&v,device,sizeof(v),cudaMemcpyDeviceToHost,stream));
    CU(cudaStreamSynchronize(stream));
    if (v.first) {
        cerr << level << " gpu=" << gpu << " pixel=(" << (v.first-1)%W << "," << (v.first-1)/W
             << ") expected=" << v.expected << " actual=" << v.actual << " colors="
             << v.expectedColor << "/" << v.actualColor << " mismatches=" << v.keys << "/" << v.colors << "\n";
        throw runtime_error("pixel audit failed");
    }
    return v;
}
struct FeedbackSample { double build, frame; };
static int costGate(double build, double previous) {
    return int(clamp(build/max(.01,.2*previous),4.,120.));
}

// Numeric output for measured checks, NA for a nonexistent cache, a skipped
// static frame, or a certificate that only reconstructs a global answer.
static string audited(const int *counts,int begin,int end,bool expected) {
    if (!expected) return "NA";
    require(begin < end,"empty audit range");
    int sum=0;
    for (int i=begin;i<end;i++) {
        require(counts[i]>=0,"missing audit");
        sum+=counts[i];
    }
    return to_string(sum);
}
