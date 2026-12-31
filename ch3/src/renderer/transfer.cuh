#pragma once
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <stdexcept>
#define CU(call) do { cudaError_t e_=(call); if(e_!=cudaSuccess){ \
    std::fprintf(stderr,"%s:%d %s: %s\n",__FILE__,__LINE__,#call,cudaGetErrorString(e_)); \
    std::exit(2);} } while(0)
inline void selectGpu(int i){ CU(cudaSetDevice(i)); }
#ifdef CAG_RESOURCE
// Only the isolated-process probe instruments CUDA allocations.
void *recordAllocation(size_t bytes,bool pinned,const char *file,int line);
cudaError_t recordRelease(void *p);
#define allocateGpu(n) recordAllocation((n),false,__FILE__,__LINE__)
#define allocatePinned(n) recordAllocation((n),true,__FILE__,__LINE__)
#else
inline void* allocateGpu(size_t n){void* p=nullptr; CU(cudaMalloc(&p,n));return p;}
inline void* allocatePinned(size_t n){void* p=nullptr;CU(cudaHostAlloc(&p,n,cudaHostAllocPortable));return p;}
inline cudaError_t recordRelease(void *p){ return cudaFree(p); }
#endif

// All devices are local ordinals within the job. cudaMemcpyPeerAsync is enqueued
// on a source stream. The root consumes a buffer only after that stream completes.
struct Link {
    int src=0;
    bool direct=false;
    void *from=nullptr,*to=nullptr,*stage=nullptr;
    cudaStream_t send{},receive{};
    void init(int id,void* source,size_t bytes,bool hostOnly){
        src=id;from=source;selectGpu(src);
        CU(cudaStreamCreateWithFlags(&send,cudaStreamNonBlocking));
        int can=0;
        CU(cudaDeviceCanAccessPeer(&can,src,0));
        if(can && !hostOnly){
            auto e=cudaDeviceEnablePeerAccess(0,0);
            if(e==cudaSuccess || e==cudaErrorPeerAccessAlreadyEnabled) direct=true;
            else std::fprintf(stderr,"GPU %d peer enable failed, staged transfer: %s\n",src,cudaGetErrorString(e));
            if(e!=cudaSuccess)(void)cudaGetLastError();
        }
        if(!direct)stage=allocatePinned(bytes);
        selectGpu(0);to=allocateGpu(bytes);
        CU(cudaStreamCreateWithFlags(&receive,cudaStreamNonBlocking));
        std::fprintf(stderr,"GPU %d -> 0: %s\n",src,direct?"P2P enabled":"host staged");
    }
    void queue(size_t bytes){
        selectGpu(src);
        if(direct){CU(cudaMemcpyPeerAsync(to,0,from,src,bytes,send));}
        else {CU(cudaMemcpyAsync(stage,from,bytes,cudaMemcpyDeviceToHost,send));}
    }
    void stageToRoot(size_t bytes){
        if(!direct){
            selectGpu(src);CU(cudaStreamSynchronize(send));selectGpu(0);
            CU(cudaMemcpyAsync(to,stage,bytes,cudaMemcpyHostToDevice,receive));
        }
    }
    void wait(){
        selectGpu(direct?src:0);
        CU(cudaStreamSynchronize(direct?send:receive));
    }
};
