// Service capacity probe. A request selects a single fault block of a project.
// Each GPU runs one worker. Host copies are immutable after generation.
#include "geometry.hpp"
#include "transfer.cuh"
#include <memory>

constexpr int side=4096, layers=16, width=1920, height=1080, pixels=width*height;
constexpr unsigned area=side*side, samples=area*layers;
constexpr size_t bytes=size_t(samples)*sizeof(float);
static_assert(bytes==(1ull<<30));
constexpr int blocks=56;
static unique_ptr<float[]> heights[blocks];

__global__ void generate(float* grid, int block){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    float x=float(i%side)/(side-1), y=float(i/side%side)/(side-1);
    // Folded, fault-offset layers. Vary relief and residuals across projects and blocks.
    unsigned seed=i+0x9e3779b9u*unsigned(block+1);
    seed^=seed>>16; seed*=0x7feb352du; seed^=seed>>15; seed*=0x846ca68bu; seed^=seed>>16;
    float phase=block*0.57f;
    grid[i]=0.035f*(float(i/area)-7.5f)+0.06f*sinf(6*x+phase)*cosf(4*y)
           +0.025f*cosf(7*y+phase)+0.018f*(block%5-2)+0.002f*(float(seed)/4294967296.f-0.5f);
}

__global__ void draw(const float* grid,Camera cam,Image image){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned row=i/side%side, col=i%side;
    int group=1+i/area;
    if(col==side-1 || row==side-1 || group==cam.hidden[0])return;
    float x=float(col)/(side-1)-0.5f, y=float(row)/(side-1)-0.5f;
    float u=float(col+1)/(side-1)-0.5f, v=float(row+1)/(side-1)-0.5f;
    V a{x,y,grid[i]}, b{u,y,grid[i+1]}, c{u,v,grid[i+side+1]}, d{x,v,grid[i+side]};
    raster(Tri{{a,b,c},group},2*i,cam,image);
    raster(Tri{{a,c,d},group},2*i+1,cam,image);
}

__global__ void colorize(Image image){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<image.size){
        Key k=image.keys[i];
        image.color[i]=k==~Key(0)?0xff261e17u:rgba(1+unsigned(k)/(2*area));
    }
}

struct Device {
    vector<float*> slots;
    Image image{};
    unsigned* rgbaHost=nullptr;
    cudaEvent_t start{},stop{};
};
static Device devices[4];

extern "C" void build(){
    selectGpu(0);
    auto tmp=(float*)allocateGpu(bytes);
    for(int id=0;id<blocks;id++){
        generate<<<samples/256,256>>>(tmp,id);
        CU(cudaGetLastError());
        heights[id].reset(new float[samples]);
        CU(cudaMemcpy(heights[id].get(),tmp,bytes,cudaMemcpyDeviceToHost));
    }
    CU(cudaFree(tmp));
}

extern "C" size_t setup(int gpu,int slots){
    selectGpu(gpu);
    auto& d=devices[gpu];
    d.image={(Key*)allocateGpu(8*pixels),(unsigned*)allocateGpu(4*pixels),0,pixels};
    d.rgbaHost=(unsigned*)allocatePinned(3*4*pixels);
    CU(cudaEventCreate(&d.start)); CU(cudaEventCreate(&d.stop));
    for(int i=0;i<slots;i++)d.slots.push_back((float*)allocateGpu(bytes));
    size_t freeB,total;
    CU(cudaMemGetInfo(&freeB,&total));
    return freeB;
}

extern "C" void release(int gpu){
    selectGpu(gpu);
    auto& d=devices[gpu];
    for(auto p:d.slots)CU(cudaFree(p));
    CU(cudaFree(d.image.keys)); CU(cudaFree(d.image.color)); CU(cudaFreeHost(d.rgbaHost));
    CU(cudaEventDestroy(d.start)); CU(cudaEventDestroy(d.stop));
    d=Device{};
}

extern "C" void upload(int gpu,int slot,int block){
    selectGpu(gpu);
    CU(cudaMemcpy(devices[gpu].slots.at(slot),heights[block].get(),bytes,cudaMemcpyHostToDevice));
}

// state encodes a return sweep, hiding and restoring one horizon and a change of view.
extern "C" unsigned* render(int gpu,int slot,int state,int buffer,float* gpuMs){
    selectGpu(gpu);
    auto& d=devices[gpu];
    float angle=0.35f+0.01f*state, a=cosf(angle), b=sinf(angle);
    float z=0.6f, xy=0.8f;
    Camera cam{scaled({-a*z,-b*z,xy},-920),scaled({-b,a,0},920),{1,0,0},{a*xy,b*xy,z},
               0.53f-0.10f*min(state,16-state),width,height,{state%4==1?16:0,0,0}};
    CU(cudaEventRecord(d.start));
    CU(cudaMemsetAsync(d.image.keys,255,8*pixels));
    draw<<<samples/128,128>>>(d.slots.at(slot),cam,d.image);
    CU(cudaGetLastError());
    colorize<<<(pixels+255)/256,256>>>(d.image);
    CU(cudaGetLastError());
    CU(cudaEventRecord(d.stop));
    CU(cudaEventSynchronize(d.stop));
    CU(cudaEventElapsedTime(gpuMs,d.start,d.stop));
    unsigned* out=d.rgbaHost+buffer*pixels;
    CU(cudaMemcpy(out,d.image.color,4*pixels,cudaMemcpyDeviceToHost));
    return out;
}

extern "C" void readKeys(int gpu,Key* host){
    selectGpu(gpu);
    CU(cudaMemcpy(host,devices[gpu].image.keys,8*pixels,cudaMemcpyDeviceToHost));
}
