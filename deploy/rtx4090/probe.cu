#include "transfer.cuh"
#include <iostream>
#include <cstring>
int main(int argc,char** argv){
    const bool host=argc==2 && !std::strcmp(argv[1],"host");
    if(argc>1 && !host){std::cerr<<"optional argument: host\n";return 1;}
    int n=0;CU(cudaGetDeviceCount(&n));
    if(n!=4){std::cerr<<"Need exactly 4 visible GPUs; got "<<n<<"\n";return 1;}
    Link link[4];void* buffers[4]{};
    const int bytes=1920*1080*12;
    for(int i=0;i<4;i++){
        selectGpu(i);cudaDeviceProp p{};CU(cudaGetDeviceProperties(&p,i));
        char bus[32];CU(cudaDeviceGetPCIBusId(bus,32,i));
        size_t freeB,totalB;CU(cudaMemGetInfo(&freeB,&totalB));
        std::cerr<<"gpu="<<i<<" "<<p.name<<" pci="<<bus<<" sm="<<p.major<<p.minor
                 <<" free_MiB="<<freeB/(1<<20)<<" total_MiB="<<totalB/(1<<20)<<" peer=";
        for(int j=0;j<4;j++){
            if(i==j){std::cerr<<'-';continue;}
            int can=0;CU(cudaDeviceCanAccessPeer(&can,i,j));std::cerr<<can;
        }
        std::cerr<<"\n";
        if(p.major!=8||p.minor!=9)std::cerr<<"Warning: expected RTX 4090-class SM89. Verify node identity.\n";
        buffers[i]=allocateGpu(bytes);
        CU(cudaMemset(buffers[i],i,bytes));CU(cudaDeviceSynchronize());
    }
    for(int i=1;i<=3;i++)link[i].init(i,buffers[i],bytes,host);
    std::vector<unsigned char> check(bytes);
    std::cout<<"sources,bytes_per_card,peer_enabled_count,median_ms,p95_ms,aggregate_GB_s\n";
    for(int size:{1000000,8000000,bytes}) for(int mask:{2,4,8,14}){
        std::vector<int> ids;int direct=0;
        for(int i=1;i<4;i++)if(mask&(1<<i)){ids.push_back(i);direct+=int(link[i].direct);}
        std::vector<double> times;
        for(int it=-20;it<100;it++){
            auto start=std::chrono::steady_clock::now();
            for(int i:ids)link[i].queue(size);
            for(int i:ids)link[i].stageToRoot(size);
            for(int i:ids)link[i].wait();
            if(it>=0)times.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
        }
        selectGpu(0);
        for(int i:ids){
            CU(cudaMemcpy(check.data(),link[i].to,size,cudaMemcpyDeviceToHost));
            if(!std::all_of(check.begin(),check.begin()+size,[i](unsigned char x){return x==i;})){
                std::cerr<<"copy mismatch on "<<i<<"\n";return 3;
            }
        }
        std::sort(times.begin(),times.end());
        for(int i:ids)std::cout<<i;
        std::cout<<","<<size<<","<<direct<<","<<times[49]<<","<<times[94]<<","<<size*ids.size()/1e6/times[49]<<"\n";
    }
    return 0;
}
