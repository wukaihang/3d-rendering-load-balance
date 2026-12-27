// Timed rendering has the same two maps for both layouts. The canonical
// extra copy exists on GPU 0 for reference generation only.
struct StableLayout {
    const unsigned *forward[4]{}, *inverse[4]{};
    Cell *canonical=nullptr, *saved=nullptr;

    void install(int g, bool raw) {
        selectGpu(g);
        const unsigned *f=raw?nullptr:forward[g], *r=raw?nullptr:inverse[g];
        CU(cudaMemcpyToSymbol(physicalToFile,&f,sizeof(f)));
        CU(cudaMemcpyToSymbol(fileToPhysical,&r,sizeof(r)));
    }
    void reference(Cell *&cells, bool raw) {
        if (raw) {saved=cells; cells=canonical;} else cells=saved;
        install(0,raw);
    }
    StableLayout(vector<Cell> &data, int cards, bool layered) {
        selectGpu(0);
        const size_t n=data.size(), bytes=n*sizeof(unsigned);
        canonical=(Cell *)allocateGpu(n*sizeof(Cell));
        CU(cudaMemcpy(canonical,data.data(),n*sizeof(Cell),cudaMemcpyHostToDevice));
        vector<unsigned> order(n),back(n);
        if (layered) {
            // Stable counting sort by layer, preserving input order within it.
            vector<unsigned> offsets(134,0);
            for (auto c:data) offsets.at(1+c.loc/(DX*DY))++;
            partial_sum(offsets.begin(),offsets.end(),offsets.begin());
            for (unsigned i=0;i<n;++i) order[offsets[data[i].loc/(DX*DY)]++]=i;
        } else iota(order.begin(),order.end(),0u);
        for (unsigned i=0;i<n;++i) back[order[i]]=i;
        for (unsigned i=0;i<n;++i) require(order[back[i]]==i,"non-bijective stable layout");
        if (layered) {
            vector<Cell> arranged(n);
            for (unsigned i=0;i<n;++i) arranged[i]=data[order[i]];
            data.swap(arranged);
        }
        for(int g=0;g<cards;g++) {
            selectGpu(g);
            auto f=(unsigned *)allocateGpu(bytes), r=(unsigned *)allocateGpu(bytes);
            CU(cudaMemcpy(f,order.data(),bytes,cudaMemcpyHostToDevice));
            CU(cudaMemcpy(r,back.data(),bytes,cudaMemcpyHostToDevice));
            forward[g]=f; inverse[g]=r;
            install(g,false);
        }
        selectGpu(0);
        cerr<<"layout "<<(layered?"layer":"row")<<" bijection verified, map bytes per GPU "<<2*bytes<<"\n";
    }
};
