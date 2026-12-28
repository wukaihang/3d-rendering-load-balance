// Audit-only replay of the transition between unmeasured warm-up and frame 0.
// The historical pre-fix comparison is preserved in the reset snapshot.
#define COORD_LIBRARY
#include <coord.cu>

int main(int argc, char **argv) {
    try {
        require(argc == 5 && getenv("DETAILS"), "usage: reset cells trace cards layer");
        ifstream in(argv[1], ios::ate | ios::binary);
        long bytes = long(in.tellg());
        require(bytes > 0 && bytes % sizeof(Cell) == 0, "cell file");
        vector<Cell> cells(bytes / sizeof(Cell));
        in.seekg(0);
        in.read(reinterpret_cast<char *>(cells.data()), bytes);
        require(bool(in), "read cells");
        const int cards = stoi(argv[3]);
        if (stoi(argv[4]))
            stable_sort(cells.begin(), cells.end(), [](const Cell &a, const Cell &b) {
                return a.loc / (DX * DY) < b.loc / (DX * DY);
            });
        Bench b(cells, cards);
        b.audit = true;
        auto gold = static_cast<Key *>(allocateGpu(2ull * 12 * N));

        cout << "trace,method,frame,wrong,payload,index,control,local,remote,global_key,color\n";
        for (const string view : {"z4e42", "z4e88"}) {
            auto script = trace(argv[2], view, "W6", 2);
            require(script.size() == 2 && !script[0].hidden[0] && !script[1].hidden[0], "two frames");
            Camera cams[] = {camera(script[0], 4, {}), camera(script[1], 4, {})};
            b.useBoxes = false;
            for (int i = 0; i < 2; ++i) {
                Image ref = b.draw(cams[i], 1, 0, true, true);
                CU(cudaMemcpy(gold + 3ull * N * i / 2, ref.keys, 12ull * N, cudaMemcpyDeviceToDevice));
            }
            b.useBoxes = true;
            vector<string> arms{"V", "incV", "final"};
            for (int r = 0; r < 36; ++r) {
                string key = view + "_" + to_string(r);
                for (int j = 0; j < 3; ++j) {
                    Plan p(arms[(j + r) % 3]);
                    // The main benchmark warms up without reading the audit.
                    for (int i = 0; i < 8; ++i)
                        b.frame(cams[0], p, !i, !i);
                    for (int i = 0; i < 2; ++i) {
                        auto img = b.frame(cams[i], p, !i, !i);
                        b.readout(key, p, i);
                        auto ref = imageAt(gold + 3ull * N * i / 2, 0, N);
                        auto v=verifyImage<true>(ref,img,b.auditErrors[0],"reset",0);
                        auto wrong=v.keys+v.colors;
                        cout << key << ',' << p.name << ',' << i << ',' << wrong << ',' << b.row.payload
                             << ',' << b.row.index << ',' << b.row.control
                             << ',' << audited(b.row.local,0,cards,true) << ','
                             << audited(b.row.remote,1,cards,cards>1 && p.name=="final")
                             << ',' << v.keys << ',' << v.colors << '\n';
                        require(wrong == 0, "global key or color mismatch");
                    }
                }
            }
        }
        require(b.details.good() && cout.good(), "writing regression data");
        return 0;
    } catch (const exception &e) {
        cerr << e.what() << '\n';
        return 1;
    }
}
