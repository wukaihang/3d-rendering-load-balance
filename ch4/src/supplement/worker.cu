// Four processes share a release clock. Each one owns its local session states.
#include "session.cuh"

int main(int argc, char **argv) {
    try {
        require(argc == 3, "usage: worker prefix trace.csv");
        selectGpu(0);
        CU(cudaFree(nullptr));
        int count;
        require(bool(cin >> count) && count > 0, "missing session count");
        vector<Replica> local(count);
        study::load(local, argv[1], study::q1(argv[2]));
        cout << "loaded" << endl;
        int block;
        while (cin >> block && block >= 0) {
            study::replay(local, argv[1], block, [](int, Clock::time_point, auto &) {});
            cout << "done " << block << ' ' << study::memoryUsed() << endl;
        }
        require(cin && block == -1, "unexpected worker exit");
        return 0;
    } catch (const exception &e) {
        cerr << e.what() << endl;
        return 1;
    }
}
