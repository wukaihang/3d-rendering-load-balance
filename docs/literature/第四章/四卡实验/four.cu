#include "render.cuh"

struct Trace {
    string name;
    int zoom;
    vector<Camera> frames;
    vector<int> epochs;
};

static vector<Trace> readTraces(const string &path) {
    ifstream input(path);
    vector<Trace> traces;
    string name;
    while (input >> name) {
        int zoom, frame, epoch;
        input >> zoom >> frame >> epoch;
        binFor(zoom);
        Camera cam{};
        cam.w = W;
        cam.h = H;
        auto coord = [&] {
            unsigned value = 0;
            input >> value;
            return fromBits(value);
        };
        for (auto v : {&cam.u, &cam.r, &cam.n, &cam.eye})
            *v = V{coord(), coord(), coord()};
        cam.d = coord();
        for (auto &layer : cam.hidden)
            input >> layer;
        require(bool(input), "incomplete camera record");
        checkCamera(cam);
        if (!frame)
            traces.push_back({name, zoom, {}, {}});
        auto &t = traces.at(traces.size() - 1);
        require(t.name == name && t.zoom == zoom && frame == int(t.frames.size()), "bad frame order");
        int prev = frame ? t.epochs.back() : 0;
        require(epoch == prev + 1 || (frame && epoch == prev && sameView(cam, t.frames.back())),
                "changed projection without new epoch");
        t.frames.push_back(cam);
        t.epochs.push_back(epoch);
    }
    require(input.eof() && !traces.empty(), "missing camera list");
    for (auto &t : traces)
        require(t.frames.size() == 180, "expected 180 frames per trace");
    return traces;
}

static void hardware(Farm &farm, const string &out) {
    ofstream csv(out + "/hardware.csv");
    csv << "src,dst,can_access,pci_bus,worker_cpu,cells,boxes,free_before,free_workspace,free_slots,"
           "reserved\n";
    for (int g = 0; g < cards; ++g) {
        auto &r = farm[g];
        selectGpu(g);
        size_t free, total;
        CU(cudaMemGetInfo(&free, &total));
        char bus[32];
        CU(cudaDeviceGetPCIBusId(bus, sizeof(bus), g));
        for (int dst = 0; dst < cards; ++dst) {
            if (g == dst)
                continue;
            int peer;
            CU(cudaDeviceCanAccessPeer(&peer, g, dst));
            csv << g << ',' << dst << ',' << peer << ',' << bus << ',' << cpuFor(g) << ',' << r.count << ','
                << r.blocks << ',' << r.initialFree << ',' << r.workspaceFree << ',' << free << ','
                << r.reserved << '\n';
        }
    }
    require(bool(csv.flush()), "hardware log");
}

#include "calibrate.cuh"
#include "replay.cuh"

int main(int argc, char **argv) {
    try {
        require(argc >= 5, "usage: four mode cells.bin traces.txt output [options]");
        string mode(argv[1]), out(argv[4]);
        auto traces = readTraces(argv[3]);
        Farm farm;
        prepare(farm, argv[2]);
        if (mode == "audit" || mode == "calibrate") {
            calibrate(farm, traces, out, mode == "audit");
        } else if (mode == "online") {
            online(farm, traces, out);
        } else {
            throw runtime_error("unknown mode");
        }
        hardware(farm, out);
        return 0;
    } catch (const exception &e) {
        cerr << e.what() << '\n';
        return 1;
    }
}
