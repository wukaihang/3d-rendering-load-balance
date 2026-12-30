#pragma once

// A portable pinned bounce buffer per destination. No device pointer crosses the link.
struct Transfer {
    unsigned char *stage = nullptr;
    cudaStream_t send{};
    void init() {
        stage = static_cast<unsigned char *>(allocatePinned(Slot::bytes(1)));
        CU(cudaStreamCreateWithFlags(&send, cudaStreamNonBlocking));
    }
    void copy(const Slot &src, Slot &dst, cudaStream_t receive, Sample &s, bool cancel = false) {
        require(src.gpu != dst.gpu && src.bin == dst.bin && src.bin < 2, "invalid staged transfer");
        const size_t bytes = sizeof(Fragment) * src.count;
        auto start = Clock::now();
        selectGpu(src.gpu);
        CU(cudaMemcpyAsync(stage, src.data, directoryBytes, cudaMemcpyDeviceToHost, send));
        if (bytes)
            CU(cudaMemcpyAsync(stage + poolStart, src.pool(), bytes, cudaMemcpyDeviceToHost, send));
        CU(cudaStreamSynchronize(send));
        s.download = elapsed(start);
        start = Clock::now();
        selectGpu(dst.gpu);
        if (cancel)
            return;
        CU(cudaMemcpyAsync(dst.data, stage, directoryBytes, cudaMemcpyHostToDevice, receive));
        if (bytes)
            CU(cudaMemcpyAsync(dst.pool(), stage + poolStart, bytes, cudaMemcpyHostToDevice, receive));
        CU(cudaStreamSynchronize(receive));
        dst.count = src.count;
        s.upload = elapsed(start);
    }
};

struct Probe {
    Slot *original[2], *fresh[2], *light;
    Transfer link;
    vector<string> log;

    void init(Renderer &r) {
        for (int bin : {0, 1}) {
            original[bin] = r.addSlot(bin);
            fresh[bin] = r.addSlot(bin);
        }
        light = r.addSlot(2);
        link.init();
    }
};
using Probes = array<Probe, cards>;

// Three layers project onto the same centre sample. Layers 1 and 2 have identical
// depth, with two triangles per layer. Check the winning file ID independently.
static void checkTies(Renderer &r, Slot *slot) {
    vector<Cell> cells;
    for (unsigned g : {0, 1, 2}) {
        float z = g == 2 ? 100.f : 200.f;
        cells.push_back({(g * DY + DY / 2) * DX + DX / 2, z, z, z, z});
    }
    auto boxes = makeBoxes(cells);
    auto saved = r.d;
    int count = r.count, blocks = r.blocks;
    r.count = int(cells.size());
    r.blocks = int(boxes.size());
    r.d.cells = static_cast<Cell *>(allocateGpu(sizeof(Cell) * r.count));
    r.d.boxes = static_cast<Bounds *>(allocateGpu(sizeof(Bounds) * r.blocks));
    CU(cudaMemcpy(r.d.cells, cells.data(), sizeof(Cell) * r.count, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(r.d.boxes, boxes.data(), sizeof(Bounds) * r.blocks, cudaMemcpyHostToDevice));
    Camera c{{0, 2200, 0}, {2200, 0, 0}, {0, 0, 1}, {0, 0, 1}, 2, W, H, {1, 2, 3}};
    auto verify = [&](Op op, int id) {
        r.draw(op, c, slot, true);
        Key k;
        CU(cudaMemcpy(&k, r.d.image.keys + H / 2 * W + W / 2, sizeof(k), cudaMemcpyDeviceToHost));
        require(id < 0 ? k == ~Key(0) : unsigned(k) == unsigned(id), "tie or layer restoration");
    };
    verify(Op::Build, -1);
    c.hidden[2] = 0;
    verify(Op::Hot, 4);
    c.hidden[1] = 0;
    verify(Op::Hot, 2);
    c.hidden[0] = 0;
    verify(Op::Hot, 0);
    c.d = nextafterf(200.f / Scale, -INFINITY);
    verify(Op::Hot, 4);
    c.d = 200.f / Scale;
    verify(Op::Hot, 0);
    c.d = nextafterf(c.d, INFINITY);
    verify(Op::Hot, 0);
    CU(cudaFree(r.d.cells));
    CU(cudaFree(r.d.boxes));
    r.d = saved;
    r.count = count;
    r.blocks = blocks;
}

// All four workers use distinct source slots and distinct destination slots.
static Sample copyQuery(Renderer &r, Probes &probes, int src, int bin, Camera c, bool check) {
    auto &dst = *probes[r.id].fresh[bin];
    auto &origin = probes[src];
    Sample stages;
    auto start = Clock::now();
    origin.link.copy(*origin.original[bin], dst, r.d.stream, stages);
    auto s = r.draw(Op::Hot, c, &dst, false, {}, true);
    s.ms = elapsed(start);
    s.download = stages.download;
    s.upload = stages.upload;
    if (check)
        r.audit(c, r.d.image);
    return s;
}

static void auditTrace(Farm &farm, Probes &probes, const Trace &t, ofstream &log) {
    int bin = binFor(t.zoom);
    auto edit = [&](int user, int step) {
        Camera c = t.frames.at((user * 17 + step) % 180);
        c.hidden[0] = step % 2 ? 1 : 0;
        c.hidden[1] = step % 2 ? 2 : 0;
        c.hidden[2] = 0;
        if (step == 0)
            c.d = -2.f;
        if (step % 4 == 2)
            c.d = 2.f;
        return c;
    };
    array<unsigned, cards> edgeTests{};
    parallel([&](int g) {
        auto &r = farm[g];
        auto &p = probes[g];
        auto home = p.original[bin];
        // Build while clipped away. The next two calls restore visible fragments.
        r.draw(Op::Build, edit(g, 0), home, true);
        edgeTests[g] = r.checkEdges(*home);
        r.draw(Op::Hot, edit(g, 1), home, true);
        r.draw(Op::Hot, edit(g, 2), home, true);
        // Keep the previous non-empty result deliberately and compare it to an empty frame.
        r.full(edit(g, 0), r.truth, false);
        cellColors<<<N / 256, 256, 0, r.d.stream>>>(r.d.cells, r.truth);
        CU(cudaMemsetAsync(r.errors, 0, sizeof(PixelAudit), r.d.stream));
        compareAudit<true><<<N / 256, 256, 0, r.d.stream>>>(r.truth, r.d.image, r.errors);
        PixelAudit wrong{};
        CU(cudaMemcpyAsync(&wrong, r.errors, sizeof(wrong), cudaMemcpyDeviceToHost, r.d.stream));
        CU(cudaStreamSynchronize(r.d.stream));
        require(wrong.first && wrong.keys && wrong.colors, "missed stale output");
        Camera a = edit(g, 2), b = a;
        b.r.x = nextafterf(b.r.x, INFINITY);
        require(!sameView(a, b), "one-ULP view change was missed");
        r.draw(Op::Build, b, p.fresh[bin], true);
        r.draw(Op::Build, a, home, true);
        r.draw(Op::LightStart, edit(g, 0), p.light, true);
        for (int step = 1; step <= 16; ++step)
            r.draw(Op::LightEdit, edit(g, step), p.light, true, edit(g, step - 1));
    });
    for (int g = 0; g < cards; ++g)
        log << t.name << ',' << g << ',' << g << ",local,0,22," << edgeTests[g] << ",1,0,0\n";

    for (int shift : {1, 2, 3}) {
        for (int gap : {1, 2, 4, 8, 16}) {
            parallel([&](int g) {
                int src = (g + cards - shift) % cards;
                for (int i = 1; i <= gap; ++i)
                    farm[g].draw(Op::Direct, edit(src, i), nullptr, true);
            });
            parallel([&](int g) {
                auto home = probes[g].original[bin];
                farm[g].draw(Op::Hot, edit(g, gap + 1), home, true);
                farm[g].draw(Op::Hot, edit(g, gap + 2), home, true);
            });
            for (int g = 0; g < cards; ++g)
                log << t.name << ',' << g << ',' << (g + shift) % cards << ",D-H," << gap << ',' << gap + 2
                    << ",0,0,0,0\n";
        }
        parallel([&](int g) {
            int src = (g + cards - shift) % cards;
            auto &r = farm[g];
            auto target = probes[g].fresh[bin];
            r.draw(Op::Direct, edit(src, 1), nullptr, true);
            r.draw(Op::Build, edit(src, 2), target, true);
            r.draw(Op::Hot, edit(src, 3), target, true);
            Sample partial;
            probes[src].link.copy(*probes[src].original[bin], *target, r.d.stream, partial, true);
            // The interrupted handoff must leave the original usable.
            r.draw(Op::Hot, edit(g, 4), probes[g].original[bin], true);
            copyQuery(r, probes, src, bin, edit(src, 5), true);
            r.draw(Op::Hot, edit(src, 6), target, true);
        });
        for (int g = 0; g < cards; ++g)
            log << t.name << ',' << g << ',' << (g + shift) % cards << ",D-R-H-cancel-H-C-H,0,6,0,0,0,0\n";
    }
    for (int shift : {1, 2, 3, 1, 2, 3})
        parallel([&](int g) {
            int src = (g + cards - shift) % cards;
            farm[g].draw(Op::Direct, edit(src, shift), nullptr, true);
        });
    parallel([&](int g) { farm[g].draw(Op::Hot, edit(g, 8), probes[g].original[bin], true); });
    for (int g = 0; g < cards; ++g)
        log << t.name << ',' << g << ',' << g << ",rotate-H,6,7,0,0,0,0\n";
}

static void record(Probe &p, const Trace &t, int rep, int frame, int src, int dst, int order,
                   const string &condition, const string &action, const Sample &s, size_t tableBytes) {
    if (rep < 0)
        return;
    ostringstream row;
    row << fixed << setprecision(6) << t.name << ',' << t.zoom << ',' << rep << ',' << frame << ',' << src
        << ',' << dst << ',' << condition << ',' << order << ',' << action << ',' << s.ms << ',' << s.gpuMs
        << ',' << s.fill << ',' << s.sort << ',' << s.lower << ',' << s.query << ',' << s.color << ','
        << s.download << ',' << s.upload << ',' << tableBytes << ',' << (action == "C" ? tableBytes * 2 : 0)
        << '\n';
    p.log.push_back(row.str());
}

static void measureLocal(Farm &farm, Probes &probes, const Trace &t, mt19937 &rng) {
    const int bin = binFor(t.zoom);
    auto &cams = t.frames;
    for (int rep = -10; rep < 30; ++rep) {
        int f = 8 + (rep + 10) * 4;
        Camera c = cams[f], prior = cams[f - 1];
        vector<string> actions{"B", "H", "V", "B1", "B4", "B8", "L0", "L1", "D"};
        shuffle(actions.begin(), actions.end(), rng);
        for (int i = 0; i < int(actions.size()); ++i) {
            const auto &action = actions[i];
            const int shift = 1 + (rep + 10) % 3;
            parallel([&](int g) {
                auto &r = farm[g];
                auto &p = probes[g];
                auto target = p.fresh[bin];
                Op op = Op::Direct;
                if (action == "H") {
                    op = Op::Hot;
                    target = p.original[bin];
                } else if (action.front() == 'B') {
                    int delay = action.size() == 1 ? 0 : action.back() - '0';
                    for (int j = f - delay; j < f; ++j)
                        r.draw(Op::Direct, cams[j], nullptr, false);
                    op = Op::Build;
                } else if (action.front() == 'L') {
                    target = p.light;
                    op = action == "L0" ? Op::LightStart : Op::LightEdit;
                    if (op == Op::LightEdit)
                        r.draw(Op::LightStart, prior, target, false);
                }
                auto s = r.draw(op, c, target, false, prior, true);
                int src = action == "D" ? (g + cards - shift) % cards : g;
                record(p, t, rep, f, src, g, i, "local", action, s, op == Op::Direct ? 0 : target->useful());
            });
            if (action == "D") {
                parallel([&](int g) {
                    auto &p = probes[g];
                    auto s = farm[g].draw(Op::Hot, c, p.original[bin], false, {}, true);
                    record(p, t, rep, f, (g + shift) % cards, g, i, "local", "return", s,
                           p.original[bin]->useful());
                });
            }
        }
    }
}

static void measureLinks(Farm &farm, Probes &probes, const Trace &t, mt19937 &rng) {
    int bin = binFor(t.zoom);
    // Alternate isolated and contested copies. Each event pair uses identical parameters.
    for (int rep = -10; rep < 30; ++rep) {
        int frame = 8 + (rep + 10) * 4;
        auto c = t.frames[frame];
        vector<int> shifts{1, 2, 3};
        shuffle(shifts.begin(), shifts.end(), rng);
        for (int shift : shifts) {
            for (int block = 0; block < 2; ++block) {
                bool ring = (block + rep + 10) % 2;
                string condition = ring ? "ring" : "isolated";
                bool firstCopy = rng() & 1;
                for (int order = 0; order < 2; ++order) {
                    bool copy = firstCopy != bool(order);
                    auto measure = [&](int dst) {
                        int src = (dst + cards - shift) % cards;
                        auto &p = probes[dst];
                        auto s = copy ? copyQuery(farm[dst], probes, src, bin, c, false)
                                      : farm[dst].draw(Op::Build, c, p.fresh[bin], false, {}, true);
                        require(p.fresh[bin]->count == probes[src].original[bin]->count,
                                "same-view pool length mismatch");
                        record(p, t, rep, frame, src, dst, order, condition, copy ? "C" : "R", s,
                               p.fresh[bin]->useful());
                    };
                    if (ring) {
                        atomic<int> ready{0};
                        parallel([&](int g) {
                            ++ready;
                            while (ready.load() != cards)
                                this_thread::yield();
                            measure(g);
                        });
                    } else {
                        for (int dst = 0; dst < cards; ++dst) {
                            selectGpu(dst);
                            measure(dst);
                        }
                    }
                }
            }
        }
    }
}

// Sensitivity test: a different mailbox on GPU 0 for each remote executor.
static void measureDelivery(Farm &farm, Probes &probes, const Trace &t, ofstream &log, mt19937 &rng) {
    selectGpu(0);
    Image out[cards]{farm[0].d.image};
    cudaStream_t receive[cards]{};
    for (int g = 1; g < cards; ++g) {
        out[g] = imageAt(allocateGpu(pixelsBytes), 0, N);
        CU(cudaStreamCreateWithFlags(&receive[g], cudaStreamNonBlocking));
    }
    array<Sample, cards> times;
    for (int rep = -10; rep < 30; ++rep) {
        auto c = t.frames[8 + 4 * (rep + 10)];
        bool firstHot = rng() & 1;
        for (int k : {0, 1}) {
            bool hot = firstHot != bool(k);
            atomic<int> ready{0};
            parallel([&](int g) {
                auto &r = farm[g];
                ++ready;
                while (ready.load() != cards)
                    this_thread::yield();
                auto &s = times[g];
                s = r.draw(hot ? Op::Hot : Op::Direct, c, probes[g].original[binFor(t.zoom)], false);
                if (!g)
                    return;
                auto host = probes[g].link.stage;
                auto start = Clock::now();
                CU(cudaMemcpyAsync(host, r.d.image.keys, pixelsBytes, cudaMemcpyDeviceToHost, r.d.stream));
                CU(cudaStreamSynchronize(r.d.stream));
                s.download = elapsed(start);
                start = Clock::now();
                selectGpu(0);
                CU(cudaMemcpyAsync(out[g].keys, host, pixelsBytes, cudaMemcpyHostToDevice, receive[g]));
                CU(cudaStreamSynchronize(receive[g]));
                s.upload = elapsed(start);
            });
            for (int g = 0; g < cards; ++g) {
                farm[0].audit(c, out[g]);
                if (rep < 0)
                    continue;
                auto &s = times[g];
                log << t.name << ',' << t.zoom << ',' << rep << ',' << g << ',' << (hot ? 'H' : 'D') << ','
                    << s.ms << ',' << s.download << ',' << s.upload << ',' << (g ? pixelsBytes * 2 : 0)
                    << ",0,0\n";
            }
        }
    }
    for (int g = 1; g < cards; ++g) {
        CU(cudaFree(out[g].keys));
        CU(cudaStreamDestroy(receive[g]));
    }
    require(bool(log.flush()), "delivery log");
}

static void calibrate(Farm &farm, const vector<Trace> &traces, const string &out, bool auditOnly) {
    Probes probes;
    parallel([&](int g) { probes[g].init(farm[g]); });
    ofstream log(out + "/audit.csv");
    log << "trace,src,dst,path,gap,frames,threshold_checks,detected_stale,key_diff,color_diff\n";
    parallel([&](int g) { checkTies(farm[g], probes[g].fresh[0]); });
    for (int g = 0; g < cards; ++g)
        log << "synthetic," << g << ',' << g << ",tie,0,7,0,0,0,0\n";
    int cases = 0;
    for (const auto &t : traces) {
        if (t.epochs.back() != 1)
            continue;
        cerr << "audit " << t.name << '\n';
        auditTrace(farm, probes, t, log);
        ++cases;
    }
    require(cases == 4 && log.flush(), "incomplete forced audit");
    if (auditOnly)
        return;
    ofstream samples(out + "/samples.csv");
    ofstream delivery(out + "/delivery.csv");
    delivery << "trace,zoom,round,gpu,action,ms,d2h_ms,h2d_ms,wire_bytes,key_diff,color_diff\n"
             << fixed << setprecision(6);
    samples << "trace,zoom,round,frame,src,dst,condition,order,action,ms,gpu_ms,fill_ms,sort_ms,"
               "lower_ms,query_ms,color_ms,d2h_ms,h2d_ms,table_bytes,wire_bytes\n";
    mt19937 rng(4100);
    for (const auto &t : traces) {
        if (t.epochs.back() != 1)
            continue;
        cerr << "calibrate " << t.name << '\n';
        int bin = binFor(t.zoom);
        parallel([&](int g) { farm[g].draw(Op::Build, t.frames.front(), probes[g].original[bin], true); });
        measureLocal(farm, probes, t, rng);
        measureLinks(farm, probes, t, rng);
        measureDelivery(farm, probes, t, delivery, rng);
        for (auto &p : probes) {
            for (const auto &row : p.log)
                samples << row;
            p.log.clear();
        }
        require(bool(samples.flush()), "timing log");
    }
}
