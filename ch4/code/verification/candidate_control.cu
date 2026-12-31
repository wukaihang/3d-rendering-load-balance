#include "range_core.cuh"

namespace {
// The reference enumerator sees the original key-ordered records only.
struct Distinct {
    int groups[4] = {};
    int count = 0;

    __device__ bool insert(int group) {
        if (count == 4) return false;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if (groups[i] == group) return false;
        groups[count++] = group;
        return true;
    }
};

struct OrderStats {
    unsigned pairs, reversed, ties, onCut, exceptionalPixels, affectedPixels;
};

// For orthographic rays with nonzero normal/eye dot product, departures
// from monotone height order and exact hits on a cut need separate checks.
__global__ void checkHeightOrder(Table src, bool positive, float cut, OrderStats *stats) {
    unsigned p = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned begin = src.offset[p], end = src.offset[p + 1];
    if (begin == end) return;
    unsigned reversed = 0, ties = 0, hits = 0;
    unsigned full = 0, left = 0, right = 0, simpleLeft = 0, simpleRight = 0;
    Four prefix;
    Distinct prior;
    float previous = 0;
    for (unsigned i = begin; i < end; ++i) {
        auto f = src.pool[i];
        if (i != begin) {
            if (src.pool[i - 1].key >= f.key) asm("trap;");
            reversed += positive ? f.h > previous : f.h < previous;
            ties += f.h == previous;
        }
        previous = f.h;
        hits += f.h == cut;
        simpleLeft += f.h < cut;
        simpleRight += f.h >= cut || prior.insert(f.group);
        float stop = prefix.visit(f);
        if (f.h >= stop) continue;
        ++full;
        left += f.h < cut;
        right += stop > cut;
    }
    bool exception = reversed || (positive && (ties || hits));
    bool affected = positive ? (full != end - begin || left != simpleLeft || right != simpleRight)
                             : (full != right);
    if (!exception && affected) asm("trap;");
    atomicAdd(&stats->pairs, end - begin - 1);
    if (reversed) atomicAdd(&stats->reversed, reversed);
    if (ties) atomicAdd(&stats->ties, ties);
    if (hits) atomicAdd(&stats->onCut, hits);
    if (exception) atomicAdd(&stats->exceptionalPixels, 1u);
    if (affected) atomicAdd(&stats->affectedPixels, 1u);
}

__device__ unsigned probe(Table src, unsigned begin, unsigned end, float threshold,
                          unsigned char *included) {
    Distinct first;
    unsigned added = 0;
    for (unsigned j = begin; j < end && first.count != 4; ++j) {
        auto f = src.pool[j];
        if (f.h <= threshold && first.insert(f.group) && !included[j]) {
            included[j] = 1;
            ++added;
        }
    }
    return added;
}

__global__ void enumerateHeights(Table src, float left, float right, unsigned char *included,
                                 unsigned *counts) {
    unsigned p = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned start = src.offset[p], end = src.offset[p + 1];
    unsigned n = probe(src, start, end, left, included);
    for (unsigned i = start; i < end; ++i) {
        float h = src.pool[i].h;
        if (left < h && h < right) n += probe(src, start, end, h, included);
    }
    counts[p] = n;
}

template<bool simple, bool write>
__global__ void packControl(Table src, float left, float right, const unsigned char *included,
                            unsigned *counts, const unsigned *offset, Fragment *pool, unsigned *low) {
    unsigned p = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned n = 0, minimum = ~0u;
    Distinct prior;
    for (unsigned i = src.offset[p]; i < src.offset[p + 1]; ++i) {
        auto f = src.pool[i];
        if constexpr (simple) {
            if (f.h >= right || (f.h < left && !prior.insert(f.group))) continue;
        } else if (!included[i]) continue;
        if constexpr (write) {
            if (offset[p] + n >= offset[p + 1]) asm("trap;");
            pool[offset[p] + n] = f;
            minimum = min(minimum, orderedHeight(f.h));
        }
        ++n;
    }
    if constexpr (write) {
        if (offset[p] + n != offset[p + 1]) asm("trap;");
        low[p] = minimum;
    } else counts[p] = n;
}

// Compare each retained record, including height bits and layer, before timing.
__global__ void checkUnion(Table src, Table exact, const unsigned char *included,
                           float left, float right, unsigned *probes) {
    unsigned p = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned pos = exact.offset[p], count = 1;
    for (unsigned i = src.offset[p]; i < src.offset[p + 1]; ++i) {
        auto f = src.pool[i];
        count += left < f.h && f.h < right;
        if (!included[i]) continue;
        if (pos >= exact.offset[p + 1]) asm("trap;");
        auto g = exact.pool[pos++];
        if (f.key != g.key || f.group != g.group ||
            __float_as_uint(f.h) != __float_as_uint(g.h)) asm("trap;");
    }
    if (pos != exact.offset[p + 1]) asm("trap;");
    atomicAdd(probes, count);
}

struct ExtendedMask {
    int groups[5], count;
};

// The narrow Camera holds only three layers. Evaluate a wider mask on the
// complete source table, before any conversion to a three-entry Camera mask.
__global__ void fallbackQuery(Table full, float threshold, ExtendedMask mask, Key *out) {
    unsigned p = blockIdx.x * blockDim.x + threadIdx.x;
    Key best = ~Key(0);
    for (unsigned i = full.offset[p]; i < full.offset[p + 1]; ++i) {
        auto f = full.pool[i];
        if (f.h > threshold) continue;
        bool hidden = false;
        for (int k = 0; k < mask.count; ++k) hidden |= mask.groups[k] == f.group;
        if (!hidden) {
            best = f.key;
            break;
        }
    }
    out[p] = best;
}

struct MaskedRedraw {
    unsigned flags[5];
    float threshold;
    Key *keys;

    __device__ void operator()(int p, Key key, float h, int g) const {
        if (h <= threshold && !(flags[g / 32] & (1u << (g % 32)))) atomicMin(keys + p, key);
    }
};

void checkWide(Bench &engine, const vector<int> &groups, Camera c, Table full,
               Image out, Image ref, unsigned *errors) {
    auto cells = engine.gpu[0].cells;
    require(groups.size() >= 5, "need five layers");
    for (int k : {4, 5}) {
        ExtendedMask mask{};
        mask.count = k;
        MaskedRedraw draw{{}, c.d, ref.keys};
        for (int i = 0; i < k; ++i) {
            int g = groups[i];
            mask.groups[i] = g;
            draw.flags[g / 32] |= 1u << (g % 32);
        }
        CU(cudaMemset(ref.keys, 0xff, sizeof(Key) * N));
        cellsKernel<true><<<(engine.count + CLUSTER - 1) / CLUSTER, CLUSTER>>>(
            cells, 0, engine.count, c, ref, {}, nullptr, nullptr, nullptr, {}, draw);
        cellColors<<<N/256, 256>>>(cells, ref);
        fallbackQuery<<<N/256, 256>>>(full, c.d, mask, out.keys);
        cellColors<<<N/256, 256>>>(cells, out);
        comparePixels<<<N/256, 256>>>(ref, out, errors);
        CU(cudaGetLastError());
        CU(cudaDeviceSynchronize());
    }
}

struct Control {
    Builder builder;
    unsigned *probes = static_cast<unsigned *>(allocateGpu(sizeof(unsigned)));
    unsigned *errors = static_cast<unsigned *>(allocateGpu(sizeof(unsigned)));
    OrderStats *stats = static_cast<OrderStats *>(allocateGpu(sizeof(OrderStats)));
    Image ref = imageAt(allocateGpu(12ull * N), 0, N);
    unsigned char *included = nullptr;

    template<bool simple>
    Table build(Table src, float left, float right, unsigned raw, unsigned &n) {
        auto &s = builder.scratch;
        CU(cudaMemset(s.cursor + N, 0, sizeof(unsigned)));
        if constexpr (simple) {
            packControl<true, false><<<N/256, 256>>>(src, left, right, nullptr, s.cursor,
                                                     nullptr, nullptr, nullptr);
        } else {
            CU(cudaMemset(included, 0, raw));
            enumerateHeights<<<N/256, 256>>>(src, left, right, included, s.cursor);
        }
        CU(cub::DeviceScan::ExclusiveSum(s.temp, s.scratch, s.cursor, s.offset, N + 1));
        CU(cudaMemcpy(&n, s.offset + N, sizeof(n), cudaMemcpyDeviceToHost));
        require(n <= raw, "control size");
        packControl<simple, true><<<N/256, 256>>>(src, left, right, included, nullptr,
                                                  s.offset, s.pool, builder.low);
        return {s.offset, s.pool, builder.low};
    }

    void measure(Bench &engine, Sequence &seq, const vector<int> &groups,
                 const string &view, int begin, ofstream &log, ofstream &orders) {
        CU(cudaMemset(errors, 0, sizeof(unsigned)));
        auto cam = seq.cams[begin];
        Edges e = grid(cam);
        Image out = engine.frame(cam, Plan("sortedH"), true, true);
        require(!engine.row.fallback && engine.row.moved, "source table unavailable");
        auto &list = engine.lists[0];
        Table src{list.offset, list.pool, engine.lowerBound[0]};
        unsigned raw = checkedPoolSize(*list.sizeHost);
        auto counts = Costs(builder.profile(list, e));
        int cut = counts.cut();
        float alignment = dot3(cam.n, cam.eye);
        require(alignment != 0, "parallel clipping plane normal and screen plane");
        CU(cudaMemset(stats, 0, sizeof(OrderStats)));
        checkHeightOrder<<<N/256, 256>>>(src, alignment > 0, e.x[cut], stats);
        CU(cudaGetLastError());
        OrderStats result;
        CU(cudaMemcpy(&result, stats, sizeof(result), cudaMemcpyDeviceToHost));
        orders << view << ',' << begin << ',' << cut << ',' << setprecision(9) << alignment
               << ',' << result.pairs << ',' << result.reversed << ',' << result.ties
               << ',' << result.onCut << ',' << result.exceptionalPixels << ','
               << result.affectedPixels << endl;
        require(orders.good(), "height order log");
        auto &scratch = builder.scratch;
        scratch.reserve(nullptr, raw);
        included = static_cast<unsigned char *>(allocateGpu(raw));
        checkWide(engine, groups, seq.cams[begin + 44], src, out, ref, errors);
        for (auto span : {pair{0, bins}, pair{0, cut}, pair{cut, bins}}) {
            int l = span.first, r = span.second;
            float left = e.x[l], right = e.x[r];
            unsigned wanted = counts.at(l, r), actual, queries;
            build<false>(src, left, right, raw, actual);
            require(wanted == actual, "enumeration size");
            Table exact = builder.build(list, e, l, r, wanted);
            CU(cudaMemset(probes, 0, sizeof(unsigned)));
            checkUnion<<<N/256, 256>>>(src, exact, included, left, right, probes);
            CU(cudaGetLastError());
            CU(cudaMemcpy(&queries, probes, sizeof(queries), cudaMemcpyDeviceToHost));
            for (int round = -1; round < 5; ++round) {
                for (int op = 0; op < 3; ++op) {
                    int arm = (round + 1 + op) % 3;
                    const char *names[] = {"exact", "top4", "simple"};
                    unsigned n = wanted;
                    auto start = Clock::now();
                    Table table;
                    if (arm == 0) table = builder.build(list, e, l, r, wanted);
                    else if (arm == 1) table = build<false>(src, left, right, raw, n);
                    else table = build<true>(src, left, right, raw, n);
                    double ms = finish(start);
                    require(arm == 2 ? n >= wanted : n == wanted, "unexpected size");
                    int frames = 0;
                    double latency = 0;
                    for (int i = begin; i < begin + 90; ++i) {
                        auto q = seq.cams[i];
                        require(sameViewCert(cam, q), "view changed");
                        if (q.d < left || q.d >= right) continue;
                        ++frames;
                        start = Clock::now();
                        query(q, table, out, engine.gpu[0].cells);
                        latency += finish(start);
                        if (round == -1) {
                            comparePixels<<<N/256, 256>>>(seq.reference(i), out, errors);
                            CU(cudaGetLastError());
                        }
                    }
                    if (round == -1) {
                        CU(cudaDeviceSynchronize());
                        continue;
                    }
                    size_t workspace = 4ull * (N + 1) + sizeof(Key) + scratch.scratch;
                    if (arm == 1) workspace += raw;
                    log << view << ',' << begin << ',' << l << ',' << r << ',' << round
                        << ',' << names[arm] << ',' << raw << ',' << n << ',' << frames
                        << ',' << (arm == 1 ? queries : 0) << ',' << workspace << ','
                        << ms << ',' << latency << '\n';
                }
            }
        }
        CU(cudaFree(included));
        unsigned bad;
        CU(cudaMemcpy(&bad, errors, sizeof(bad), cudaMemcpyDeviceToHost));
        require(!bad, "image mismatch");
        log.flush();
        require(log.good(), "write failure");
        cout << view << ' ' << begin << " images=540 wide=2 mismatches=" << bad << endl;
    }
};
}  // namespace

int main(int argc, char **argv) {
    try {
        require(argc == 5, "usage: candidate_control cells.bin trace.csv view out.csv");
        selectGpu(0);
        string view = argv[3];
        require(view == "P1" || view == "P4" || view == "Q1" || view == "Q4", "view");
        vector<int> groups;
        auto data = loadCells(argv[1], groups);
        Plan plan("sortedH");
        Bench engine(data, 1, &plan);
        Sequence seq(argv[2], "new" + view + "d90", view[1] - '0', groups);
        seq.prepare(engine, static_cast<Key *>(allocateGpu(12ull * N * 180)));
        ofstream log(argv[4]);
        ofstream orders(string(argv[4]) + ".order");
        orders << "view,begin,cut,alignment,pairs,reversed,ties,on_cut,exceptional,affected\n";
        log << "view,begin,left,right,round,method,raw,kept,frames,probes,workspace_bytes,"
               "build_ms,query_ms\n" << fixed << setprecision(6);
        Control test;
        for (int begin : {0, 90}) test.measure(engine, seq, groups, view, begin, log, orders);
        return 0;
    } catch (const exception &e) {
        cerr << e.what() << endl;
        return 1;
    }
}
