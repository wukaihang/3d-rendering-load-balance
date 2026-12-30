#pragma once
// Shared CPU/CUDA traversal. Fragment is the existing 16-byte candidate.
// Keeping next separately avoids padding a 20-byte node to 24 bytes.
#include "certificate.hpp"

struct ChainView {
    unsigned *head, *next;
    Fragment *pool;
    unsigned *minimum;

    template<bool bounded, bool count>
    BOTH Key query(unsigned p, const Camera &c, unsigned &visits) const {
        if constexpr (bounded)
            if (minimum[p] > orderedHeight(c.d)) return ~Key(0);
        Key best = ~Key(0);
        for (unsigned j = head[p]; j != ~0u; j = next[j]) {
            if constexpr (count) ++visits;
            Fragment f = pool[j];
            if (f.h <= c.d && !hidesCert(c, f.group) && f.key < best)
                best = f.key;
        }
        return best;
    }

    // Only on audit builds. The unculled, sorted reference has one entry per
    // primitive per pixel. Match every key, group and height, in any link order.
    BOTH bool matches(unsigned p, unsigned used, const Fragment *ref,
                      unsigned begin, unsigned end) const {
        unsigned n = 0, low = ~0u;
        for (unsigned j = head[p]; j != ~0u; j = next[j]) {
            if (j >= used || ++n > end - begin) return false;
            unsigned h = orderedHeight(pool[j].h);
            if (h < low) low = h;
        }
        if (n != end - begin || (minimum && low != minimum[p])) return false;
        for (unsigned i = begin; i < end; ++i) {
            if (i > begin && ref[i-1].key >= ref[i].key) return false;
            unsigned j = head[p];
            while (j != ~0u && pool[j].key != ref[i].key) j = next[j];
            if (j == ~0u || pool[j].group != ref[i].group ||
                orderedHeight(pool[j].h) != orderedHeight(ref[i].h)) return false;
        }
        return true;
    }
};
