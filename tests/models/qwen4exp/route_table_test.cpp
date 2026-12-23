// Item #30: the online per-layer transition table must beat persistence on a synthetic routing sequence.
// Persistence predicts the layer's own top-1 again; the table learns, from the doorbell rings, which expert the
// next layer routes to most and predicts that.  The frozen router still decides, so this only compares prefetch
// hit rates.  Host-only, no GPU.

#include "models/qwen4exp/decode/verify/route_table.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

namespace {
using basalt::core::verify_detail::RouteTable;

// The synthetic router.  Every layer has a hot set; adjacent layers share part of it, so a token's experts bleed
// into the next layer (the overlap persistence rides).  Each slot picks from the layer's hot set with probability
// `q` and uniformly otherwise; with probability `r` it carries the previous layer's expert in the same slot.
struct Synth {
    int E, L, k, W;
    double q, r;
    std::vector<std::vector<int>> hot;  // [layer] hot expert ids

    explicit Synth(int E_, int L_, int k_, int W_, double q_, double r_, int h, int s, unsigned seed)
        : E(E_), L(L_), k(k_), W(W_), q(q_), r(r_) {
        std::mt19937 rng(seed);
        hot.assign(L, {});
        std::vector<int> prev;
        for (int l = 0; l < L; ++l) {
            std::vector<int> cur;
            // share s experts with the previous layer's hot set, fill the rest fresh
            int take = std::min(s, (int) prev.size());
            for (int i = 0; i < take; ++i) cur.push_back(prev[i]);
            while ((int) cur.size() < h) {
                int e = (int) (rng() % E);
                bool dup = false;
                for (int x : cur) dup = dup || x == e;
                if (!dup) cur.push_back(e);
            }
            hot[l] = cur;
            prev = cur;
        }
    }
};

struct Result {
    double persist = 0, marginal = 0, conditional = 0;
    int n = 0;
};

Result run(const Synth& s, int warmup) {
    RouteTable tbl;
    tbl.ensure(s.L, s.E);
    std::mt19937 rng(12345);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::uniform_int_distribution<int> pick(0, s.E - 1);

    Result res;
    std::vector<std::vector<int>> prev_set(s.L);
    for (int t = 0; t < s.W; ++t) {
        // build this window's sets
        std::vector<std::vector<int>> cur(s.L);
        for (int l = 0; l < s.L; ++l) {
            cur[l].reserve(s.k);
            for (int j = 0; j < s.k; ++j) {
                if (l > 0 && u(rng) < s.r && !prev_set[l - 1].empty()) {
                    cur[l].push_back(prev_set[l - 1][j % (int) prev_set[l - 1].size()]);
                } else if (u(rng) < s.q) {
                    cur[l].push_back(s.hot[l][(int) (rng() % s.hot[l].size())]);
                } else {
                    cur[l].push_back(pick(rng));
                }
            }
        }
        // learn
        for (int l = 0; l < s.L; ++l) tbl.observe(l, cur[l].data(), s.k);
        for (int l = 0; l + 1 < s.L; ++l) tbl.link(l, cur[l].data(), s.k, cur[l + 1].data(), s.k);
        // score (skip the warmup windows so the table has a shape)
        if (t >= warmup) {
            for (int l = 1; l < s.L; ++l) {
                const std::vector<int>& c = cur[l - 1];
                const std::vector<int>& nxt = cur[l];
                // persistence: the previous layer's top-1
                res.persist += std::find(nxt.begin(), nxt.end(), c[0]) != nxt.end() ? 1.0 : 0.0;
                // marginal: the target layer's most-frequent expert
                int marg = -1;
                uint32_t bestc = 0;
                for (int e = 0; e < s.E; ++e)
                    if (tbl.freq[(size_t) l * s.E + e] > bestc) { bestc = tbl.freq[(size_t) l * s.E + e]; marg = e; }
                res.marginal += marg >= 0 && std::find(nxt.begin(), nxt.end(), marg) != nxt.end() ? 1.0 : 0.0;
                // conditional: the table's prediction
                int cond = tbl.predict(l, c.data(), s.k, nullptr, nullptr);
                res.conditional += cond >= 0 && std::find(nxt.begin(), nxt.end(), cond) != nxt.end() ? 1.0 : 0.0;
                ++res.n;
            }
        }
        prev_set = cur;
    }
    if (res.n > 0) {
        res.persist /= res.n;
        res.marginal /= res.n;
        res.conditional /= res.n;
    }
    return res;
}
}  // namespace

int main() {
    const int E = 64, L = 8, k = 4, W = 3000, warmup = 300;
    // q: hot-set pick probability, r: carry-over probability, h: hot-set size, s: adjacent overlap
    struct Cfg { double q, r; int h, s, seed; };
    const Cfg cfgs[] = {
        { 0.8, 0.3, 8, 4, 7 },
        { 0.8, 0.3, 8, 4, 99 },
        { 0.7, 0.2, 10, 5, 11 },
        { 0.9, 0.4, 6, 3, 23 },
        { 0.6, 0.1, 12, 6, 31 },
    };
    int fails = 0;
    for (const Cfg& c : cfgs) {
        const Synth s(E, L, k, W, c.q, c.r, c.h, c.s, c.seed);
        const Result r = run(s, warmup);
        std::printf("q=%.1f r=%.1f h=%d s=%d seed=%d  persistence=%.4f  marginal=%.4f  conditional=%.4f\n", c.q, c.r,
                    c.h, c.s, c.seed, r.persist, r.marginal, r.conditional);
        if (!(r.conditional > r.persist)) {
            std::printf("  FAIL conditional %.4f <= persistence %.4f\n", r.conditional, r.persist);
            ++fails;
        }
    }
    if (fails == 0) std::printf("PASS\n");
    return fails;
}