#pragma once

// An online per-layer transition table for the next-layer expert predictor (item #30).  The doorbell rings carry
// each layer's routed expert ids, so the host can count, per layer, how often every expert is routed (a marginal)
// and how often one layer's routed set is followed by the next layer's (a transition).  The prediction is the
// likeliest expert of the layer being predicted, read off those counts; the frozen router still decides, so a wrong
// prediction only costs a prefetch, never an output.  Header-only and CUDA-free so a host test can drive it.

#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::core::verify_detail {

struct RouteTable {
    int n_layers = 0, n_expert = 0;
    std::vector<uint32_t> freq;   ///< [n_layers][n_expert]: how often each expert is routed at each layer
    std::vector<uint32_t> trans;  ///< [n_layers][n_expert * n_expert]: trans[l][c * n_expert + e] = e routed at l + 1 after c at l
    std::vector<uint32_t> obs;    ///< [n_layers]: observe() calls per layer, the cold-start gate
    std::vector<uint32_t> links;  ///< [n_layers]: link() calls into each layer, the cold-start gate

    // A layer is trusted once it has been routed and linked enough times to have a shape.
    static constexpr uint32_t kWarmObs = 8, kWarmLinks = 8;
    // The marginal tie-break pull, as a fraction of the layer's marginal mass, weak next to per-row probabilities.
    static constexpr double kMarginalPull = 0.25;
    // The top candidate must lead the runner-up by this much normalized score, else the router decides.
    static constexpr double kConfidenceMargin = 0.1;
    // Counts age by this factor on every update, so recent transitions weigh more than stale ones.
    static constexpr double kDecay = 0.99;

    void ensure(int layers, int experts) {
        if (n_layers == layers && n_expert == experts) return;
        n_layers = layers;
        n_expert = experts;
        freq.assign((size_t) layers * experts, 0);
        trans.assign((size_t) layers * experts * experts, 0);
        obs.assign(layers, 0);
        links.assign(layers, 0);
    }

    // Count layer's routed ids into its marginal, ageing the marginal first so recent routings weigh more.
    void observe(int layer, const int32_t* ids, int n) {
        if (layer < 0 || layer >= n_layers) return;
        uint32_t* f = freq.data() + (size_t) layer * n_expert;
        for (int e = 0; e < n_expert; ++e) f[e] = (uint32_t) (f[e] * kDecay);
        for (int i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            if (e >= 0 && e < n_expert) ++f[e];
        }
        ++obs[layer];
    }

    // Count that layer `src`'s set `cur` was followed by layer `src + 1`'s set `nxt`, ageing each source row
    // first so recent transitions weigh more than stale ones.
    void link(int src, const int32_t* cur, int nc, const int32_t* nxt, int nn) {
        if (src < 0 || src + 1 >= n_layers) return;
        uint32_t* t = trans.data() + (size_t) src * n_expert * n_expert;
        for (int i = 0; i < nc; ++i) {
            const int32_t c = cur[i];
            if (c < 0 || c >= n_expert) continue;
            uint32_t* row = t + (size_t) c * n_expert;
            for (int e = 0; e < n_expert; ++e) row[e] = (uint32_t) (row[e] * kDecay);
            for (int j = 0; j < nn; ++j) {
                const int32_t e = nxt[j];
                if (e >= 0 && e < n_expert) ++row[e];
            }
        }
        ++links[src + 1];
    }

    bool warm(int layer) const {
        return layer >= 0 && layer < n_layers && obs[layer] >= kWarmObs && links[layer] >= kWarmLinks;
    }

    // The likeliest expert of `layer` given the set `cur` that preceded it: the expert the transitions from `cur`
    // point at most, broken by the layer's marginal.  Each source row is scored as a normalized probability (its
    // counts over the row total), so frequent source experts do not dominate.  Only experts no GPU holds
    // (res0/res1 < 0, a null row admitting all) are candidates, since only those need a prefetch.  -1 when the
    // layer is cold, nothing is a candidate, or the candidates are too close to call.
    int predict(int layer, const int32_t* cur, int nc, const int32_t* res0, const int32_t* res1) const {
        if (!warm(layer) || cur == nullptr || nc <= 0) return -1;
        const int E = n_expert;
        const uint32_t* t = trans.data() + (size_t) (layer - 1) * E * E;  // transitions into `layer`
        const uint32_t* f = freq.data() + (size_t) layer * E;
        double marg_total = 0;
        for (int e = 0; e < E; ++e) marg_total += f[e];
        int best = -1, n_cand = 0;
        double best_score = 0, second_score = 0;
        for (int e = 0; e < E; ++e) {
            if (res0 != nullptr && res0[e] >= 0) continue;
            if (res1 != nullptr && res1[e] >= 0) continue;
            double score = 0;
            for (int i = 0; i < nc; ++i) {
                const int32_t c = cur[i];
                if (c < 0 || c >= E) continue;
                const uint32_t* row = t + (size_t) c * E;
                uint64_t row_total = 0;
                for (int j = 0; j < E; ++j) row_total += row[j];
                if (row_total > 0) score += (double) row[e] / (double) row_total;
            }
            if (marg_total > 0) score += kMarginalPull * (double) f[e] / marg_total;
            ++n_cand;
            if (best < 0 || score > best_score) {
                second_score = best_score;
                best = e;
                best_score = score;
            } else if (score > second_score) {
                second_score = score;
            }
        }
        // Confidence gate: with several candidates the top must lead the runner-up by a margin, else the router
        // decides and the table only costs a prefetch when it is sure.
        if (n_cand > 1 && best_score < second_score + kConfidenceMargin) return -1;
        return best;
    }
};

}  // namespace basalt::core::verify_detail