// Share of *streamed* experts, not rows. Cheap experts go first: use a damped
// controller since the marginal expert costs more CPU time than the average.
#pragma once
#include <algorithm>
#include <cmath>

namespace basalt::prefill {
struct ShareBalance {
    struct Estimate {
        double share = -1, imbalance = 0;
        int n = 0;
    } bins[4];
    bool pending = false;
    double cpu = 0, fraction = 0;
    int last = 0;
    int updates = 0;

    static int bin(long long t) { return t <= 128 ? 0 : t <= 512 ? 1 : t <= 2048 ? 2 : 3; }
    double choose(long long t, double initial) {
        auto& b = bins[bin(t)];
        if (b.share < 0) b.share = std::clamp(initial, 0.05, 0.9);
        return b.share;
    }
    bool observe(double gpu) {
        if (cpu < 0.05 || gpu < 0.05 || !std::isfinite(cpu + gpu)) return false;
        auto& b = bins[last];
        double error = (gpu - cpu) / (gpu + cpu);
        if (error > 0 && fraction + 0.02 < b.share) error = 0;  // no more eligible experts
        b.imbalance += error;
        if (++b.n < 5) return false;
        const double avg = b.imbalance / b.n;
        b.n = 0;
        b.imbalance = 0;
        if (std::abs(avg) <= 0.08) return false;
        b.share = std::clamp(b.share + std::clamp(0.20 * avg, -0.06, 0.06), 0.05, 0.90);
        return true;
    }
};
}  // namespace basalt::prefill
