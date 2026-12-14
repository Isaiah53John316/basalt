// Optional local overrides. Keep all graph and KV sizes fixed. Only the scheduler changes the
// settings, at a drained boundary. A failed edit must not partially apply or reset the controller.
#pragma once
#include "basalt/program/json_scan.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>

namespace basalt::models::qwen4exp::serve {
struct LiveSettings {
    int spec = 0, workers = 0;   // zero means auto (numeric zero is invalid)
    double share = -1;           // negative means auto
    static bool parse(std::string_view text, int max_spec, int pool, int slots, int64_t ctx, LiveSettings& out) {
        if (text.substr(0, 3) == "\xef\xbb\xbf") text.remove_prefix(3);
        program::json::Scan q{text};
        LiveSettings tmp;
        int seen = 0;
        if (!q.eat('{')) return false;
        do {
            std::string name;
            if (!q.str(name) || !q.eat(':')) return false;
            const int key = name == "spec" ? 1 : name == "pool-workers" ? 2 : name == "prefill-cpu-share" ? 4 :
                            name == "max-running" ? 8 : name == "max-context" ? 16 : 0;
            if (!key || (key & seen)) return false;
            seen |= key;
            q.ws();
            // Python controls admission. Validate the whole snapshot on both sides before committing.
            if (key >= 8) {
                int64_t v = 0;
                const char* p = text.data() + q.i;
                auto r = std::from_chars(p, text.data() + text.size(), v);
                if (r.ec != std::errc{} || *p == '0' || v < (key == 8 ? 1 : 128) || v > (key == 8 ? slots : ctx)) return false;
                q.i += (size_t) (r.ptr - p);
                continue;
            }
            if (text.substr(q.i, 6) == "\"auto\"") { q.i += 6; continue; }
            const char* p = text.data() + q.i;
            const char* end = text.data() + text.size();
            if (p == end || *p < '0' || *p > '9' || (*p == '0' && p + 1 != end && p[1] >= '0' && p[1] <= '9')) return false;
            if (key == 4) {
                auto r = std::from_chars(p, end, tmp.share);
                if (r.ec != std::errc{} || !(tmp.share >= 0 && tmp.share <= 1) || r.ptr[-1] == '.') return false;
                q.i += (size_t) (r.ptr - p);
            } else {
                int& v = key == 1 ? tmp.spec : tmp.workers;
                auto r = std::from_chars(p, end, v);
                if (r.ec != std::errc{} || v < 1 || v > (key == 1 ? max_spec : pool)) return false;
                q.i += (size_t) (r.ptr - p);
            }
        } while (q.eat(','));
        if (seen != 31 || !q.eat('}')) return false;
        q.ws();
        if (q.i != text.size()) return false;
        out = tmp;
        return true;
    }
};

// Per slot: supplement calibrated confidence with actual prefix survival. A short window
// forced by other slots is censored data: never lower the ceiling for a full acceptance.
struct LiveDraft {
    int cap = 0, offered = 0, accepted = 0, samples = 0, longest = 0;
    void observe(int max_s, int rows, int kept) {
        if (rows < 2) return;
        if (!cap) cap = max_s;
        offered += rows - 1;
        accepted += kept - 1;
        longest = std::max(longest, kept);
        if (++samples < 8) return;
        if (accepted * 10 < offered * 5)
            cap = std::min(cap, std::max({3, longest + 1, cap - 2}));
        else if (accepted * 10 >= offered * 7 || longest >= cap)
            cap = std::min(max_s, cap + 2);
        offered = accepted = samples = longest = 0;
    }
};

// Sample only real decode work. Compare medians of worker time per unit of miss work
// (cold weight traffic plus the rows reusing it), ignoring prompt gaps and GPU stalls.
// Bracket the smaller pools with the original count and reject a drifting comparison.
struct LivePool {
    int step = 0, n = 0, hold = 0;
    std::array<double, 9> cost{};
    double first = 0, best = 0;
    int winner = 0;
    int next(int total, int active, double run_ms, double misses, double rows) {
        if (total < 4 || misses < 64 || rows <= 0 || !(run_ms > 0)) return active;
        if (hold > 0) return --hold ? active : total;
        cost[n++] = run_ms / (misses + 0.5 * rows);
        if (n < (int) cost.size()) return active;
        std::sort(cost.begin(), cost.end());
        n = 0;
        const double score = cost[cost.size() / 2];
        if (step == 0) {
            first = best = score;
            winner = total;
        } else if (step < 3 && score < best) {
            winner = active;
            best = score;
        }
        switch (++step) {
            case 1: return (2 * total + 1) / 3;
            case 2: return (5 * total + 3) / 6;
            case 3: return total;
            default:
                step = 0;
                hold = 384;
                if (std::abs(score - first) > 0.25 * first) return total;
                return best < 0.97 * std::min(first, score) ? winner : total;
        }
    }
};

struct LiveTuning {
    LiveSettings settings;
    LivePool learner;
    double last_ms = 0;
    int64_t last_misses = 0, last_rows = 0;
    std::chrono::steady_clock::time_point poll_after{};
    std::string previous;
    bool enabled = false, bad = false;
};
}  // namespace basalt::models::qwen4exp::serve
