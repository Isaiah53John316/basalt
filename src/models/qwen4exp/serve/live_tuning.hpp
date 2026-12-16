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
    int aggression = 50;  // 0..100, old snapshots retain the original price
    float row_price() const { return 1.0f + (50 - aggression) * 0.015f; }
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
                            name == "max-running" ? 8 : name == "max-context" ? 16 : name == "draft-aggressiveness" ? 32 : 0;
            if (!key || (key & seen)) return false;
            seen |= key;
            q.ws();
            // Python controls admission. Validate the whole snapshot on both sides before committing.
            if (key == 8 || key == 16) {
                int64_t v = 0;
                const char* p = text.data() + q.i;
                auto r = std::from_chars(p, text.data() + text.size(), v);
                if (r.ec != std::errc{} || *p == '0' || v < (key == 8 ? 1 : 128) || v > (key == 8 ? slots : ctx)) return false;
                q.i += (size_t) (r.ptr - p);
                continue;
            }
            if (key != 32 && text.substr(q.i, 6) == "\"auto\"") { q.i += 6; continue; }
            const char* p = text.data() + q.i;
            const char* end = text.data() + text.size();
            if (p == end || *p < '0' || *p > '9' || (*p == '0' && p + 1 != end && p[1] >= '0' && p[1] <= '9')) return false;
            if (key == 32) {
                auto r = std::from_chars(p, end, tmp.aggression);
                if (r.ec != std::errc{} || tmp.aggression < 0 || tmp.aggression > 100) return false;
                q.i += (size_t) (r.ptr - p);
            } else if (key == 4) {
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
        if ((seen & 31) != 31 || !q.eat('}')) return false;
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
    int requested = 0;
    // The host drains jobs too. Try physical cores minus one and leave one SMT thread free.
    static int candidate(int total, int i) {
        const int probes[] = {total, (2 * total + 1) / 3, (5 * total + 3) / 6, total / 2 - 1,
                              total / 2, (3 * total + 2) / 4, total - 1};
        return probes[i];
    }
    static bool unique(int total, int i) {
        if (candidate(total, i) < 2) return false;
        for (int j = 0; j < i; ++j)
            if (candidate(total, j) == candidate(total, i)) return false;
        return true;
    }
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
        } else if (step < 7 && score < best) {
            winner = active;
            best = score;
        }
        do { ++step; } while (step < 7 && !unique(total, step));
        if (step < 7) return candidate(total, step);
        if (step == 7) return total;
        step = 0;
        hold = 384;
        if (std::abs(score - first) > 0.25 * first) return total;
        return best < 0.97 * std::min(first, score) ? winner : total;
    }
};

struct WorkerPolicy {
    std::array<LivePool, 3> pools{};
    static int index(int slots) { return slots <= 1 ? 0 : slots <= 3 ? 1 : 2; }
    int next(int total, int active, int previous, int running, double ms, double misses, double rows) {
        auto& old = pools[index(previous)];
        if (active == (old.requested ? old.requested : total))
            old.requested = old.next(total, active, ms, misses, rows);
        const int want = pools[index(running)].requested;
        return want ? want : total;
    }
};

struct PromptBudget {
    int rows = 12288;
    int fast = 0;
    void observe(int64_t count, double ms) {
        if (count < 2048 || !(ms > 0)) return;
        // Hysteresis keeps a single fast tail chunk from immediately reversing a cut.
        const double predicted = ms * rows / count;
        if (predicted > 1500) {
            rows = std::max(2048, rows / 2 / 2048 * 2048);
            fast = 0;
        } else if (predicted < 750 && ++fast >= 3) {
            rows = std::min(12288, rows + 2048);
            fast = 0;
        } else if (predicted >= 750) fast = 0;
    }
};

struct LiveTuning {
    LiveSettings settings;
    WorkerPolicy learner;
    PromptBudget prompt;
    double last_ms = 0;
    int64_t last_misses = 0, last_rows = 0;
    std::chrono::steady_clock::time_point poll_after{};
    std::string previous;
    bool enabled = false, bad = false;
};
}  // namespace basalt::models::qwen4exp::serve
