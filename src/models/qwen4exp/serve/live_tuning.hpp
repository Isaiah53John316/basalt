// Optional local overrides. Keep all graph and KV sizes fixed. Only the scheduler changes the
// settings, at a drained boundary. A failed edit must not partially apply or reset the controller.
#pragma once
#include "basalt/core/diag.hpp"
#include "basalt/program/json_scan.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include "live_tuning_contract.inc"

namespace basalt::models::qwen4exp::serve {
// The live-tuning contract is declared once in data/live_tuning.json; the constants above are generated
// from it by tools/live_tuning_gen.py. serve/engine/process.py and the tools/windows-control scripts read
// the same spec; the two test suites (tests/models/qwen4exp/live_tuning_test.cpp,
// serve/tests/test_live_limits.py) pin it together.
struct LiveSettings {
    int spec = 0, workers = 0;   // zero means auto (numeric zero is invalid)
    int aggression = kLiveAggressionDefault;  // 0..100, old snapshots retain the original price
    float row_price() const { return 1.0f + (kLiveAggressionDefault - aggression) * kLivePriceStep; }
    double share = -1;           // negative means auto
    int moe_cfg = -1, hc_2cta = -1, mid_db = -1;   // negative means absent: the --exp gate or the default answers
    int spread = -1, width = -1, bus_percent = -1, predict = -1;
    // The adaptive tier, the decode bus share and the draft/prompt gates: negative (or empty) means absent,
    // so the --exp gate or the startup option answers. adapt_swaps is clamped to the startup value at apply
    // time: the RAM spare arena is sized for the startup round.
    double adapt_decay = -1, cpu_share = -1, cum_scale = -1;
    int adapt_every = -1, adapt_swaps = -1, floor_rows = -1, floor_bind = -1;
    // The profile saver's path and interval: empty / negative means absent, so the startup
    // option answers. The path is validated against the model at apply time.
    std::string profile_save;
    double profile_min = -1;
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
                            name == "max-running" ? 8 : name == "max-context" ? 16 : name == "draft-aggressiveness" ? 32 :
                            name == "moe-cfg" ? 64 : name == "hc-2cta" ? 128 : name == "mid-db" ? 256 :
                            name == "prompt-spread" ? 512 : name == "spec-dynamic-width" ? 1024 :
                            name == "decode-bus-percent" ? 2048 : name == "expert-predict" ? 4096 :
                            name == "adapt-decay" ? 8192 : name == "adapt-every" ? 16384 :
                            name == "adapt-swaps" ? 32768 : name == "decode-cpu-share" ? 65536 :
                            name == "cum-scale" ? 131072 : name == "prompt-floor-rows" ? 262144 :
                            name == "floor-bind" ? 524288 : name == "expert-profile-save" ? 1048576 :
                            name == "expert-profile-save-every" ? 2097152 : 0;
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
            if (key != 32 && key < 64 && text.substr(q.i, 6) == "\"auto\"") { q.i += 6; continue; }
            if (key == 1048576) {   // the profile save path: a non-empty string within the length bound
                std::string v;
                if (!q.str(v) || v.empty() || v.size() > (size_t) kLiveExpertProfileSaveMax) return false;
                tmp.profile_save = std::move(v);
                continue;
            }
            const char* p = text.data() + q.i;
            const char* end = text.data() + text.size();
            if (p == end || *p < '0' || *p > '9' || (*p == '0' && p + 1 != end && p[1] >= '0' && p[1] <= '9')) return false;
            if (key == 32) {
                auto r = std::from_chars(p, end, tmp.aggression);
                if (r.ec != std::errc{} || tmp.aggression < kLiveAggressionMin || tmp.aggression > kLiveAggressionMax)
                    return false;
                q.i += (size_t) (r.ptr - p);
            } else if (key == 4 || key == 8192 || key == 65536 || key == 131072 || key == 2097152) {
                // The fractional knobs: prefill-cpu-share, adapt-decay, decode-cpu-share, cum-scale and
                // the profile save interval. An integer spelling is valid; a trailing dot is not.
                double v = 0;
                auto r = std::from_chars(p, end, v);
                if (r.ec != std::errc{} || r.ptr[-1] == '.') return false;
                if (key == 4) {
                    if (!(v >= 0 && v <= 1)) return false;
                    tmp.share = v;
                } else if (key == 8192) {
                    if (!(v >= kLiveAdaptDecayMin && v <= kLiveAdaptDecayMax)) return false;
                    tmp.adapt_decay = v;
                } else if (key == 65536) {
                    if (!(v >= kLiveDecodeCpuShareMin && v <= kLiveDecodeCpuShareMax)) return false;
                    tmp.cpu_share = v;
                } else if (key == 2097152) {
                    if (!(v >= kLiveExpertProfileSaveEveryMin && v <= kLiveExpertProfileSaveEveryMax)) return false;
                    tmp.profile_min = v;
                } else {
                    if (!(v >= kLiveCumScaleMin && v <= kLiveCumScaleMax)) return false;
                    tmp.cum_scale = v;
                }
                q.i += (size_t) (r.ptr - p);
            } else if (key >= 64) {
                int v = 0;
                auto r = std::from_chars(p, end, v);
                if (r.ec != std::errc{}) return false;
                auto assign = [v](int& field, int lo, int hi) {
                    if (v < lo || v > hi) return false;
                    field = v;
                    return true;
                };
                if (!(key == 64 ? assign(tmp.moe_cfg, kLiveMoeCfgMin, kLiveMoeCfgMax) :
                      key == 128 ? assign(tmp.hc_2cta, kLiveHc2ctaMin, kLiveHc2ctaMax) :
                      key == 256 ? assign(tmp.mid_db, kLiveMidDbMin, kLiveMidDbMax) :
                      key == 512 ? assign(tmp.spread, kLivePromptSpreadMin, kLivePromptSpreadMax) :
                      key == 1024 ? assign(tmp.width, kLiveSpecDynamicWidthMin, kLiveSpecDynamicWidthMax) :
                      key == 4096 ? assign(tmp.predict, kLiveExpertPredictMin, kLiveExpertPredictMax) :
                      key == 16384 ? assign(tmp.adapt_every, kLiveAdaptEveryMin, kLiveAdaptEveryMax) :
                      key == 32768 ? assign(tmp.adapt_swaps, kLiveAdaptSwapsMin, kLiveAdaptSwapsMax) :
                      key == 262144 ? assign(tmp.floor_rows, kLivePromptFloorRowsMin, kLivePromptFloorRowsMax) :
                      key == 524288 ? assign(tmp.floor_bind, kLiveFloorBindMin, kLiveFloorBindMax) :
                      assign(tmp.bus_percent, kLiveDecodeBusPercentMin, kLiveDecodeBusPercentMax))) return false;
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
    int stable = 0, incumbent = 0, drift = 0;
    double reference = 0;
    // Recheck a settled choice against its nearest challengers. Periodic full
    // sweeps still cover distant optima, including changes in memory contention.
    bool probe(int total, int i) const {
        if (!unique(total, i)) return false;
        if (stable < 2 || stable % 4 == 0) return true;
        const int k = candidate(total, i);
        for (int j = 0; j < 7; ++j) {
            const int between = candidate(total, j);
            if (between > std::min(k, incumbent) && between < std::max(k, incumbent)) return false;
        }
        return true;
    }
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
        const double sample = run_ms / (misses + 0.5 * rows);
        if (!std::isfinite(sample)) return active;
        if (hold > 0) {
            drift = sample > 1.35 * reference || sample < 0.65 * reference ? drift + 1 : 0;
            if (drift >= 18) {
                stable = hold = drift = 0;
                return total;
            }
            return --hold ? active : total;
        }
        cost[n++] = sample;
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
        do { ++step; } while (step < 7 && !probe(total, step));
        if (step < 7) return candidate(total, step);
        if (step == 7) return total;
        step = 0;
        drift = 0;
        const bool reliable = std::abs(score - first) <= 0.25 * first;
        const int pick = reliable && best < 0.97 * std::min(first, score) ? winner : total;
        stable = !reliable ? 0 : pick == incumbent ? stable + 1 : 1;
        incumbent = pick;
        reference = pick == total ? score : best;
        hold = 384 << std::clamp(stable - 1, 0, 3);
        return pick;
    }
};

struct WorkerPolicy {
    std::array<LivePool, 3> pools{};
    static int index(int slots) { return slots <= 1 ? 0 : slots <= 3 ? 1 : 2; }
    int next(int total, int active, int previous, int running, double ms, double misses, double rows, double wait = 0) {
        auto& old = pools[index(previous)];
        if (active == (old.requested ? old.requested : total))
            old.requested = old.next(total, active, ms + std::clamp(wait, 0.0, ms > 0 ? 0.25 * ms : 0.0), misses, rows);
        const int want = pools[index(running)].requested;
        return want ? want : total;
    }
};

struct PromptBudget {
    // Estimate rows per second independently of KV placement and CPU share.
    static bool adaptive(bool automatic, bool reproducible, bool split, int slots) {
        return automatic && !reproducible && !split && slots > 1;
    }
    static bool balanced(bool adapt, bool reproducible, int64_t kv_mib) {
        return !reproducible && (adapt || kv_mib > 0);
    }
    // Trial gate: the adaptive floor. window() and observe() both read it so a
    // lower floor's samples are learned from, not dropped. Read per call: the live
    // tuning file may change it between windows.
    static int floor_rows() {
        return std::clamp((int) basalt::core::exp_flag("prompt_floor_rows", 1024), 1, 8192);
    }
    // Trial gate: let the floor bind below 1024. observe() learns from samples down to
    // the floor and window() may divide by a single quarter, instead of the fixed 2..4.
    static bool floor_bind() {
        return basalt::core::exp_flag("floor_bind", 0) != 0;
    }
    int rows = 12288;
    bool cold = true;
    int window(int decoders) const {
        // Aim for 1 s, 750 ms or 500 ms between turns as contention rises.
        const int quarters = decoders >= 4 ? (floor_bind() ? 1 : 2) : decoders >= 2 ? 3 : 4;
        return std::clamp((cold ? 4096 : rows) * quarters / 1024 * 256, floor_rows(), 8192);
    }
    int fast = 0;
    void observe(int64_t count, double ms, bool automatic = false) {
        // A constrained workspace can yield rows down to the floor. Keep learning
        // from those chunks while ignoring small tails and invalid samples.
        if (count < floor_rows() || !(ms > 0) || !std::isfinite(ms)) return;
        if (cold && automatic) rows = 4096;
        cold = false;
        // Hysteresis keeps a single fast tail chunk from immediately reversing a cut.
        const double predicted = ms * rows / count;
        if (predicted > 1500) {
            // Under contention, target roughly one second between decode opportunities.
            const int target = (int) std::clamp(1000.0 * count / ms, floor_bind() ? (double) floor_rows() : 2048.0, 12288.0);
            const int step = automatic ? 256 : 2048;
            rows = target / step * step;
            fast = 0;
        } else if (predicted < 750 && ++fast >= 3) {
            rows = std::min(12288, rows + (automatic ? 1024 : 2048));
            fast = 0;
        } else if (predicted >= 750) fast = 0;
    }
};

struct LiveTuning {
    LiveSettings settings;
    WorkerPolicy learner;
    PromptBudget prompt;
    double last_ms = 0, last_wait = 0;
    int64_t last_misses = 0, last_rows = 0;
    std::chrono::steady_clock::time_point poll_after{};
    std::string previous;
    bool enabled = false, bad = false;
    bool live_applied_cleared = false;   // the .applied readback is cleared once at the first boundary of a run
};
}  // namespace basalt::models::qwen4exp::serve
