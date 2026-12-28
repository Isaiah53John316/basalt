// include/basalt/core/diag.hpp - the engine's diagnostic switches, set from the command line before any work starts.
#pragma once

#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <string>

namespace basalt::core {

struct Diag {
    bool profile = false;      ///< --profile: per-stage GPU stamps of the verify window (turns PDL off; not for A/B)
    bool wait_stats = false;   ///< --wait-stats: the MoE tail's wait counters, one report per 200 windows
    bool decode_timing = false;   ///< --decode-timing: the per-request decode timing line
    bool gap_warnings = false;      ///< --gap-warnings[=N|all]: a warning line per decode gap over N ms (50), rate-limited; all: no per-slot limit
    double gap_warnings_bar_ms = 50;
    bool gap_warnings_all = false;
    double trace_ring_s = 0;   ///< --trace-ring SECONDS (0-60): > 0 runs the flight recorder, dumping on request
    std::string trace_dir;     ///< --trace-dir DIR: where the dumps go (default: basalt-traces)
    double trace_gap_ms = 0;   ///< --trace-gap-ms MS: a decode gap of MS or more dumps the flight recorder (at most once a minute)
    std::string draft_log;     ///< --draft-log FILE: one line per verify window (width, accepted, ms)
    bool zero_doorbell = false;   ///< --force-zero-doorbell: every window on the zero-doorbell graph (a scheduling test)
    bool main_card_bits = false;   ///< --diag-main-card-bits: a stage on another card computes the main card's bits (its cuBLAS algorithms, the SM count its kernels plan by): the bitwise A/B of a peer or a split against one card
    std::map<std::string, double> exp;   ///< --exp NAME=V: short-lived experiment gates, removed when they resolve
    std::string exp_case;   ///< --exp <name>=PATH: path argument for an experiment gate
};

inline Diag& diagnostics() {
    static Diag d;
    return d;
}

// The value of experiment gate `name` (--exp name=V), or `def` when it was not given. A live
// override from the tuning file wins over both; the gates below have a live form.
struct ExpLive {
    std::atomic<double> moe_cfg{std::numeric_limits<double>::quiet_NaN()};
    std::atomic<double> hc_2cta{std::numeric_limits<double>::quiet_NaN()};
    std::atomic<double> mid_db{std::numeric_limits<double>::quiet_NaN()};
    // The adaptive tier's round size, cadence and decay, the decode bus share, the draft
    // cumulative scale and the prompt budget's trial gates: all read per round or window.
    std::atomic<double> adapt_decay{std::numeric_limits<double>::quiet_NaN()};
    std::atomic<double> adapt_every{std::numeric_limits<double>::quiet_NaN()};
    std::atomic<double> adapt_swaps{std::numeric_limits<double>::quiet_NaN()};
    std::atomic<double> decode_cpu_share{std::numeric_limits<double>::quiet_NaN()};
    std::atomic<double> cum_scale{std::numeric_limits<double>::quiet_NaN()};
    std::atomic<double> prompt_floor_rows{std::numeric_limits<double>::quiet_NaN()};
    std::atomic<double> floor_bind{std::numeric_limits<double>::quiet_NaN()};
};

inline ExpLive& exp_live() {
    static ExpLive e;
    return e;
}

// The live slot for an experiment gate's name, or null when the gate has no live form.
inline std::atomic<double>* exp_live_slot(const char* name) {
    if (!std::strcmp(name, "moe_cfg")) return &exp_live().moe_cfg;
    if (!std::strcmp(name, "hc_2cta")) return &exp_live().hc_2cta;
    if (!std::strcmp(name, "mid_db")) return &exp_live().mid_db;
    if (!std::strcmp(name, "adapt_decay")) return &exp_live().adapt_decay;
    if (!std::strcmp(name, "adapt_every")) return &exp_live().adapt_every;
    if (!std::strcmp(name, "adapt_swaps")) return &exp_live().adapt_swaps;
    if (!std::strcmp(name, "decode_cpu_share")) return &exp_live().decode_cpu_share;
    if (!std::strcmp(name, "cum_scale")) return &exp_live().cum_scale;
    if (!std::strcmp(name, "prompt_floor_rows")) return &exp_live().prompt_floor_rows;
    if (!std::strcmp(name, "floor_bind")) return &exp_live().floor_bind;
    return nullptr;
}

// Set (v) or clear (NaN) a gate's live override; the kernels read it at their next launch.
inline void exp_live_set(const char* name, double v) {
    if (auto* s = exp_live_slot(name)) s->store(v);
}

inline double exp_flag(const char* name, double def = 0.0) {
    if (auto* s = exp_live_slot(name)) {
        const double v = s->load();
        if (!std::isnan(v)) return v;
    }
    const auto& m = diagnostics().exp;
    const auto it = m.find(name);
    return it == m.end() ? def : it->second;
}

}  // namespace basalt::core
