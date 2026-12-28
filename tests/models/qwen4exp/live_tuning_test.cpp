#include "models/qwen4exp/serve/live_tuning.hpp"
#include "models/qwen4exp/prefill/balance.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/live_policy.hpp"
#include <cstdio>

using namespace basalt::models::qwen4exp::serve;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (0)
#include "models/qwen4exp/prefill/cpu_selection.hpp"
#include <random>
#include <utility>
int main() {
    std::mt19937 rng(123);
    for (int experts : {256, 512}) for (int trial = 0; trial < 1000; ++trial) {
        std::vector<char> mask, expected;
        basalt::prefill::CpuSelection<8> sel(mask);
        std::vector<std::pair<int,int>> ref;
        for (int e = 0; e < experts; ++e) {
            int c = trial < 3 ? trial : (int) (rng() % 17);
            if (c > 0 && c <= 8) { sel.add(e, c, experts); ref.emplace_back(c,e); }
        }
        std::sort(ref.begin(), ref.end());
        int k = trial == 1 ? 0 : (int) (rng() % (experts + 1));
        int taken = std::min(k, (int) ref.size()), rows = 0, actual = -1;
        if (taken) expected.resize(experts);
        for (int i = 0; i < taken; ++i) { expected[ref[i].second] = 1; rows += ref[i].first; }
        CHECK(sel.finish(k, actual) == rows && actual == taken && mask == expected);
    }
    // the contract constants, generated from data/live_tuning.json by tools/live_tuning_gen.py
    CHECK(kLivePollMs == 500 && kLiveMaxBytes == 1024);
    CHECK(kLiveAggressionMin == 0 && kLiveAggressionMax == 100 && kLiveAggressionDefault == 50);
    CHECK(kLivePriceStep == 0.015f);
    CHECK(kLiveMoeCfgMin == 0 && kLiveMoeCfgMax == 5);
    CHECK(kLiveHc2ctaMin == 0 && kLiveHc2ctaMax == 2);
    CHECK(kLiveMidDbMin == 0 && kLiveMidDbMax == 3);
    CHECK(kLiveAdaptDecayMin == 0 && kLiveAdaptDecayMax == 1);
    CHECK(kLiveAdaptEveryMin == 1 && kLiveAdaptEveryMax == 64);
    CHECK(kLiveAdaptSwapsMin == 1 && kLiveAdaptSwapsMax == 512);
    CHECK(kLiveDecodeCpuShareMin == 0 && kLiveDecodeCpuShareMax == 1);
    CHECK(kLiveCumScaleMin == 0.05f && kLiveCumScaleMax == 8);
    CHECK(kLivePromptFloorRowsMin == 1 && kLivePromptFloorRowsMax == 8192);
    CHECK(kLiveFloorBindMin == 0 && kLiveFloorBindMax == 1);
    LiveSettings s;
    auto parse = [&](const std::string& v) { return LiveSettings::parse(v, 16, 12, 6, 262144, s); };
    CHECK(parse(R"({"spec":"auto","pool-workers":"auto","prefill-cpu-share":"auto","max-running":6,"max-context":262144})"));
    CHECK(!s.spec && !s.workers && s.share < 0 && s.row_price() == 1.0f);
    const std::string prefix = R"({"spec":"auto","pool-workers":"auto","prefill-cpu-share":"auto","max-running":6,"max-context":262144,"draft-aggressiveness":)";
    CHECK(parse(prefix + "0}") && s.row_price() == 1.75f);
    CHECK(parse(prefix + "100}") && s.row_price() == .25f);
    for (auto v : {"101", "-1", "01", "99.5", "true", "\"auto\"", "5,\"draft-aggressiveness\":8"}) CHECK(!parse(prefix + v + "}"));
    CHECK(s.aggression == 100);
    CHECK(parse(prefix + R"(50,"prompt-spread":1,"spec-dynamic-width":1,"decode-bus-percent":33,"expert-predict":1})"));
    CHECK(s.spread == 1 && s.width == 1 && s.bus_percent == 33 && s.predict == 1);
    for (const char* bad : {"\"expert-predict\":2", "\"prompt-spread\":2", "\"spec-dynamic-width\":-1", "\"decode-bus-percent\":101"})
        CHECK(!parse(prefix + "50," + bad + "}"));
    CHECK(s.spread == 1 && s.width == 1 && s.bus_percent == 33 && s.predict == 1);
    CHECK(parse(prefix + "50}") && s.spread == -1 && s.width == -1 && s.bus_percent == -1 && s.predict == -1);
    CHECK(parse(R"({"spec":1,"pool-workers":8,"prefill-cpu-share":0.25,"max-running":1,"max-context":8192})"));
    CHECK(!parse(R"({"spec":17,"pool-workers":12,"prefill-cpu-share":0,"max-running":6,"max-context":262144})"));
    CHECK(!parse(R"({"spec":8,"pool-workers":13,"prefill-cpu-share":0,"max-running":6,"max-context":262144})"));
    CHECK(!parse(R"({"spec":8,"pool-workers":12,"prefill-cpu-share":0,"max-running":7,"max-context":262144})"));
    CHECK(!parse(R"({"spec":8,"pool-workers":12,"prefill-cpu-share":0,"max-running":6,"max-context":262145})"));
    // the kernel knobs: optional, each in its own range; absent leaves the gate to --exp or the default
    CHECK(parse(R"({"spec":1,"pool-workers":8,"prefill-cpu-share":0.25,"max-running":1,"max-context":8192,"moe-cfg":5,"hc-2cta":0,"mid-db":3})") &&
          s.moe_cfg == 5 && s.hc_2cta == 0 && s.mid_db == 3);
    CHECK(parse(R"({"spec":1,"pool-workers":8,"prefill-cpu-share":0.25,"max-running":1,"max-context":8192})") &&
          s.moe_cfg == -1 && s.hc_2cta == -1 && s.mid_db == -1);
    for (const char* v : {"\"moe-cfg\":6", "\"moe-cfg\":-1", "\"moe-cfg\":\"auto\"", "\"hc-2cta\":3", "\"mid-db\":4"})
        CHECK(!parse(std::string(R"({"spec":1,"pool-workers":8,"prefill-cpu-share":0.25,"max-running":1,"max-context":8192,)") + v + "}"));
    // a live override wins over --exp and the default, and NaN clears it back
    CHECK(basalt::core::exp_flag("moe_cfg", 0) == 0);
    basalt::core::exp_live_set("moe_cfg", 4);
    CHECK(basalt::core::exp_flag("moe_cfg", 0) == 4);
    basalt::core::exp_live_set("moe_cfg", std::numeric_limits<double>::quiet_NaN());
    CHECK(basalt::core::exp_flag("moe_cfg", 0) == 0);
    CHECK(basalt::core::exp_live_slot("no_such_gate") == nullptr);
    CHECK(!parse(R"({"spec":8,"pool-workers":12,"prefill-cpu-share":0,"max-running":6,"max-context":128,})"));
    CHECK(!parse(R"({"spec":8,"pool-workers":12,"prefill-cpu-share":0,"max-running":6,"max-context":128,"spec":9})"));
    CHECK(!parse(R"({"spec":8,"pool-workers":12,"prefill-cpu-share":1.1,"max-running":6,"max-context":128})"));
    CHECK(!parse("{"));
    CHECK(s.spec == 1 && s.workers == 8 && s.share == .25);
    // the tier, bus and gate knobs: optional, each in its own range; the fractional ones take an
    // integer spelling too, and a trailing dot is never valid
    CHECK(parse(prefix + R"(50,"adapt-decay":0.85,"adapt-every":2,"adapt-swaps":192,"decode-cpu-share":0.4,"cum-scale":1.5,"prompt-floor-rows":2048,"floor-bind":1})") &&
          s.adapt_decay == 0.85 && s.adapt_every == 2 && s.adapt_swaps == 192 &&
          s.cpu_share == 0.4 && s.cum_scale == 1.5 && s.floor_rows == 2048 && s.floor_bind == 1);
    CHECK(parse(prefix + R"(50,"adapt-decay":1,"cum-scale":8})") && s.adapt_decay == 1 && s.cum_scale == 8);
    CHECK(parse(prefix + "50}") && s.adapt_decay < 0 && s.adapt_every == -1 && s.adapt_swaps == -1 &&
          s.cpu_share < 0 && s.cum_scale < 0 && s.floor_rows == -1 && s.floor_bind == -1);
    for (const char* v : {"\"adapt-decay\":1.5", "\"adapt-decay\":-0.1", "\"adapt-decay\":\"auto\"", "\"adapt-decay\":1.",
                          "\"adapt-every\":0", "\"adapt-every\":65", "\"adapt-swaps\":0", "\"adapt-swaps\":513",
                          "\"decode-cpu-share\":1.1", "\"cum-scale\":0.04", "\"cum-scale\":8.5",
                          "\"prompt-floor-rows\":0", "\"prompt-floor-rows\":8193", "\"floor-bind\":2"})
        CHECK(!parse(prefix + "50," + v + "}"));
    // the profile saver's path and interval: the path is a non-empty string within the length
    // bound, the interval fractional minutes (0 = on exit only). The document is built without
    // backslash literals: the JSON value escapes the path's backslashes, and the scanner unescapes.
    const std::string prof_path = std::string("D:") + (char) 92 + "prof" + (char) 92 + "a.json";
    std::string prof_json;
    for (const char c : prof_path) {
        if (c == (char) 92) prof_json += std::string(2, (char) 92);
        else prof_json += c;
    }
    CHECK(parse(prefix + "50,\"expert-profile-save\":\"" + prof_json + "\",\"expert-profile-save-every\":5}") &&
          s.profile_save == prof_path && s.profile_min == 5);
    CHECK(parse(prefix + "50}") && s.profile_save.empty() && s.profile_min < 0);
    for (const char* v : {"\"expert-profile-save\":\"\"", "\"expert-profile-save\":5",
                          "\"expert-profile-save\":true", "\"expert-profile-save-every\":10081",
                          "\"expert-profile-save-every\":-1", "\"expert-profile-save-every\":\"auto\"",
                          "\"expert-profile-save-every\":1."})
        CHECK(!parse(prefix + "50," + v + "}"));
    {
        std::string long_path(513, 'a');
        CHECK(!parse(prefix + "50,\"expert-profile-save\":\"" + long_path + "\"}"));
        long_path.pop_back();
        CHECK(parse(prefix + "50,\"expert-profile-save\":\"" + long_path + "\"}") && s.profile_save.size() == 512);
    }
    // the saver's live slot swaps the path and interval under its lock
    {
        auto& p = basalt::core::live_policy();
        std::lock_guard<std::mutex> g(p.lock);
        p.profile_save = "x.json";
        p.profile_min = 3;
        CHECK(p.profile_save == "x.json" && p.profile_min == 3);
        p.profile_save.clear();
        p.profile_min = -1;
    }
    LiveDraft draft;
    for (int i=0; i<64; ++i) draft.observe(16, 3, 1);
    CHECK(draft.cap == 3);
    for (int i=0; i<64; ++i) draft.observe(16, 3, 3);
    CHECK(draft.cap == 16);
    LivePool pool;
    int active = 12;
    for (int i=0; i<72; ++i) active = pool.next(12, active, active == 10 ? 7 : 9, 80, 100);
    CHECK(active == 10 && pool.hold == 384);
    for (int target : {7, 8, 11, 12, 13, 15, 16}) {
        WorkerPolicy policy;
        int k = 16;
        for (int i=0; i<72; ++i) k = policy.next(16, k, 1, 1, k == target ? 5 : 9, 80, 100);
        CHECK(k == target);
        CHECK(policy.next(16, k, 1, 5, 8, 80, 100) == 16);
        CHECK(policy.next(16, 16, 5, 1, 8, 80, 100) == target);
    }
    for (int i = 0; i < 384 + 72; ++i) active = pool.next(12, active, active == 10 ? 7 : 9, 80, 100);
    CHECK(active == 10 && pool.hold == 768 && !pool.probe(12, 3));
    for (int i = 0; i < 18; ++i) active = pool.next(12, active, 24, 80, 100);
    CHECK(active == 12 && pool.hold == 0 && pool.stable == 0);
    CHECK(!PromptBudget::adaptive(true, true, false, 6));
    CHECK(!PromptBudget::adaptive(true, false, true, 6));
    CHECK(!PromptBudget::adaptive(true, false, false, 1));
    CHECK(!PromptBudget::adaptive(false, false, false, 6));
    for (int cap : {0, 12228}) {
        const bool adapt = PromptBudget::adaptive(true, false, false, 6);
        CHECK(adapt && PromptBudget::balanced(adapt, false, cap));
        CHECK(!PromptBudget::balanced(adapt, true, cap));
        CHECK(PromptBudget::balanced(false, false, cap) == (cap > 0));
        PromptBudget p;
        CHECK(p.window(1) == 4096 && p.window(3) == 3072 && p.window(5) == 2048);
        p.observe(512, 10000, true);
        CHECK(p.cold);
        p.observe(2048, 1800, true);
        CHECK(p.window(5) == 1024 && p.window(1) == 2048);
        for (int i = 0; i < 2; ++i) p.observe(1024, 120, true);
        CHECK(p.window(5) == 1024);
        p.observe(1024, 120, true);
        CHECK(p.window(5) == 1536);
        for (int i = 0; i < 40; ++i) p.observe(4096, 100, true);
        CHECK(p.window(1) == 8192 && p.window(5) == 6144);
    }
    PromptBudget constrained;
    constrained.observe(1792, 2100);
    CHECK(constrained.rows == 2048);
    PromptBudget budget;
    for (int i=0; i<8; ++i) budget.observe(2048, 2200);
    CHECK(budget.rows == 2048);
    budget.observe(100, 0.1);
    CHECK(budget.fast == 0);
    for (int i=0; i<30; ++i) budget.observe(12288, 500);
    CHECK(budget.rows == 12288);
    basalt::prefill::ShareBalance b;
    b.last = b.bin(256);
    b.fraction = .5;
    b.cpu = 20;
    CHECK(b.choose(256, .5) == .5);
    for (int i=0; i<5; ++i) b.observe(10);
    CHECK(b.choose(256, .5) < .5 && b.choose(8192, .5) == .5);
    for (int i=0; i<5; ++i) b.observe(60);
    CHECK(b.choose(256, .5) >= .49);
    // the new gates have live forms: an override wins over the startup value, NaN clears it back
    CHECK(basalt::core::exp_live_slot("adapt_decay") && basalt::core::exp_live_slot("adapt_every") &&
          basalt::core::exp_live_slot("adapt_swaps") && basalt::core::exp_live_slot("decode_cpu_share") &&
          basalt::core::exp_live_slot("cum_scale") && basalt::core::exp_live_slot("prompt_floor_rows") &&
          basalt::core::exp_live_slot("floor_bind"));
    CHECK(basalt::core::exp_flag("adapt_decay", 0.7) == 0.7);
    basalt::core::exp_live_set("adapt_decay", 0.9);
    CHECK(basalt::core::exp_flag("adapt_decay", 0.7) == 0.9);
    basalt::core::exp_live_set("adapt_decay", std::numeric_limits<double>::quiet_NaN());
    CHECK(basalt::core::exp_flag("adapt_decay", 0.7) == 0.7);
    // the prompt budget's trial gates are read per call: a live floor binds the window at once
    basalt::core::exp_live_set("prompt_floor_rows", 7000);
    PromptBudget live_floor;
    CHECK(live_floor.window(5) == 7000);   // the computed 2048 is lifted to the floor
    basalt::core::exp_live_set("prompt_floor_rows", 1024);
    CHECK(live_floor.window(5) == 2048);
    basalt::core::exp_live_set("floor_bind", 1);
    CHECK(live_floor.window(5) == 1024);   // one quarter instead of two
    basalt::core::exp_live_set("floor_bind", std::numeric_limits<double>::quiet_NaN());
    CHECK(live_floor.window(5) == 2048);
    std::puts("live_tuning_test OK");
}
