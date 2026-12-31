// src/models/qwen4exp/serve/tier_profile.cpp - tier profile operations.
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "basalt/core/live_policy.hpp"
#include "session.hpp"
#include "tier_profile.hpp"

namespace basalt::models::qwen4exp::serve {

std::string Engine::effective_profile_save() const {
    const auto& p = basalt::core::live_policy();
    const std::lock_guard<std::mutex> g(p.lock);
    return p.profile_save.empty() ? o.expert_profile_save : p.profile_save;
}

double Engine::effective_profile_min() const {
    const auto& p = basalt::core::live_policy();
    const std::lock_guard<std::mutex> g(p.lock);
    return p.profile_min >= 0 ? p.profile_min : o.expert_profile_save_min;
}

void Session::between_requests() {
    const std::string stages = e_.ver.profile_report();
    if (!stages.empty()) basalt::log::raw("basalt serve GPU stages (ms/window):%s\n", stages.c_str());
    const std::string path = e_.effective_profile_save();
    if (path.empty()) return;
    if (!profile_save_due(!e_.heat.empty(), e_.effective_profile_min(), e_.profile_saved_at, Clock::now())) return;
    e_.ba_join();   // the last adaptive round may still be updating the placement and routing counts
    e_.save_profile("periodic", path);
}

// write the learned profile (between requests and at QUIT).  A swap or async loan return still in flight counts as
// done - its expert is resident once the copy lands.  `why`: for the log; `path`: the effective save target.
void Engine::save_profile(const char* why, const std::string& path) {
    if (heat.empty()) return;
    const std::vector<uint8_t> resident =
        profile_residency(g.n_expert, host_res, pending, xq_stage, xq, xq_copy_ok,
                          loan_return_.state.entries, loan_return_.state.published);
    std::string e;
    const auto ranked = basalt::core::rank_learned_profile(g.n_layers, g.n_expert, resident, heat,
                                                           profile_loaded);
    if (basalt::core::write_expert_profile(path, o.model, g.n_layers, g.n_expert, ranked, e))
        basalt::log::info("basalt serve", "expert profile saved to %s (%s)", path.c_str(), why);
    else
        basalt::log::warn("basalt serve", "the expert profile was not saved: %s", e.c_str());
    profile_saved_at = Clock::now();
}

}  // namespace basalt::models::qwen4exp::serve
