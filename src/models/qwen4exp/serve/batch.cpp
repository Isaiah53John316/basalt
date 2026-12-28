// src/models/qwen4exp/serve/batch.cpp - the batch slots' rounds on Flash-Next: the shared rounds (batch_round.cpp) over
// the slots' sessions (slot_session.cpp), with the elastic KV and the adaptive tier between rounds.
#include "basalt/core/live_policy.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/decode_host_timing.hpp"
#include "basalt/core/window_clock.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "session.hpp"

#include <algorithm>
#include <fstream>

namespace basalt::models::qwen4exp::serve {

uint64_t Engine::row_hash(int c, int t) {
    lh_buf.resize((size_t) n_vocab);
    if (!chain(c).v0->copy_logits(t, lh_buf.data())) return 0;
    uint64_t h = 1469598103934665603ull;
    const uint32_t* w = reinterpret_cast<const uint32_t*>(lh_buf.data());
    for (size_t i = 0; i < lh_buf.size(); ++i) { h ^= w[i]; h *= 1099511628211ull; }
    return h;
}

// Poll at most twice a second and only between windows or before an exclusive prompt read.
// Spec and pool-workers in the startup file are the hard allocation ceilings.
void Engine::tune_boundary(bool decode, int running) {
    if (!live.live_applied_cleared && !o.live_tuning_file.empty()) {
        // The readback belongs to this run: a previous run's snapshot must not survive into /v1/status.
        live.live_applied_cleared = true;
        std::ofstream cleared(o.live_tuning_file + ".applied", std::ios::trunc);
        if (cleared.fail())
            basalt::log::warn("basalt live", "the stale applied snapshot beside %s could not be cleared",
                              o.live_tuning_file.c_str());
    }
    if (o.live_tuning_file.empty() || !df_on || !batch_spec || o.reproducible || multi_gpu || o.no_pool || turns) return;
    const auto now = std::chrono::steady_clock::now();
    const int total = pool.workers();
    int want = pool.active_workers();
    bool reset = false;
    if (now >= live.poll_after) {
        live.poll_after = now + std::chrono::milliseconds(kLivePollMs);
        char buf[kLiveMaxBytes + 1];
        std::string text;
        if (auto* f = basalt::platform::open_file_utf8(o.live_tuning_file, "rb")) {
            const size_t n = std::fread(buf, 1, sizeof buf, f);
            if (n < sizeof buf && !std::ferror(f)) text.assign(buf, n);
            std::fclose(f);
        }
        if (text != live.previous || live.bad || !live.enabled) {
            LiveSettings next;
            if (!LiveSettings::parse(text, S, total, o.batch, o.max_context, next)) {
                if (!live.bad) basalt::log::warn("basalt live", "unreadable or invalid tuning JSON; keeping prior settings. Ceilings: spec=%d workers=%d slots=%d context=%lld", S, total, o.batch, (long long) o.max_context);
                live.bad = true;
            } else {
                if (!live.enabled || next.workers != live.settings.workers) {
                    live.learner = {};
                    reset = true;
                    want = next.workers ? next.workers : total;
                }
                live.settings = next;
                live.enabled = true;
                live.bad = false;
                live.previous = text;
                // The kernel gates take the snapshot's knobs; an absent one clears its override back to
                // the --exp gate or the kernel's default.
                const auto nan = std::numeric_limits<double>::quiet_NaN();
                basalt::core::exp_live_set("moe_cfg", next.moe_cfg >= 0 ? next.moe_cfg : nan);
                basalt::core::exp_live_set("hc_2cta", next.hc_2cta >= 0 ? next.hc_2cta : nan);
                basalt::core::exp_live_set("mid_db", next.mid_db >= 0 ? next.mid_db : nan);
                // The adaptive tier, the decode bus share and the trial gates follow the same rule.
                // adapt-swaps clamps to the startup value: the RAM spare arena is sized for the
                // startup round, so a larger live value would have no free places to evict into.
                const int swaps = next.adapt_swaps >= 0 ? std::min(next.adapt_swaps, o.adapt_swaps) : -1;
                basalt::core::exp_live_set("adapt_decay", next.adapt_decay >= 0 ? next.adapt_decay : nan);
                basalt::core::exp_live_set("adapt_every", next.adapt_every >= 0 ? next.adapt_every : nan);
                basalt::core::exp_live_set("adapt_swaps", swaps >= 0 ? swaps : nan);
                basalt::core::exp_live_set("decode_cpu_share", next.cpu_share >= 0 ? next.cpu_share : nan);
                basalt::core::exp_live_set("cum_scale", next.cum_scale >= 0 ? next.cum_scale : nan);
                basalt::core::exp_live_set("prompt_floor_rows", next.floor_rows >= 0 ? next.floor_rows : nan);
                basalt::core::exp_live_set("floor_bind", next.floor_bind >= 0 ? next.floor_bind : nan);
                auto& policy = basalt::core::live_policy();
                policy.spread.store(next.spread);
                policy.width.store(next.width);
                policy.predict.store(next.predict);
                policy.bus_percent.store(next.bus_percent);
                // The profile saver's path and interval swap here, between requests. A path the model
                // rejects keeps the prior one; the rest of the snapshot still applies.
                if (!next.profile_save.empty()) {
                    std::string perr;
                    if (!basalt::core::check_profile_save_path(next.profile_save, o.model, perr))
                        basalt::log::warn("basalt live", "expert-profile-save %s rejected: %s; keeping the prior path",
                                          next.profile_save.c_str(), perr.c_str());
                    else {
                        std::lock_guard<std::mutex> g(policy.lock);
                        policy.profile_save = next.profile_save;
                    }
                }
                if (next.profile_min >= 0) {
                    std::lock_guard<std::mutex> g(policy.lock);
                    policy.profile_min = next.profile_min;
                }
                std::string eff_path;
                double eff_min = 0;
                {
                    std::lock_guard<std::mutex> g(policy.lock);
                    eff_path = policy.profile_save.empty() ? o.expert_profile_save : policy.profile_save;
                    eff_min = policy.profile_min >= 0 ? policy.profile_min : o.expert_profile_save_min;
                }
                // The applied snapshot, for the server's status readback: null where a key is auto or absent.
                const auto json_str = [](const std::string& s) {
                    std::string out = "\"";
                    for (const char c : s) {
                        if (c == '"' || c == '\\') out += '\\';
                        out += c;
                    }
                    return out + "\"";
                };
                {
                    std::ofstream applied(o.live_tuning_file + ".applied", std::ios::trunc);
                    applied << "{\"spec\":" << (next.spec ? std::to_string(next.spec) : "null")
                            << ",\"pool-workers\":" << (next.workers ? std::to_string(next.workers) : "null")
                            << ",\"prefill-cpu-share\":" << (next.share >= 0 ? std::to_string(next.share) : "null")
                            << ",\"draft-aggressiveness\":" << next.aggression
                            << ",\"moe-cfg\":" << (next.moe_cfg >= 0 ? std::to_string(next.moe_cfg) : "null")
                            << ",\"hc-2cta\":" << (next.hc_2cta >= 0 ? std::to_string(next.hc_2cta) : "null")
                            << ",\"expert-predict\":" << (next.predict >= 0 ? std::to_string(next.predict) : "null")
                            << ",\"decode-bus-percent\":" << (next.bus_percent >= 0 ? std::to_string(next.bus_percent) : "null")
                            << ",\"spec-dynamic-width\":" << (next.width >= 0 ? std::to_string(next.width) : "null")
                            << ",\"prompt-spread\":" << (next.spread >= 0 ? std::to_string(next.spread) : "null")
                            << ",\"mid-db\":" << (next.mid_db >= 0 ? std::to_string(next.mid_db) : "null")
                            << ",\"adapt-decay\":" << (next.adapt_decay >= 0 ? std::to_string(next.adapt_decay) : "null")
                            << ",\"adapt-every\":" << (next.adapt_every >= 0 ? std::to_string(next.adapt_every) : "null")
                            << ",\"adapt-swaps\":" << (swaps >= 0 ? std::to_string(swaps) : "null")
                            << ",\"decode-cpu-share\":" << (next.cpu_share >= 0 ? std::to_string(next.cpu_share) : "null")
                            << ",\"cum-scale\":" << (next.cum_scale >= 0 ? std::to_string(next.cum_scale) : "null")
                            << ",\"prompt-floor-rows\":" << (next.floor_rows >= 0 ? std::to_string(next.floor_rows) : "null")
                            << ",\"floor-bind\":" << (next.floor_bind >= 0 ? std::to_string(next.floor_bind) : "null")
                            << ",\"expert-profile-save\":" << (eff_path.empty() ? "null" : json_str(eff_path).c_str())
                            << ",\"expert-profile-save-every\":" << (eff_path.empty() ? "null" : std::to_string(eff_min)) << "}\n";
                    applied.flush();
                    if (applied.fail())
                        basalt::log::warn("basalt live", "the applied snapshot could not be written beside %s",
                                          o.live_tuning_file.c_str());
                }
                basalt::log::info("basalt live", "spec=%s (ceiling %d) pool-workers=%s (ceiling %d) prefill-cpu-share=%s draft-aggressiveness=%d moe-cfg=%s hc-2cta=%s mid-db=%s",
                    next.spec ? std::to_string(next.spec).c_str() : "auto", S,
                    next.workers ? std::to_string(next.workers).c_str() : "auto", total,
                    next.share >= 0 ? std::to_string(next.share).c_str() : "auto", next.aggression,
                    next.moe_cfg >= 0 ? std::to_string(next.moe_cfg).c_str() : "off",
                    next.hc_2cta >= 0 ? std::to_string(next.hc_2cta).c_str() : "off",
                    next.mid_db >= 0 ? std::to_string(next.mid_db).c_str() : "off");
                basalt::log::info("basalt live", "adapt-decay=%s adapt-every=%s adapt-swaps=%s decode-cpu-share=%s cum-scale=%s prompt-floor-rows=%s floor-bind=%s",
                    next.adapt_decay >= 0 ? std::to_string(next.adapt_decay).c_str() : "off",
                    next.adapt_every >= 0 ? std::to_string(next.adapt_every).c_str() : "off",
                    swaps >= 0 ? std::to_string(swaps).c_str() : "off",
                    next.cpu_share >= 0 ? std::to_string(next.cpu_share).c_str() : "off",
                    next.cum_scale >= 0 ? std::to_string(next.cum_scale).c_str() : "off",
                    next.floor_rows >= 0 ? std::to_string(next.floor_rows).c_str() : "off",
                    next.floor_bind >= 0 ? std::to_string(next.floor_bind).c_str() : "off");
                basalt::log::info("basalt live", "expert-profile-save=%s expert-profile-save-every=%s",
                    eff_path.empty() ? "off" : eff_path.c_str(),
                    eff_path.empty() ? "off" : std::to_string(eff_min).c_str());
            }
        }
    }
    if (!live.enabled) return;
    const auto& d = drive.d;
    if (live.settings.workers) want = live.settings.workers;
    else if (decode && !reset) {
        want = live.learner.next(total, want, slots_running_, running, d.ms_run - live.last_ms, (double) d.multi_misses - (double) live.last_misses,
                                 (double) d.multi_entries - (double) live.last_rows, ver.ms_wait - live.last_wait);
    }
    live.last_wait = ver.ms_wait;
    live.last_ms = d.ms_run;
    live.last_misses = d.multi_misses;
    live.last_rows = d.multi_entries;
    if (want != pool.active_workers())
        basalt::log::info("basalt live", "active workers=%d", pool.set_active_workers(want));
}

// Before each round of the shared engine: the adaptive tier follows what all the slots' rows route (a round every
// --adapt-every windows).  Its steps are taken once their copies are done; the copies out of the RAM tier (which may read the
// experts file) are queued from a worker thread beside the windows, so no window waits for one.
bool Engine::round_begin(int running, std::string& e) {
    const auto begin = Clock::now();
    if (loan_return_.residency_pending && !finish_loan_return(true, e)) return false;
    // A multi-slot server completes the return here, before the adaptive round ranks: ranking around the
    // loan-protected experts would pick different victims than the synchronous refill's restored residency.
    if ((loan_return_.residency_pending || (o.batch > 1 && (loan_return_.state.active() || !loan_return_.failed.empty()))) &&
        !finish_loan_return(true, e)) return false;
    if (pipe_since_upkeep_ > 0) {   // round_begin runs only on the serial path, so a count here is exactly one drain
        ++bt_drain;
        if (pipe_since_upkeep_ >= Engine::kPipeUpkeepJobs) ++bt_drain_upkeep;
    }
    pipe_since_upkeep_ = 0;   // (nothing is in flight here: the pipeline's upkeep is this call)
    pipe_ok_ = false;
    const auto before_tuning = Clock::now();
    tune_boundary(true, running);
    const auto after_tuning = Clock::now();
    if (!keep_own_) {   // the buffers a read kept for the admission that followed it: reclaimed only while no read is open
        release_kept_own();
    }
    const Clock::time_point rb0 = Clock::now();
    if (last_window_end_ != Clock::time_point{}) {
        bt_gap += std::chrono::duration<double, std::milli>(rb0 - last_window_end_).count();
        bt_enter += std::chrono::duration<double, std::milli>(before_tuning - begin).count();
        bt_tune += std::chrono::duration<double, std::milli>(after_tuning - before_tuning).count();
        bt_release += std::chrono::duration<double, std::milli>(rb0 - after_tuning).count();
    }
    if (bt_windows >= 256) {   // the engine's share of a round and the window's, over the last 256 windows
        if (kv_budget && kv_budget->host_mapped)
            basalt::log::info("basalt batch", "KV mapping: active=%d device=%llu host=%llu peak-host=%llu cumulative-host=%llu bytes",
                              running, (unsigned long long) kv_budget->device, (unsigned long long) kv_budget->host,
                              (unsigned long long) kv_budget->peak_host, (unsigned long long) kv_budget->host_mapped);
        const double w = (double) bt_windows;
        const double st0_ms = ver.ms_stage_run + (pipe_batch_on ? ver_b.ms_stage_run : 0.0);
        const double st1_ms = n_stages > 1 ? stage_ver(1).ms_stage_run + (pipe_batch_on ? stage_verb(1).ms_stage_run : 0.0) : 0.0;
        const double pj = (double) std::max<int64_t>(1, bt_pipe);
        basalt::log::info("basalt batch", "%lld windows, %.2f rows each: window %.2f ms (commit %.2f, draft %.2f), between windows %.2f ms, "
                          "round upkeep %.2f ms, stage0 %.2f ms, stage1 %.2f ms, pipelined %lld (chain A %lld, chain B %lld), s0 %.2f ms, s1 %.2f ms, drains %lld (%lld for upkeep)",
                          (long long) bt_windows, bt_rows / w, bt_run / w, bt_commit / w, bt_draft / w, bt_gap / w, bt_up / w, st0_ms / w, st1_ms / w,
                          (long long) bt_pipe, (long long) bt_chain[0], (long long) bt_chain[1], bt_s0 / pj, bt_s1 / pj,
                          (long long) bt_drain, (long long) bt_drain_upkeep);
        for (int st = 0; st < n_stages; ++st) stage_ver(st).ms_stage_run = 0;
        if (pipe_batch_on)
            for (int st = 0; st < 2; ++st) stage_verb(st).ms_stage_run = 0;
        bt_pipe = bt_chain[0] = bt_chain[1] = 0;
        bt_drain = bt_drain_upkeep = 0;
        bt_s0 = bt_s1 = 0;
        {   // the windows' host side by section, and the experts the CPU served, a window and a layer
            const auto& d = drive.d;
            const DispSnap n1{ver.ms_wait, ver.ms_pool, ver.ms_host, d.ms_plan, d.ms_actq, d.ms_jobs, d.ms_run, d.multi_misses, d.multi_entries, d.cache_hits, d.pcie_experts, d.peer_entries};
            const double L = (double) g.n_layers;
            basalt::log::info("basalt batch", "per window: GPU-reach wait %.2f ms, host per window %.2f ms (plan %.2f, activations %.2f, jobs %.2f, CPU run %.2f), stage %.2f; "
                              "per layer: %.2f CPU experts (%.2f entries), %.2f VRAM hits, %.2f over PCIe, %.2f on the peer GPU; staged copies %.1f GB/s measured",
                              (n1.wait - bt_ds.wait) / w, (n1.pool - bt_ds.pool) / w, (n1.plan - bt_ds.plan) / w, (n1.actq - bt_ds.actq) / w,
                              (n1.jobs - bt_ds.jobs) / w, (n1.run - bt_ds.run) / w, (n1.host - bt_ds.host) / w,
                              (double) (n1.misses - bt_ds.misses) / (w * L), (double) (n1.entries - bt_ds.entries) / (w * L),
                              (double) (n1.hits - bt_ds.hits) / (w * L), (double) (n1.pcie - bt_ds.pcie) / (w * L), (double) (n1.peer - bt_ds.peer) / (w * L), link_gbps_);
            if (!d.layer_cpu_us.empty()) {
                const auto measured = std::count_if(d.layer_cpu_us.begin(), d.layer_cpu_us.end(),
                                                    [](double us) { return us > 0 && std::isfinite(us); });
                const double jobs = (double) (n1.misses - bt_ds.misses);
                const double entries = (double) (n1.entries - bt_ds.entries);
                basalt::log::info("basalt batch", "expert cost: measured=%d/%d CPU jobs=%.0f routed rows=%.0f rows/job=%.3f",
                                  (int) measured, (int) d.layer_cpu_us.size(), jobs, entries, jobs > 0 ? entries / jobs : 0.0);
            }
            bt_ds = n1;
        }
        const std::string pr = ver.profile_report();   // --profile: the window's GPU stages
        if (!pr.empty()) basalt::log::raw("basalt batch GPU stages (ms/window):%s\n", pr.c_str());
        basalt::log::info("basalt batch", "per window: %.2f slots, %.2f tokens kept, %.2f drafts offered, %.2f accepted",
                          (double) bt_slotwin / w, (double) bt_tokens / w, (double) bt_dr_off / w, (double) bt_dr_acc / w);
        bt_slotwin = bt_tokens = bt_dr_off = bt_dr_acc = 0;
        bt_windows = bt_rows = 0;
        if (live.enabled)
            basalt::log::info("basalt batch", "gap ms/window: before round %.3f, entry %.3f, tuning %.3f, release %.3f, prompt limit %d",
                              (bt_gap - bt_enter - bt_tune - bt_release) / w, bt_enter / w, bt_tune / w, bt_release / w, live.prompt.rows);
        bt_enter = bt_release = bt_tune = 0;
        bt_run = bt_commit = bt_draft = bt_gap = bt_up = 0;
    }
    slots_running_ = running;
    kv_keep_routed = running > 1;   // a fit while slots decode keeps their routed experts
    chains_[1].unkept = false;   // nothing is in flight here: a stage 0 that failed after its reserve must not hold the flag
    if (give_back_due_) {
        give_back_due_ = false;
        std::string ge;
        if (!pipe_give_back(ge) && !ge.empty()) basalt::log::warn("basalt serve", "pipe batch: chain B keeps its VRAM (%s)", ge.c_str());
    }
    trims_due_apply();
    room_take();
    using Host = basalt::core::DecodeHostTiming;
    Host::mark(-1);
    apply_pending(o.reproducible);   // --reproducible: swaps take their next phase at each round
    Host::mark(Host::kApplyPending);
    if (batch_adapt) {
        const Clock::time_point ta = Clock::now();
        bool ok = true, acted = false;
        ++ba_win;
        const int every = (int) basalt::core::exp_flag("adapt_every", o.adapt_every);
        // each step lands at its window count, whether or not the copies are done (the window waits for them): which
        // experts the GPU computes and which the CPU does round differently, so a swap landing when a copy happens to
        // finish would change a row's bits from run to run
        if (ba_job) {
            Host::mark(-1);
            ba_join();
            Host::mark(Host::kAdaptJoin);
        }
        {
            if (xq_stage != 0) {
                const int was = xq_stage;
                ok = xq_advance(true);
                // the copies are taken here, on the windows' thread, so the next window's launch cannot reach
                // for them while the worker runs them
                if (ok && was == 1 && xq_stage == 2) {
                    if (std::function<void()> copies = ver.take_post_launch()) {
                        if (basalt::core::diagnostics().decode_timing) {
                            ba_thr.run([this, copies = std::move(copies)] {
                                const auto start = Clock::now();
                                copies();
                                adapt_worker_ns.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                              Clock::now() - start).count(), std::memory_order_relaxed);
                            });
                        } else {
                            ba_thr.run(std::move(copies));
                        }
                        ba_job = true;
                    }
                }
                acted = true;
            } else if (every > 0 && ba_win % every == 0) {
                const int64_t np0 = xq_noplace;
                ok = xq_round();
                ba_swaps += (int64_t) xq.size();
                ba_noplace += xq_noplace - np0;
                ++ba_rounds;
                acted = true;
            }
        }
        std::string perr;
        if (ok && acted && !ver.dm_presync(perr)) basalt::log::warn("basalt serve", "%s", perr.c_str());
        if (!ok) { e = "an adaptive refill failed"; return false; }
        ba_ms += std::chrono::duration<double, std::milli>(Clock::now() - ta).count();
        if (ba_win % 2000 == 0 && ba_win > 0) {   // the swap rate and the hit rate over the last 2000 windows
            const int64_t h = drive.d.cache_hits, m = drive.d.multi_misses;
            basalt::log::info("basalt batch adapt", "window %lld: %lld swaps in %lld rounds, VRAM hits %.2f and CPU "
                                 "experts %.2f per layer-window, %lld rounds ranked during the drafts", (long long) ba_win,
                         (long long) (ba_swaps - ba_swaps_l), (long long) (ba_rounds - ba_rounds_l),
                         (double) (h - ba_h_l) / (2000.0 * g.n_layers), (double) (m - ba_m_l) / (2000.0 * g.n_layers),
                         (long long) (ba_ahead - ba_ahead_l));
            ba_swaps_l = ba_swaps; ba_rounds_l = ba_rounds; ba_h_l = h; ba_m_l = m; ba_ahead_l = ba_ahead;
        }
    } else if (multi_gpu && !drive.d.usage.empty()) {
        // a layer split: the plain round; each swap stays inside its layer's own stage cache
        const int every = (int) basalt::core::exp_flag("adapt_every", o.adapt_every);
        const Clock::time_point ta = Clock::now();
        if (every > 0 && ++ba_win % every == 0 && pending.empty()) {
            if (!adapt()) { e = "an adaptive refill failed"; return false; }
            if (!pending.empty()) {
                res_upload();   // the evicted experts leave every device's table before the next window
                ba_swaps += (int64_t) pending.size();
            }
            ++ba_rounds;
        }
        ba_ms += std::chrono::duration<double, std::milli>(Clock::now() - ta).count();
        if (ba_win % 2000 == 0 && ba_win > 0) {   // the swap rate and the hit rate over the last 2000 windows
            const int64_t h = drive.d.cache_hits, m = drive.d.multi_misses;
            basalt::log::info("basalt batch adapt", "split window %lld: %lld swaps in %lld rounds, VRAM hits %.2f and CPU "
                                 "experts %.2f per layer-window", (long long) ba_win, (long long) (ba_swaps - ba_swaps_l),
                         (long long) (ba_rounds - ba_rounds_l), (double) (h - ba_h_l) / (2000.0 * g.n_layers),
                         (double) (m - ba_m_l) / (2000.0 * g.n_layers));
            ba_swaps_l = ba_swaps; ba_rounds_l = ba_rounds; ba_h_l = h; ba_m_l = m;
        }
    }
    {   // the pipeline's standing conditions: nothing changes them until the next round_begin (a KV move clears pipe_ok_;
        // swaps start here, loans and reads are commands, which drain the pipeline first, and a window whose graphs are
        // held captures nothing)
        int why = 0, why_v = -1, why_r = 0;
        if (!pipe_batch_on || n_stages != 2) why = 1;
        else if (std::any_of(vis_slot.begin(), vis_slot.end(), [](const SlotVision& s) { return !s.imgs.empty(); })) why = 2;
        else if (xq_stage != 0 || ba_job || !pending.empty()) why = 3;
        else if (!pipe_experts_home()) why = 7;
        else {
            basalt::core::Verifier* const vs[4] = {chains_[0].v0, chains_[0].v1, chains_[1].v0, chains_[1].v1};
            for (int k = 0; k < 4 && why == 0; ++k) {
                if (!vs[k]->zero_doorbell()) why = 4;
                else if (vs[k]->batch_streamed()) why = 5;
                else
                    for (int R = 1; R <= ver.max_t() && why == 0; ++R)
                        if (!vs[k]->batch_rows_held(R)) { why = 6; why_r = R; }
                if (why != 0) why_v = k;
            }
        }
        pipe_ok_ = why == 0;
        if (pipe_batch_on && !o.diag_batch_check && why != pipe_why_) {   // once per change
            static const char* const text[8] = {"on", "off: no second chain", "off: pictures are loaded (the image positions reach one chain)",
                                                "off: an expert swap is in flight", "off: a verifier's windows ring the host (not zero-doorbell)",
                                                "off: a slot's K/V is streamed", "off: a row count's graphs are not captured",
                                                "off: experts are out of VRAM"};
            basalt::log::info("basalt batch", "pipe batch: %s (verifier %d of A0 A1 B0 B1, rows %d)", text[why], why_v, why_r);
            pipe_why_ = why;
        }
    }
    bt_up += std::chrono::duration<double, std::milli>(Clock::now() - rb0).count();
    Host::mark(-1);
    return true;
}

// One window of the slots' segments on the verifier: segment i is reqs[i] in slot ss[i]'s state.  The last window's
// commit lands first; each row's pick goes to win_out.  The window is two halves: s0 runs settle, the rings, the slot
// tables and the card-0 stage; s1 runs the stages after it (the chain's tail) and the counters.
bool Engine::slot_windows(Session* const* ss, const basalt::model::DecodeRequest* reqs, int n, std::string& e) {
    WinArgs w;
    return slot_windows_s0(ss, reqs, n, 0, w, e) && slot_windows_s1(w, e);
}

uint64_t Session::adapter_id(const std::string& name, bool& known) const {
    return basalt::adapter::id_of(e_.g.adapters, name, known);
}

bool Session::adapter_decode_only(uint64_t id) const {
    return basalt::adapter::decode_only_of(e_.g.adapters, id);
}

void Session::set_adapter(uint64_t id) {
    if (e_.g.adapters != nullptr) e_.slot_adapter[(size_t) b_] = e_.g.adapters->by_id(id);
}

bool Engine::slot_windows_s0(Session* const* ss, const basalt::model::DecodeRequest* reqs, int n, int c, WinArgs& w, std::string& e) {
    constexpr int MR = basalt::kernels::kVerifyMaxT;
    struct SlotDrawn { bool valid; int64_t pos; int32_t anchor; int n; int bank; } drawn[MR];
    for (int i = 0; i < n; ++i) {
        Session& s = *ss[i];
        if (i < MR) drawn[i] = {s.drawn_valid_, s.drawn_pos_, s.drawn_anchor_, s.drawn_n_, s.drawn_bank_};
        s.clear_drawn();
    }
    if (n < 1 || n > MR) { e = "a batch window of " + std::to_string(n) + " segments"; return false; }
    tp_recover(false);
    solo_leave(e);
    // both chains settle: the other chain's open commit must land before this window reads the slot state
    if (!commit_settle(e)) return false;
    w.chain = c & 1;
    Chain& ch = chain(c);
    int* const slots = w.slots;
    int* const lens = w.lens;
    int64_t* const pos = w.pos;
    int32_t* const tok = w.tok;
    int R = 0, pen_h = 0;
    for (int i = 0; i < n; ++i)
        if (!df_rings(ss[i]->b_, e)) return false;
    for (int i = 0; i < n; ++i) {
        const basalt::model::DecodeRequest& r = reqs[i];
        if (r.n_tokens < 1 || R + r.n_tokens > MR) { e = "a batch window of more than " + std::to_string(MR) + " rows"; return false; }
        Session& s = *ss[i];
        s.chain_ = c & 1;
        slots[i] = s.b_;
        {   // the slot's draws: the request's sampling and its draw counter (greedy without one)
            basalt::kernels::SamplerParams sp = s.sampling(r);
            s.last_sp_ = sp;
            sp.n_drawn = 0;
            sp.drafts = nullptr;
            sp.q_ids = nullptr;
            sp.q_p = nullptr;
            sp.q_n = 0;
            const float draw_scale = (float) basalt::core::exp_flag("df2_draw_temp", 0.4);
            if (df_on && draw_scale > 0.0f && sp.draw_drafts && !sp.greedy && sp.temperature > 0.0f && r.drawn_drafts &&
                r.n_tokens > 1 && drawn[i].valid && (!pipe_batch_on || drawn[i].bank == (c & 1)) &&
                drawn[i].pos == r.pos && drawn[i].anchor == r.tokens[0] &&
                r.n_tokens - 1 <= drawn[i].n && r.n_tokens - 1 <= s.n_dr_) {
                bool match = true;
                for (int j = 0; j < r.n_tokens - 1; ++j)
                    if (r.tokens[j + 1] != s.dr_[j]) { match = false; break; }
                if (match) {
                    sp.n_drawn = r.n_tokens - 1;
                    sp.q_ids = dflash2.slot_q_ids_dev(s.b_, drawn[i].bank);
                    sp.q_p = dflash2.slot_q_p_dev(s.b_, drawn[i].bank);
                    sp.q_n = dflash2.config().top_k;
                }
            }
            ch.v0->set_slot_sampling(s.b_, sp);
            if (g.adapters != nullptr) ch.v0->set_slot_adapter(s.b_, adapter_of(s.b_));
        }
        lens[i] = r.n_tokens;
        pos[i] = r.pos;
        s.r0_ = R;
        s.rows_ = r.n_tokens;
        s.pos0_ = r.pos;
        s.own_ = r.drawn_drafts;
        s.reading_win_ = r.sampling == nullptr;
        if (df_on && s.reading_win_) dflash2.note_prompt(r.tokens, r.n_tokens);   // folded prompt read: rare words for the draft list
        std::copy(r.tokens, r.tokens + r.n_tokens, tok + R);
        R += r.n_tokens;
        if (r.history != nullptr) pen_h = std::max(pen_h, r.history_len);
    }
    // the penalty histories, one row of pen_h per window row: a segment's rows as its window gave them, -1 in front (the
    // sampler reads only a row's last penalty_last_n); a window without penalties hands the sampler no buffer
    int32_t* const dh = (c & 1) != 0 && d_hist_b != nullptr ? d_hist_b : d_hist;   // each chain its own buffer
    if (pen_h > 0) {
        const bool async_ok = hist_pin != nullptr && last_st == nullptr;
        int32_t* dst_h = async_ok ? hist_pin : hist_stage.data();
        for (int i = 0; i < n; ++i) {
            const basalt::model::DecodeRequest& r = reqs[i];
            const int hl = r.history != nullptr ? r.history_len : 0;
            for (int j = 0; j < r.n_tokens; ++j) {
                int32_t* row = dst_h + (size_t) (ss[i]->r0_ + j) * (size_t) pen_h;
                std::fill(row, row + (pen_h - hl), -1);
                if (hl > 0) std::copy(r.history + (size_t) j * hl, r.history + (size_t) (j + 1) * hl, row + (pen_h - hl));
            }
        }
        const size_t bytes = (size_t) R * (size_t) pen_h * sizeof(int32_t);
        const basalt::core::OnDevice on_h(hist_dev);
        const cudaError_t ce = async_ok ? cudaMemcpyAsync(dh, dst_h, bytes, cudaMemcpyHostToDevice, ver.stream())
                                        : basalt::core::device_copy(dh, dst_h, bytes, cudaMemcpyHostToDevice);
        if (ce != cudaSuccess) {
            e = "batch: the penalty histories could not be staged";
            return false;
        }
    }
    ch.v0->set_batch_history(pen_h > 0 ? dh : nullptr, pen_h);
    if (!w.piped) {   // (a staged window rings no layer: it never reaches the host dispatch, and another thread may)
        drive.d.layers = 0;
        drive.d.experts = 0;
        drive.d.failed = false;
        drive.d.row_adapter = nullptr;
        if (adapter_of(slots[0]) >= 0 && g.adapters->experts()) {
            row_adapter.clear();
            for (int i = 0; i < n; ++i) row_adapter.insert(row_adapter.end(), (size_t) lens[i], adapter_of(slots[i]));
            drive.d.adapters = g.adapters;
            drive.d.row_adapter = row_adapter.data();
        }
    }
    // A multi-slot server waits for the whole publication, never routing around a missing expert.
    if (!finish_loan_return(o.batch > 1 || !ver.loan_cpu_misses(R), e)) return false;
    w.n = n;
    w.R = R;
    w.w0 = Clock::now();
    if (!ch.v0->run_slot_segs_one(slots, lens, n, tok, pos, win_pool_fn, w.chain != 0 ? (void*) &split_drive_b : win_pool_user, ch.out, e)) {
        if ((!w.piped || !ch.v0->zero_doorbell()) && drive.d.failed && drive.d.fail) e = drive.d.fail;
        if (!w.piped && drive.d.failed) ch.v0->fold_revoke_window();   // the verifier confirmed a window whose pool failed
        return false;
    }
    return true;
}

// The chain's tail: each stage after the card-0 one runs its window, one after the other, into the same picks.
bool Engine::slot_windows_s1(WinArgs& w, std::string& e) {
    bool ok = true;
    Chain& ch = chain(w.chain);
    for (basalt::core::Verifier* v = ch.v0; ok && v->continues();) {
        basalt::core::Verifier* nx = v->next_stage();
        ok = nx->run_slot_segs_one(w.slots, w.lens, w.n, w.tok, w.pos, win_pool_fn, v->next_user(), ch.out, e);
        v = nx;
    }
    const bool rang = !w.piped || !(ch.v0->zero_doorbell() && ch.v1->zero_doorbell());   // a piped window that rang the host
    if (!ok || (rang && drive.d.failed)) {
        if (rang && drive.d.failed && drive.d.fail) e = drive.d.fail;
        if (rang && drive.d.failed) ch.v0->fold_revoke_window();   // the verifier confirmed a window whose pool failed
        return false;
    }
    if (loan_return_.state.active()) ++loan_return_.windows;
    const int R = w.R;
    const int n = w.n;
    ch.rows = R;
    ch.segs = n;
    if (ch.v0->fold_on()) ch.ticket = ch.v0->fold_ticket();
    if (!w.piped) measure_link(w.chain);
    bt_run += std::chrono::duration<double, std::milli>(Clock::now() - w.w0).count();
    ++bt_windows;
    bt_rows += R;
    last_window_end_ = Clock::now();
    return true;
}

void Engine::measure_link(int c) {
    const std::vector<int32_t>& fg = drive.d.fetch_groups;
    basalt::core::Verifier& cv = *chain(c).v0;
    if (o.reproducible || fg.empty() || chain(c).rows <= (cv.dm_rows() > 0 ? cv.dm_rows() : basalt::kernels::kVerifyHostPlanRows)) return;   // only the host-planned windows copy inline
    std::vector<unsigned long long> st;
    if (!cv.link_stamps(st)) return;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    double bytes = 0.0, ns = 0.0;
    for (size_t l = 0; l < fg.size() && 2 * l + 1 < st.size(); ++l) {
        if (fg[l] <= 0 || st[2 * l] == 0 || st[2 * l + 1] <= st[2 * l]) continue;
        bytes += (double) fg[l] * (double) lay.blob_bytes((int64_t) l);
        ns += (double) (st[2 * l + 1] - st[2 * l]);
    }
    if (bytes < 24e6 || ns <= 0.0) return;   // a few blobs: the copy's launch is most of its time
    const double rate = bytes / ns;           // bytes a ns = GB/s
    link_gbps_ = link_n_ == 0 ? rate : link_gbps_ + 0.05 * (rate - link_gbps_);
    ++link_n_;
    drive.d.bus_gbps = link_gbps_;
}

// The last window's commit, when it ran beside the drafts, lands (once).
bool Engine::commit_settle(std::string& e) {
    return commit_settle(0, e) && commit_settle(1, e);
}

bool Engine::commit_settle(int c, std::string& e) {
    Chain& ch = chain(c);
    if (!ch.commit_open) return true;
    ch.commit_open = false;
    const Clock::time_point c0 = Clock::now();
    const bool ok = ch.v0->commit_slots_end(e);
    if (!ok && df_on) df_settle_failed_gen_ = dflash2.launch_gen();
    bt_commit += std::chrono::duration<double, std::milli>(Clock::now() - c0).count();
    return ok;
}

bool Engine::window_parts(basalt::core::WindowParts& p) const {
    // both chains' stages: the dedup guards against the two chains overlapping or a chain cycling (ver_same can be
    // its own next with split_same), so no Verifier is summed twice and a cycle stops the walk instead of looping
    const basalt::core::Verifier* seen[16];
    int n_seen = 0;
    const auto add = [&](const basalt::core::Verifier* v) {
        for (int i = 0; i < n_seen; ++i) {
            if (seen[i] == v) return false;
        }
        if (n_seen == 16) return false;
        seen[n_seen++] = v;
        p.gpu_wait_ms += v->ms_wait;
        p.cpu_offload_ms += v->ms_pool;
        p.host_ms += v->ms_host;
        p.launch_ms += v->ms_launch;
        return true;
    };
    for (const basalt::core::Verifier* v = &ver; v != nullptr && add(v); v = v->next_stage()) {}
    for (const basalt::core::Verifier* v = &ver_b; v != nullptr && add(v); v = v->next_stage()) {}
    // the side time is not the verifier chains' own: take it from the shared clock's side totals so the gap lines
    // show measured side time instead of 0
    const basalt::core::window_clock::Totals w = basalt::core::window_clock::read();
    p.side_gpu_wait_ms = (double) w.side_gpu_wait / 1e6;
    p.side_cpu_ms = (double) w.side_cpu / 1e6;
    return true;
}

}  // namespace basalt::models::qwen4exp::serve
