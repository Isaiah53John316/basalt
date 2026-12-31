// src/program/serve/batch_plan.hpp - how a round's windows share a batch's rows (no GPU).
#pragma once

#include "basalt/kernels/window_segs.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace basalt::program::serve {

// Separate a policy that trims proposals from a drafter that runs out of
// positions. Track only the longest proposal width seen in this interval.
// An occasional short final window must not count as exhausting a full block.
struct DraftCounts {
    int rounds = 0, slots = 0, candidates = 0, verified = 0, accepted = 0;
    int width = 0, available_full = 0, tested_full = 0, accepted_full = 0;
    float price = 1.0f;

    void observe(int proposed, int neural, int matched) {
        ++slots;
        candidates += proposed;
        verified += neural;
        accepted += std::clamp(matched, 0, neural);
        if (proposed > width) {
            width = proposed;
            available_full = tested_full = accepted_full = 0;
        }
        if (!width || proposed != width) return;
        ++available_full;
        if (neural != width) return;
        ++tested_full;
        if (matched >= width) ++accepted_full;
    }
};

// Where a round's proposed draft rows were cut, since the last report.
struct DraftCuts {
    int64_t budget = 0, confidence = 0, context = 0, outlimit = 0, fairness = 0, window = 0, grammar = 0, graphclass = 0;
};

// The --exp extra_row_hot rule's marginal since the last report: the rounds the extra row was given, the ms it cost (the
// group's mean ms a row) and the drafts it kept, so a win is read as ms per accepted token, not as width.
struct ExtraRow {
    int64_t rounds = 0;
    double ms = 0;
    int64_t accepted = 0;
};

// Do not spend the round's shared verification rows on drafts a live cap or context will discard.
inline int feasible_drafts(int proposed, int most, int limit, int64_t room) {
    return (int) std::max<int64_t>(0, std::min<int64_t>({proposed, most - 1, limit > 0 ? limit - 1 : most - 1,
                                                       room > 0 ? room - 1 : 0}));
}

/// The rows feasible_drafts cut from `proposed`, to the bucket of the term that bound them.
inline void note_feasible_cut(DraftCuts& cuts, int proposed, int feasible, int most, int limit, int64_t room) {
    if (feasible >= proposed) return;
    const int by_window = most - 1;
    const int by_out = limit > 0 ? limit - 1 : by_window;
    const int by_ctx = room > 0 ? (int) (room - 1) : 0;
    if (by_window <= by_out && by_window <= by_ctx) cuts.window += proposed - feasible;
    else if (by_out <= by_ctx) cuts.outlimit += proposed - feasible;
    else cuts.context += proposed - feasible;
}

/// The drafts to ask for the next window: up to one more than the window just verified used (at least 2), so a chained
/// drafter's long window grows a row at a time where its drafts pay.  A block drafter makes its whole block in one pass and
/// offers every draft of it; the drafts read back are as many as the session made.
int drafts_ahead(int T, int most);

/// The most rows each active slot's window may take in a batch of `cap` rows. joint[i][k] is the chance slot i's drafts
/// 0..k are all kept. With no more slots than rows, one pass serves them all: each slot takes one row, then each further
/// row goes to the slot whose next draft is likeliest kept (the earlier slot on a tie), and rows no draft wants go round
/// the slots in turn (a lookup proposal may still take them). With more slots than rows each may take the cap.
std::vector<int> batch_shares(const std::vector<std::vector<double>>& joint, int cap);

/// Drafts with stated chances in a batch round: each slot verifies its leading drafts while the chance that all of them
/// are kept stays above kConfident x the busy share of the slots (with fewer slots busy a round's tokens fall while a row
/// costs about the same), at least kSpecMin and at most kSpecMax of them (as many as it has). After ingine-batch's
/// batch_engine.cpp (Apache-2.0).
constexpr double kConfident = 0.5;
constexpr int kSpecMin = 2, kSpecMax = 4;

/// The rows of each slot's window by that rule (joint[i][k]: the chance slot i's drafts 0..k are all kept; `slots` the
/// batch slots there are), within `cap`: past it the least likely drafts beyond each slot's first kSpecMin come off first,
/// then a row at a time from the slot with most, the later slot on a tie, down to one each. With more slots than rows
/// each may take the cap.
inline std::vector<int> batch_confident_shares(const std::vector<std::vector<double>>& joint, int slots, int cap,
                                               int active_slots = 0, DraftCuts* cuts = nullptr) {
    const size_t n = joint.size();
    if (n == 0) return {};
    if ((int) n > cap) return std::vector<int>(n, cap);
    const size_t busy = active_slots > 0 ? std::max<size_t>(n, (size_t) active_slots) : n;
    const double theta = std::max(0.05, kConfident * (double) busy / (double) std::max<size_t>(busy, (size_t) slots));
    std::vector<int> rows(n, 1);
    int total = 0;
    for (size_t i = 0; i < n; ++i) {
        int k = 0;
        while (k < kSpecMax && k < (int) joint[i].size() && (joint[i][(size_t) k] > theta || k < kSpecMin)) ++k;
        if (cuts && k >= kSpecMin && k < kSpecMax && k < (int) joint[i].size() && joint[i][(size_t) k] <= theta)
            cuts->confidence += std::min(kSpecMax, (int) joint[i].size()) - k;
        rows[i] = 1 + k;
        total += rows[i];
    }
    while (total > cap) {   // the least likely draft past the first kSpecMin of its slot, the later slot on a tie
        size_t worst = n;
        for (size_t i = 0; i < n; ++i)
            if (rows[i] - 1 > kSpecMin && (worst == n || joint[i][(size_t) rows[i] - 2] <= joint[worst][(size_t) rows[worst] - 2])) worst = i;
        if (worst == n) break;
        --rows[worst];
        --total;
        if (cuts) cuts->budget += 1;
    }
    while (total > cap) {
        size_t most = 0;
        for (size_t i = 1; i < n; ++i)
            if (rows[i] >= rows[most]) most = i;
        --rows[most];
        --total;
        if (cuts) cuts->fairness += 1;
    }
    return rows;
}

/// The slot whose first draft is likeliest kept and at or above `bar`, or -1 when none reaches it. `chance[i]` is the
/// chance slot i's first draft is kept (the drafter's stated chance for draft 0, calibrated by the policy).
inline int hottest_confident_slot(const std::vector<double>& chance, double bar) {
    int best = -1;
    for (size_t i = 0; i < chance.size(); ++i)
        if (chance[i] >= bar && (best < 0 || chance[i] > chance[(size_t) best])) best = (int) i;
    return best;
}

/// The rows of a batch round for drafters that set their own windows' length (no chances to weigh): from the rows each window would take
/// alone (`want`, at least 1 each). With no more slots than rows one pass serves them all: windows that fit together keep their rows, else the
/// rows are shared max-min fairly (the windows wanting least are served in full, the others split what is left evenly, a
/// remainder row going to the window wanting less, then the earlier slot), so no slot is held to one row while another
/// takes the pass. With more slots than rows each may take the cap.
inline std::vector<int> batch_fair_shares(const std::vector<int>& want, int cap, DraftCuts* cuts = nullptr) {
    const size_t n = want.size();
    if (n == 0) return {};
    if ((int) n > cap) return std::vector<int>(n, cap);
    std::vector<size_t> ord(n);
    for (size_t i = 0; i < n; ++i) ord[i] = i;
    std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return want[a] < want[b]; });
    std::vector<int> rows(n, 1);
    int left = cap;
    for (size_t k = 0; k < n; ++k) {
        const int rest = (int) (n - k);
        const int share = std::max(1, (left + rest - 1) / rest);
        rows[ord[k]] = std::max(1, std::min(want[ord[k]], share));
        left -= rows[ord[k]];
    }
    if (cuts) {
        int64_t wanted = 0, given = 0;
        for (size_t i = 0; i < n; ++i) {
            wanted += want[i];
            given += rows[i];
        }
        cuts->fairness += wanted - given;
    }
    return rows;
}

/// The rows each slot's whole draft window may take in a round of `cap` rows over `slots` slots (full draft windows): an
/// even split, and when that leaves every slot a draft (two rows or more), one row more, the windows then fitted to the
/// round by batch_fair_shares. A split of one row a slot stays one row: a round where only some slots draft pays the
/// drafting slots' wider window for a few slots' drafts.
int full_window_rows(int cap, int slots);

/// Always take the first three drafts if present. Only the fourth decision uses chance[3]:
/// a low chance later in the block must not remove an earlier sampled draft.
inline int packed_neural_rows(const float* chance, int n, int limit) {
    const bool extend = n >= 4 && chance[0] * chance[1] * chance[2] * chance[3] > 0.4f;
    return std::min(n + 1, extend ? limit : std::min(4, limit));
}

/// Cuts every group that holds windows of the base model and windows with an adapter in two: a window's graph is one or the
/// other. Different adapters share a window.
void part_adapted_groups(std::vector<std::vector<size_t>>& groups, const std::vector<bool>& adapted);

/// The row cap of one job of a split pipeline's continuation (`job_slots` of `total_slots` in flight). A full draft model
/// gives its job the whole batch: its windows are split over the job's own slots (pipeline_share_slots), not over the
/// round's. Other models share the batch's rows over the round's slots.
int pipeline_job_cap(int batch_rows, int job_slots, int total_slots, bool full_draft);

/// The slots that share a job's rows (full_window_rows, and the drafts a job's slots may take): its own slots for a full
/// draft model, else all the round's slots.
int pipeline_share_slots(int job_slots, int total_slots, bool full_draft);

/// The row budget and share slot count of one continuation microbatch (`job_slots` of `total_slots` in flight) under a
/// per-window `batch_cap` and round budget `round_cap` (= max(batch_cap, round_rows(total_slots))).
struct PipelineJobBudget {
    int micro_cap = 0;
    int share_slots = 0;
};

PipelineJobBudget pipeline_continuation_budget(int batch_cap, int round_cap, int job_slots, int total_slots, bool full_draft);

/// Fair row shares for a full_draft_windows plan whose budget `cap` is already scoped to `rows` (a full round or one
/// continuation microbatch), without scaling `cap` by `rows.size() / total_slots` a second time.
std::vector<int> full_draft_window_shares(const std::vector<int>& rows, int cap);

/// The windows of `rows` packed into groups of at most `cap` rows and at most `max_segs` segments, first fit in slot
/// order: each group starts at the first window not yet taken and takes every later one that still fits. Any window
/// larger than `cap` runs alone in its own group rather than being dropped.
std::vector<std::vector<size_t>> batch_groups(const std::vector<int>& rows, int cap,
                                              size_t max_segs = basalt::kernels::kWindowSegsMax);

/// How a round's windows are cut into groups, by what the rounds measured: a model's cost a row is not smooth in the group's
/// rows (a device-planned tail that holds a few rows, an attention tile, a kernel that runs a wide window in tiles), and the
/// engine does not know where it bends. For each class of a round's total rows (see klass) every number
/// of near-equal groups (1..4) keeps a running mean of the rows a millisecond of the round's windows took; a round takes the
/// number that has run fastest (a split only when it beats one group by kClear), a number never run is tried now and then, and every 24th round of the class tries the next number
/// so the means follow the state (the experts' placement, the slots' lengths) the measurements were made in. A retry that leaves
/// the number it tried clearly behind (kClear) waits twice as long before the class's next one, up to kBackoffMax times; a retry
/// that does not starts the wait over. A model whose wide window is cheapest a row keeps one group; a model whose narrow groups
/// are cheaper splits.
class GroupPolicy {
public:
    static constexpr int kClasses = 15, kArms = 4;
    GroupPolicy();
    /// The row-count class of a round: 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 224, 256 rows and more (a run's ramp,
    /// its slots joining, passes through the classes its steady rounds do not share).
    static int klass(int rows);
    /// The groups of `rows` (one per slot window) under `cap` rows and `max_segs` segments a group.
    std::vector<std::vector<size_t>> groups(const std::vector<int>& rows, int cap, size_t max_segs);
    /// The round's windows (all its groups) took `ms` for `rows` rows in all.
    void observe_round(int rows, double ms);
    /// The rounds cut into 1..4 groups since the last call, and the rows a ms (x100) of each measured number of groups for the
    /// classes seen; empty before any round.
    std::string describe();
private:
    static constexpr double kRate = 0.15, kClear = 0.05;
    static constexpr int kMinSamples = 3, kProbeRounds = 2;
    static constexpr int64_t kRefreshEvery = 24, kBackoffMax = 16;
    double value_[kClasses][kArms + 1] = {};
    int n_[kClasses][kArms + 1] = {};
    int64_t round_ = 0;
    int64_t rounds_[kClasses] = {};   ///< the class's rounds, its next retry and the wait before the one after
    int64_t due_[kClasses], wait_[kClasses];
    int probe_[kClasses] = {};   ///< the class's last retried number
    int64_t seen_[kClasses][kArms + 1] = {};   ///< the class's round of each number's last measurement
    int probe_left_ = 0, probe_key_ = 0, probe_k_ = 1, probe_seen_ = 0;   ///< a probe of an old mean in progress
    bool probe_stale_ = false;
    int64_t taken_[kArms + 1] = {};
    int last_key_ = 0, last_arms_ = 0, last_best_ = 1;
    bool last_retry_ = false;
};

/// Two ways to run a round, chosen by what the rounds measured: for each class of running slots (as GroupPolicy's classes) the
/// rounds keep a running mean of the tokens a millisecond of the whole round gave each way (arm 0 and arm 1). An arm holds for
/// a run of kRun rounds, whose first is not counted (its windows verify the drafts the round before made, or made none); each
/// arm is measured kMinSamples times, arm 0 first, then the faster one runs and every kRefreshRuns-th run of the class tries the
/// other, so the means follow the state; as GroupPolicy's retries, one that leaves the other arm clearly behind doubles the
/// wait before the next, up to kBackoffMax times. A lone slot always takes arm 0.
class RoundArms {
public:
    static constexpr int kRun = 4, kMinSamples = 2, kRefreshRuns = 32, kBackoffMax = 8;
    RoundArms();
    /// Whether this round of `slots` running slots takes arm 0.
    bool first(int slots);
    /// The round gave `tokens` tokens in `ms`.
    void observe(int tokens, double ms);
    /// The tokens a ms (x1) of arm 0 and arm 1 for the classes measured; empty before any.
    std::string describe() const;
private:
    static constexpr double kRate = 0.15, kClear = 0.05;
    void finish_retry();
    int pick(int key);
    double value_[GroupPolicy::kClasses][2] = {};
    int n_[GroupPolicy::kClasses][2] = {};
    int key_ = -1, arm_ = 0, run_ = 0;
    int64_t runs_[GroupPolicy::kClasses] = {};   ///< the class's runs, its next retry and the wait before the one after
    int64_t due_[GroupPolicy::kClasses], wait_[GroupPolicy::kClasses];
    bool retry_ = false;
};

/// Whether a round's slots draft (arm 0) or run one row a slot (arm 1): a draft row's cost against what it returns depends on
/// the model's window (a row of the same sequence, an expert tail that plans a wider window another way) and on its drafter
/// (one pass for every slot or one slot at a time).  A lone slot always drafts (the solo loop's rule).
class SpecPolicy : public RoundArms {
public:
    bool draft(int slots) { return first(slots); }
};

/// How many draft rows a batch round takes (for full_draft_windows or measured MoE models), from a calibrated cost of a
/// window of R rows: t(R) = a + b R + c U(R), U(R) = E (1 - (1 - k / E)^R) the experts R rows of different sequences
/// route to (E experts, k a row). Past a few slots U saturates, so a draft row costs little more than its dense share
/// and the round keeps drafting. a, b, c are fitted (non-negative, relative error) over the windows measured, older ones
/// fading; the drafter's pass is a measured constant a round. Until the fit holds, rounds take full windows, every fourth
/// one a random share so the fit sees several widths at each concurrency.
/// Adapted from NInfer (Apache-2.0), src/models/common/speculative/cost_model.cpp and controller.cpp.
// Keep cost fits independent across occupancy changes.
inline int draft_cost_bin(int active, int64_t mean_history = 0) {
    const int depth = mean_history < 32768 ? 0 : mean_history < 131072 ? 1 : 2;
    return 3 * depth + (active <= 2 ? 0 : active <= 4 ? 1 : 2);
}

// A one-row trim may avoid a new graph shape. Never pad or take a mandatory
// anchor away. Prefer a familiar width only within 0.5% of predicted throughput.
inline bool reuse_window_width(int rows, int familiar, double smaller, double best) {
    return rows > 1 && familiar == rows - 1 && smaller >= best * 0.995;
}

class DraftCost {
public:
    void set_experts(int n_expert, int k);
    double uniq(int rows) const;
    /// A window of `rows` rows took `ms`.
    void observe(int rows, double ms) {
        if (rows < 1 || !(ms >= 1e-3) || !std::isfinite(ms)) return;
        last_rows_ = rows;
        // relative rows (features / ms against 1): every window weighs the same whatever its cost
        const double f[3] = {1.0 / ms, (double) rows / ms, uniq(rows) / ms};
        if (!std::isfinite(f[0] * f[0]) || !std::isfinite(f[1] * f[1]) || !std::isfinite(f[2] * f[2])) return;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) m_[i][j] = kKeep * m_[i][j] + f[i] * f[j];
            v_[i] = kKeep * v_[i] + f[i];
        }
        w_ = kKeep * w_ + 1.0;
        ++n_;
        fit_dirty_ = true;   // the fit is only read by shares/predict/ready/describe, at most once per round: defer it
    }
    /// The drafter's pass of a round took `ms`.
    void observe_draft(double ms) {
        if (ms <= 0.0) return;
        draft_ms_ = nd_ == 0 ? ms : draft_ms_ + 0.1 * (ms - draft_ms_);
        ++nd_;
    }
    bool ready() const { ensure_fit(); return ok_; }
    double predict(int rows) const {
        ensure_fit();
        return std::max(1e-3, p_[0] + p_[1] * rows + p_[2] * uniq(rows));
    }
    /// Every slot's rows (one at least, `most` at most) from each slot's chances that its drafts 1.. are all accepted
    /// (joint[i][j], falling in j): the drafts taken in order of their chance while the expected tokens a ms grow.
    /// When `trim_rows` is given (window_rows_class), only executable widths that will not be silently trimmed are scored.
    /// rounds_: the calls so far, for the exploration rounds before the fit holds.
    /// When `causal` is true (any slot in the round is sampled), stops at the first marginal row that fails the
    /// trim or does not improve tokens per ms, so later drafts never rescue earlier ones.
    std::vector<int> shares(const std::vector<std::vector<double>>& joint, int most, int cap, double price = 1.0, bool reuse = false,
                            DraftCuts* cuts = nullptr, const std::function<int(int)>& trim_rows = {}, bool causal = false) {
        const int n = (int) joint.size();
        if (n == 0) return {};
        ensure_fit();
        std::vector<int> out((size_t) n, 1);
        ++rounds_;
        std::vector<std::pair<double, int>> marg;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < (int) joint[(size_t) i].size() && j + 1 < most; ++j) {
                const double v = joint[(size_t) i][(size_t) j];
                if (std::isfinite(v) && v > 0.0) marg.push_back({v, i});
            }
        std::stable_sort(marg.begin(), marg.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
        const int room = std::max(0, std::min((int) marg.size(), cap - n));
        const auto exec_ok = [&](int total) {
            return !trim_rows || std::max(n, std::min(total, trim_rows(total))) == total;
        };
        int take = room;
        int reuse_cut = 0;
        if (!ok_) {
            if (rounds_ % 4 == 0 && room > 0) take = (int) (rng() % (uint32_t) (room + 1));
            if (trim_rows && !exec_ok(n + take)) {
                int best_c = 0, best_d = (std::numeric_limits<int>::max)();
                for (int cand = 0; cand <= room; ++cand) {
                    if (!exec_ok(n + cand)) continue;
                    const int d = std::abs(cand - take);
                    if (d < best_d) { best_d = d; best_c = cand; }
                }
                take = best_c;
            }
        } else {
            // Charge the mandatory anchors in full. Only the incremental cost of
            // optional rows is scaled, leaving the measured fit unbiased.
            const double base = predict(n);
            double tok = n, best = n / (base + draft_ms_);
            double previous = best, smaller = 0;
            take = 0;
            for (int m = 1; m <= room; ++m) {
                tok += marg[(size_t) m - 1].first;
                if (!exec_ok(n + m)) {
                    if (causal) break;
                    continue;
                }
                const double cost = predict(n + m);
                const double priced = price == 1.0 ? cost : base + price * (cost - base);
                const double v = tok / (priced + draft_ms_);
                if (v > best) {
                    smaller = previous;
                    best = v;
                    take = m;
                } else if (causal) {
                    break;
                }
                previous = v;
            }
            if (reuse && take > 0 && reuse_window_width(n + take, last_rows_, smaller, best)) {
                --take;
                reuse_cut = 1;
            }
        }
        // The rows shares drops, split by the term that dropped them: marginals past the round's cap, the reuse width
        // trim, and the marginals below the pay point. They are disjoint and sum to marg.size() - take.
        if (cuts) {
            cuts->budget += (int) marg.size() - room + reuse_cut;
            cuts->confidence += room - take - reuse_cut;
        }
        for (int m = 0; m < take; ++m) ++out[(size_t) marg[(size_t) m].second];
        return out;
    }
    std::string describe() const {
        ensure_fit();
        char b[160];
        std::snprintf(b, sizeof b, "t(R) = %.3f + %.4f R + %.4f U(R) ms, drafter %.3f ms (%s, %lld windows)", p_[0], p_[1], p_[2],
                      draft_ms_, ok_ ? "fitted" : "calibrating", (long long) n_);
        return b;
    }
private:
    static constexpr double kKeep = 0.995;   // an old window's weight fades by this a window
    uint32_t rng() { return seed_ = seed_ * 1664525u + 1013904223u; }
    // Non-negative least squares by coordinate descent on the columns scaled to unit RMS, a small ridge on the scaled
    // coefficients (NInfer's SpeculativeCostModel::fit)
    void fit() const {
        if (n_ < kMinWindows || w_ <= 0.0) return;
        double norm[3], g[3][3], r[3], x[3] = {0.0, 0.0, 0.0};
        for (int i = 0; i < 3; ++i) norm[i] = std::sqrt(m_[i][i] / w_);
        for (int i = 0; i < 3; ++i) {
            r[i] = norm[i] > 0.0 ? v_[i] / norm[i] : 0.0;
            for (int j = 0; j < 3; ++j) g[i][j] = norm[i] > 0.0 && norm[j] > 0.0 ? m_[i][j] / (norm[i] * norm[j]) : 0.0;
        }
        for (int sweep = 0; sweep < 400; ++sweep) {
            double change = 0.0;
            for (int j = 0; j < 3; ++j) {
                if (norm[j] <= 0.0) continue;
                double off = 0.0;
                for (int k = 0; k < 3; ++k)
                    if (k != j) off += g[j][k] * x[k];
                const double ridge = j == 0 ? 1e-6 : 0.015;
                const double nx = std::max(0.0, (r[j] - off) / (g[j][j] + ridge));
                change = std::max(change, std::fabs(nx - x[j]));
                x[j] = nx;
            }
            if (change <= 1e-10) break;
        }
        double p[3];
        for (int i = 0; i < 3; ++i) p[i] = norm[i] > 0.0 ? x[i] / norm[i] : 0.0;
        if (!(p[0] + p[1] + p[2] * uniq(1) > 0.0)) return;
        for (int i = 0; i < 3; ++i) p_[i] = p[i];
        ok_ = true;
    }
    void ensure_fit() const {
        if (fit_dirty_) {
            fit_dirty_ = false;
            fit();
        }
    }
    static constexpr int64_t kMinWindows = 24;
    int e_ = 0, k_ = 0, last_rows_ = 0;
    double m_[3][3] = {}, v_[3] = {}, w_ = 0.0;
    mutable double p_[3] = {};
    double draft_ms_ = 0.0;
    int64_t n_ = 0, nd_ = 0, rounds_ = 0;
    mutable bool ok_ = false;
    mutable bool fit_dirty_ = false;
    uint32_t seed_ = 12345u;
};

/// Whether a round runs every ready slot (arm 0) or one of them while the others wait (arm 1): on a model whose rows of
/// different sequences share little (each conversation routes its own experts) a lone slot's window with its full drafts
/// can give more tokens a ms than a batch of all, so a batched round is never slower than serving its slots in turn.
/// Splits `rows` (with >= 2 windows) into two row-balanced microbatches of at most `cap` rows and `max_segs` segments
/// each for 2-card split pipelining, keeping slot order inside each microbatch. Falls back to `batch_groups` when
/// fewer than 2 windows exist or the windows do not fit into two groups.
std::vector<std::vector<size_t>> split_pipeline_groups(const std::vector<int>& rows, int cap,
                                                       size_t max_segs = basalt::kernels::kWindowSegsMax);

/// Disjoint pairs retain both leaders and every window width. A slot can move by at most one group.
inline void group_local(std::vector<std::vector<size_t>>& groups,
                        const std::vector<int>& rows,
                        const std::vector<int64_t>& history) {
    for (size_t g = 0; g + 1 < groups.size(); g += 2) {
        auto& a = groups[g];
        auto& b = groups[g + 1];
        std::vector<bool> swapped(rows.size(), false);
        for (size_t i = 1; i < a.size(); ++i) {
            for (size_t j = 1; j < b.size(); ++j) {
                if (rows[a[i]] == rows[b[j]] && !swapped[a[i]] && !swapped[b[j]]) {
                    const int64_t d1 = std::abs(history[a[0]] - history[b[j]]);
                    const int64_t d2 = std::abs(history[b[0]] - history[a[i]]);
                    const int64_t d3 = std::abs(history[a[0]] - history[a[i]]);
                    const int64_t d4 = std::abs(history[b[0]] - history[b[j]]);
                    if (d1 + d2 < d3 + d4) {
                        std::swap(a[i], b[j]);
                        swapped[a[i]] = true;
                        swapped[b[j]] = true;
                        break;
                    }
                }
            }
        }
    }
}

}  // namespace basalt::program::serve
