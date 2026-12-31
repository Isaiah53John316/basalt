// src/program/serve/batch_plan.cpp - which slots decode together and how many drafts each gets (batch_plan.hpp).
#include "batch_plan.hpp"

namespace basalt::program::serve {

int drafts_ahead(int T, int most) {
    if (most <= 1) return 0;
    return std::clamp(std::max(T, 2), 1, most - 1);
}

std::vector<int> batch_shares(const std::vector<std::vector<double>>& joint, int cap) {
    const size_t n = joint.size();
    if (n == 0) return {};
    if ((int) n > cap) return std::vector<int>(n, cap);
    std::vector<int> rows(n, 1);
    int left = cap - (int) n;
    for (; left > 0; --left) {
        size_t best = n;
        for (size_t i = 0; i < n; ++i) {
            const size_t k = (size_t) rows[i] - 1;   // the draft its next row would verify
            if (k < joint[i].size() && joint[i][k] > 0 && (best == n || joint[i][k] > joint[best][(size_t) rows[best] - 1])) best = i;
        }
        if (best == n) break;
        ++rows[best];
    }
    for (size_t i = 0; left > 0; i = (i + 1) % n, --left) ++rows[i];
    return rows;
}

int full_window_rows(int cap, int slots) {
    const int n = std::max(1, slots), even = std::max(1, cap / n);
    return even >= 2 && cap % n != 0 ? even + 1 : even;
}

void part_adapted_groups(std::vector<std::vector<size_t>>& groups, const std::vector<bool>& adapted) {
    for (size_t k = 0; k < groups.size(); ++k) {
        std::vector<size_t> base, rest;
        for (const size_t i : groups[k]) (adapted[i] ? rest : base).push_back(i);
        if (base.empty() || rest.empty()) continue;
        groups[k] = std::move(base);
        groups.insert(groups.begin() + (std::ptrdiff_t) ++k, std::move(rest));
    }
}

int pipeline_job_cap(int batch_rows, int job_slots, int total_slots, bool full_draft) {
    if (full_draft) return batch_rows;
    return std::max(job_slots, (batch_rows * job_slots + total_slots - 1) / total_slots);
}

int pipeline_share_slots(int job_slots, int total_slots, bool full_draft) {
    return full_draft ? job_slots : total_slots;
}

PipelineJobBudget pipeline_continuation_budget(int batch_cap, int round_cap, int job_slots, int total_slots, bool full_draft) {
    const int micro_cap = std::min(batch_cap, pipeline_job_cap(round_cap, job_slots, total_slots, full_draft));
    const int share = round_cap >= 2 * batch_cap ? job_slots : pipeline_share_slots(job_slots, total_slots, full_draft);
    return {micro_cap, share};
}

std::vector<int> full_draft_window_shares(const std::vector<int>& rows, int cap) {
    return batch_fair_shares(rows, std::max((int) rows.size(), cap));
}

std::vector<std::vector<size_t>> batch_groups(const std::vector<int>& rows, int cap,
                                              size_t max_segs) {
    std::vector<std::vector<size_t>> out;
    const size_t seg_cap = std::max<size_t>(1, max_segs);
    std::vector<bool> taken(rows.size(), false);
    for (size_t first = 0; first < rows.size(); ++first) {
        if (taken[first]) continue;
        std::vector<size_t> group;
        if (rows[first] > cap) {
            group.push_back(first);
            taken[first] = true;
            out.push_back(std::move(group));
            continue;
        }
        int n = 0;
        for (size_t i = first; i < rows.size() && group.size() < seg_cap; ++i)
            if (!taken[i] && n + rows[i] <= cap) {
                group.push_back(i);
                taken[i] = true;
                n += rows[i];
            }
        out.push_back(std::move(group));
    }
    return out;
}

GroupPolicy::GroupPolicy() {
    for (int k = 0; k < kClasses; ++k) due_[k] = wait_[k] = kRefreshEvery;
}

int GroupPolicy::klass(int rows) {
    static constexpr int up[kClasses - 1] = {4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 224, 256};
    int k = 0;
    while (k < kClasses - 1 && rows > up[k]) ++k;
    return k;
}

std::vector<std::vector<size_t>> GroupPolicy::groups(const std::vector<int>& rows, int cap, size_t max_segs) {
    auto one = batch_groups(rows, cap, max_segs);
    ++round_;
    last_arms_ = 0;
    if (rows.size() < 2 || one.size() > 1) return one;   // a window of more rows than one group takes already splits
    int total = 0;
    for (const int r : rows) total += r;
    const int key = klass(total), kmax = (int) std::min<size_t>(rows.size(), kArms);
    int k = 1;
    // With one row per slot, rounding the per-group cap can alias two
    // probes. Four rows requested as three groups pack as 2+2, so
    // observe_round can never give the three-group arm a sample.
    const bool single_rows = std::all_of(rows.begin(), rows.end(), [](int n) { return n == 1; });
    const auto reachable = [&](int a) {
        if (a < 1 || a > kmax) return false;
        if (!single_rows) return true;
        const int per_group = (total + a - 1) / a;
        return (total + per_group - 1) / per_group == a;
    };
    const int64_t r = ++rounds_[key];
    last_retry_ = false;
    if (probe_left_ > 0 && probe_key_ == key && reachable(probe_k_)) {   // a probe of a number whose mean was old: it holds for a few rounds
        k = probe_k_;
        last_retry_ = --probe_left_ == 0;
    } else {
        probe_left_ = 0;
        probe_stale_ = false;
        if (n_[key][1] >= kMinSamples) {
            // one window unless a split measured clearly faster: every window repeats its fixed costs (the drafter's
            // screen, the plan, the commit, the launches), which a near tie leaves unmeasured
            double best = value_[key][1] * (1.0 + kClear);
            for (int a = 2; a <= kmax; ++a)
                if (reachable(a) && n_[key][a] >= 2 && value_[key][a] > best) { best = value_[key][a]; k = a; }
            int unmeasured = 0;
            for (int a = 2; a <= kmax && unmeasured == 0; ++a)
                if (reachable(a) && n_[key][a] < 2) unmeasured = a;
            if (unmeasured != 0 && round_ % 8 == 0) {
                k = unmeasured;
            } else if (r >= due_[key]) {   // the next number: its mean follows the state too
                last_best_ = k;
                // every other number in turn (the retry after the best's is not always the same one: a number the retries
                // skipped keeps a mean from a past state, a transient one included, and is never measured again)
                int a = probe_[key];
                do { a = a % kmax + 1; } while (a == k || !reachable(a));
                probe_[key] = a;
                k = a;
                last_retry_ = true;
                // a number last measured long ago is measured again over a few rounds, which replace its old mean (one
                // round at a rate of kRate would take a dozen retries, each waiting longer, to move it)
                if (rounds_[key] - seen_[key][a] > 3 * kRefreshEvery && n_[key][a] > 0) {
                    probe_stale_ = true;
                    probe_key_ = key;
                    probe_k_ = a;
                    probe_left_ = kProbeRounds - 1;
                    probe_seen_ = 0;
                    last_retry_ = probe_left_ == 0;
                }
            }
        }
    }
    auto g = k == 1 ? std::move(one) : batch_groups(rows, (total + k - 1) / k, max_segs);
    last_key_ = key;
    last_arms_ = (int) std::min<size_t>(g.size(), kArms);
    ++taken_[last_arms_];
    return g;
}

void GroupPolicy::observe_round(int rows, double ms) {
    if (last_arms_ == 0 || rows < 1 || ms <= 0.0) return;
    const double v = (double) rows / ms;
    double& val = value_[last_key_][last_arms_];
    int& n = n_[last_key_][last_arms_];
    if (probe_stale_) {
        val = ++probe_seen_ == 1 ? v : val + (v - val) / (double) probe_seen_;
        if (probe_left_ == 0) probe_stale_ = false;
    } else {
        val = n == 0 ? v : val + kRate * (v - val);
    }
    seen_[last_key_][last_arms_] = rounds_[last_key_];
    if (n < 1 << 20) ++n;
    if (last_retry_) {   // a number clearly behind the fastest waits longer for its next retry
        const double best = value_[last_key_][last_best_];
        wait_[last_key_] = best > 0.0 && val < best * (1.0 - kClear) ? std::min(2 * wait_[last_key_], kRefreshEvery * kBackoffMax)
                                                                     : kRefreshEvery;
        due_[last_key_] = rounds_[last_key_] + wait_[last_key_];
        last_retry_ = false;
    }
    last_arms_ = 0;
}

std::string GroupPolicy::describe() {
    std::string out;
    char b[96];
    for (int a = 1; a <= kArms; ++a) {
        std::snprintf(b, sizeof b, "%s%d groups x%lld", a > 1 ? ", " : "", a, (long long) taken_[a]);
        out += b;
        taken_[a] = 0;
    }
    out += "; rows a ms by round class (4,8,12,16,24,32,48,64,96,128,160,192,224,256) and groups:";
    for (int k = 0; k < kClasses; ++k) {
        bool any = false;
        for (int a = 1; a <= kArms; ++a) any = any || n_[k][a] > 0;
        if (!any) continue;
        std::snprintf(b, sizeof b, " [%d:", k);
        out += b;
        for (int a = 1; a <= kArms; ++a) {
            std::snprintf(b, sizeof b, " %.2f", n_[k][a] > 0 ? value_[k][a] : 0.0);
            out += b;
        }
        out += "]";
    }
    return out;
}

RoundArms::RoundArms() {
    for (int k = 0; k < GroupPolicy::kClasses; ++k) due_[k] = wait_[k] = kRefreshRuns;
}

bool RoundArms::first(int slots) {
    if (slots < 2) {
        finish_retry();
        key_ = -1;
        return true;
    }
    const int key = GroupPolicy::klass(slots);
    if (key != key_ || ++run_ >= kRun) {
        finish_retry();
        if (key != key_) key_ = key;
        run_ = 0;
        ++runs_[key];
        arm_ = pick(key);
    }
    return arm_ == 0;
}

void RoundArms::observe(int tokens, double ms) {
    if (key_ < 0 || run_ == 0 || tokens < 1 || ms <= 0.0) return;
    const double v = (double) tokens / ms;
    double& val = value_[key_][arm_];
    int& n = n_[key_][arm_];
    val = n == 0 ? v : val + kRate * (v - val);
    if (n < 1 << 20) ++n;
}

std::string RoundArms::describe() const {
    std::string out;
    char b[64];
    for (int k = 0; k < GroupPolicy::kClasses; ++k) {
        if (n_[k][0] + n_[k][1] == 0) continue;
        std::snprintf(b, sizeof b, " [%d: %.3f %.3f]", k, value_[k][0], value_[k][1]);
        out += b;
    }
    return out;
}

void RoundArms::finish_retry() {
    if (!retry_) return;
    if (key_ >= 0) {   // the retried arm's run ended: clearly behind, the next retry waits longer
        const double best = value_[key_][1 - arm_];
        wait_[key_] = best > 0.0 && value_[key_][arm_] < best * (1.0 - kClear) ? std::min<int64_t>(2 * wait_[key_], kRefreshRuns * kBackoffMax)
                                                                               : kRefreshRuns;
        due_[key_] = runs_[key_] + wait_[key_];
    }
    retry_ = false;
}

int RoundArms::pick(int key) {
    if (n_[key][0] < kMinSamples) return 0;
    if (n_[key][1] < kMinSamples) return 1;
    const int best = value_[key][1] > value_[key][0] ? 1 : 0;
    if (runs_[key] < due_[key]) return best;
    retry_ = true;
    return 1 - best;
}

void DraftCost::set_experts(int n_expert, int k) {
    e_ = (n_expert > 0 && k > 0) ? n_expert : 0;
    k_ = (n_expert > 0 && k > 0) ? std::min(k, n_expert) : 0;
}

double DraftCost::uniq(int rows) const {
    if (rows <= 0 || e_ <= 0 || k_ <= 0) return 0.0;
    if (k_ >= e_) return (double) e_;
    return (double) e_ * (1.0 - std::pow(1.0 - (double) k_ / (double) e_, (double) rows));
}

std::vector<std::vector<size_t>> split_pipeline_groups(const std::vector<int>& rows, int cap,
                                                       size_t max_segs) {
    if (rows.size() < 2) return batch_groups(rows, cap, max_segs);
    const size_t seg_cap = std::max<size_t>(1, max_segs);
    std::vector<size_t> ord(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) ord[i] = i;
    std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return rows[a] > rows[b]; });
    std::vector<size_t> g[2];
    int sum[2] = {0, 0};
    for (const size_t idx : ord) {
        const int r = rows[idx];
        const int first = (sum[0] <= sum[1]) ? 0 : 1;
        const int second = 1 - first;
        if (g[first].size() < seg_cap && sum[first] + r <= cap) {
            g[first].push_back(idx);
            sum[first] += r;
        } else if (g[second].size() < seg_cap && sum[second] + r <= cap) {
            g[second].push_back(idx);
            sum[second] += r;
        } else {
            return batch_groups(rows, cap, max_segs);
        }
    }
    if (g[0].empty() || g[1].empty()) return batch_groups(rows, cap, max_segs);
    std::sort(g[0].begin(), g[0].end());
    std::sort(g[1].begin(), g[1].end());
    return {std::move(g[0]), std::move(g[1])};
}

}  // namespace basalt::program::serve
