#include "common.hpp"
#include "peer_coverage.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/kernels/pdl.hpp"
#include <algorithm>
#include <cmath>
#include <string>

namespace basalt::core {
using namespace verify_detail;

// Choose the next graph. The zero-doorbell graph applies only while every expert of [lb_, le_) is in VRAM
// now (the host table is the one the device copy was uploaded from).  A stage with a device-planned tail changes its
// commit's form with its graphs, so the last commit is settled in the old form first.
bool Verifier::refresh_ar(std::string& err) {
    if (tp_sync_ != nullptr) return true;
    if (peer_only_tail_) {
        const bool was_off = ar_off_;
        if (!refresh_peer_tail(hits_.h_res, peer_->residency(), (size_t) g_->n_layers * g_->n_expert, ar_off_,
                               [&] { return settle_commit(err); })) return false;
        if (was_off == ar_off_) return true;
        basalt::log::info("basalt verify", "peer coverage: %s",
                          ar_off_ ? "a GPU copy is missing, plan on the host" : "both cards cover every expert, plan on the device");
        return true;
    }
    if (!all_resident_ || ar_forced_ || hits_.h_res == nullptr || g_ == nullptr) return true;
    const int64_t ne = g_->n_expert;
    const int32_t* r = hits_.h_res + lb_ * ne;
    const int64_t n = (le_ < 0 ? g_->n_layers : le_) * ne - lb_ * ne;
    int32_t lo = 0;
    for (int64_t i = 0; i < n; ++i) lo = std::min(lo, r[i]);
    const bool off = lo < 0;
    if (off == ar_off_) return true;
    if (dm_ != nullptr && !settle_commit(err)) return false;
    ar_off_ = off;
    basalt::log::info("basalt verify", "layers [%lld, %lld) %s", (long long) lb_,
                 (long long) (le_ < 0 ? g_->n_layers : le_),
                 !off ? "are 100% VRAM resident again: the zero-doorbell graph"
                 : dm_ != nullptr ? "have experts out of VRAM: the doorbell graph runs the windows, its MoE tail planned on the device"
                                  : "have experts out of VRAM: the doorbell graph runs the windows, its experts planned on the host");
    return true;
}

// --exp ple_dev, decided before the first graph that reads PLE rows: they gather on the device or copy the host's
void Verifier::pick_ple_dev() {
    if (ple_dev_tried_ || ss_ == nullptr || !ss_->ple.ready() || !ple_stage()) return;
    ple_dev_tried_ = true;
    if (basalt::core::exp_flag("ple_dev", 0) == 0) return;
    std::string why;
    ple_dev_ = basalt::kernels::ple_dev_get(*ss_->ple.table, ss_->ple.consts, why);
    if (ple_dev_ == nullptr) basalt::log::warn("basalt ple", "device gather off: %s", why.c_str());
}

bool Verifier::capture(int T, std::string& err) {
    const OnDevice on_device(device_);
    pick_ple_dev();
    cudaGraphExec_t& exec_t = ar_off_ ? exec_nr_[T] : exec_[T];
    bool& stale_t = ar_off_ ? stale_nr_[T] : stale_[T];
    if (exec_t != nullptr && !stale_t) return true;
    const bool pdl_try = basalt::kernels::pdl_requested() && !pdl_off_;
    // a window that does not capture or instantiate with programmatic dependent launch is captured again without it
    auto retry_plain = [&](const std::string& why) {
        basalt::log::warn("basalt verify", "the %d-token window failed with programmatic dependent launch (%s): capturing it without", T,
                     why.c_str());
        (void) cudaGetLastError();
        pdl_off_ = true;
        if (exec_t != nullptr) cudaGraphExecDestroy(exec_t);
        exec_t = nullptr;
        stale_t = false;
        return capture(T, err);
    };
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin capture failed";
        return false;
    }
    prio_begin(cs_);
    std::string rerr;
    pdl_rec_ = pdl_try;
    basalt::kernels::pdl_count() = 0;
    const bool ok = record_window(T, cs_, rerr);
    pdl_rec_ = false;
    const long pdl_n = basalt::kernels::pdl_count();
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        if (pdl_try) return retry_plain(rerr);
        err = rerr;
        return false;
    }
    if (ce != cudaSuccess) {
        if (pdl_try) return retry_plain(cudaGetErrorString(ce));
        err = std::string("verify: end capture: ") + cudaGetErrorString(ce);
        return false;
    }
    prio_apply();
    const bool updated = exec_t != nullptr && stale_t;
    const cudaError_t ie = place_graph(exec_t, stale_t, graph, cudaGraphInstantiateFlagUseNodePriority) ? cudaSuccess : cudaGetLastError();
    cudaGraphDestroy(graph);
    if (ie != cudaSuccess) {
        if (pdl_try) return retry_plain(cudaGetErrorString(ie));
        err = std::string("verify: instantiate: ") + cudaGetErrorString(ie);
        return false;
    }
    const cudaError_t ue = cudaGraphUpload(exec_t, cs_);
    const cudaError_t us = cudaStreamSynchronize(cs_);
    if (updated) return true;   // (a graph pointed at another session: no new capture to report)
    if (pdl_try)
        basalt::log::info("basalt verify", "captured the %d-token window (upload %s, sync %s), %ld programmatic "
                             "dependent launches", T, cudaGetErrorString(ue), cudaGetErrorString(us), pdl_n);
    else
        basalt::log::info("basalt verify", "captured the %d-token window (upload %s, sync %s)", T,
                     cudaGetErrorString(ue), cudaGetErrorString(us));
    return true;
}

bool Verifier::place_graph(cudaGraphExec_t& ex, bool& stale, cudaGraph_t graph, unsigned long long flags) {
    if (ex != nullptr && stale) {
        stale = false;
        cudaGraphExecUpdateResultInfo info{};
        if (cudaGraphExecUpdate(ex, graph, &info) == cudaSuccess) return true;
        (void) cudaGetLastError();   // not the same work (the driver says why in info): a new instance
        cudaGraphExecDestroy(ex);
        ex = nullptr;
    }
    stale = false;
    if (ex != nullptr) return true;
    return cudaGraphInstantiateWithFlags(&ex, graph, flags) == cudaSuccess;
}

// --exp graph_prio_raise: GDN/QSA decode nodes at the greatest priority (NOTES-graph-prio.md's asked half).  The
// gate is read once per capture; off adds no call and leaves the graph untouched (bit-exact).  On, the capturing
// stream's graph is queried during the recording (PrioScope, record_layer.cpp) so the GDN/QSA scopes' kernel nodes
// are known without a recording topology change; prio_apply sets each to the device's greatest priority after
// capture and before instantiate, where cudaGraphInstantiateFlagUseNodePriority (already passed at both sites)
// honours it.  Scheduling only: the computation is the graph's, bit for bit.
void Verifier::prio_begin(cudaStream_t cs) {
    cap_graph_ = nullptr;
    cap_seen_.clear();
    cap_raise_.clear();
    cap_prio_ = basalt::core::exp_flag("graph_prio_raise", 0) != 0;
    if (!cap_prio_) return;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamGetCaptureInfo(cs, &st, nullptr, &cap_graph_) != cudaSuccess || cap_graph_ == nullptr) {
        (void) cudaGetLastError();
        cap_prio_ = false;
        basalt::log::warn("basalt verify",
                     "graph_prio_raise: the capturing stream's graph could not be queried: the window keeps its node priorities");
    }
}

// The nodes that exist now, accounted for: a scope's entry marks them so its exit raises only its own.
void Verifier::prio_mark() {
    if (!cap_prio_) return;
    size_t n = 0;
    if (cudaGraphGetNodes(cap_graph_, nullptr, &n) != cudaSuccess) { (void) cudaGetLastError(); cap_prio_ = false; return; }
    std::vector<cudaGraphNode_t> nodes(n);
    if (n != 0 && cudaGraphGetNodes(cap_graph_, nodes.data(), &n) != cudaSuccess) {
        (void) cudaGetLastError();
        cap_prio_ = false;
        return;
    }
    for (cudaGraphNode_t nd : nodes) cap_seen_.insert(nd);
}

// The scope's new kernel nodes, collected for prio_apply.
void Verifier::prio_raise_new() {
    if (!cap_prio_) return;
    size_t n = 0;
    if (cudaGraphGetNodes(cap_graph_, nullptr, &n) != cudaSuccess) { (void) cudaGetLastError(); cap_prio_ = false; return; }
    std::vector<cudaGraphNode_t> nodes(n);
    if (n != 0 && cudaGraphGetNodes(cap_graph_, nodes.data(), &n) != cudaSuccess) {
        (void) cudaGetLastError();
        cap_prio_ = false;
        return;
    }
    for (cudaGraphNode_t nd : nodes) {
        if (!cap_seen_.insert(nd).second) continue;
        cudaGraphNodeType ty = cudaGraphNodeTypeEmpty;
        if (cudaGraphNodeGetType(nd, &ty) == cudaSuccess && ty == cudaGraphNodeTypeKernel) cap_raise_.push_back(nd);
    }
}

void Verifier::prio_apply() {
    if (!cap_prio_) return;
    cap_prio_ = false;
    if (cap_raise_.empty()) return;
    int least = 0, greatest = 0;
    const bool ranged = cudaDeviceGetStreamPriorityRange(&least, &greatest) == cudaSuccess;
    cudaLaunchAttributeValue v{};
    v.priority = ranged ? greatest : 0;
    size_t raised = 0;
    for (cudaGraphNode_t nd : cap_raise_) {
        if (cudaGraphKernelNodeSetAttribute(nd, cudaLaunchAttributePriority, &v) != cudaSuccess) {
            (void) cudaGetLastError();
            break;
        }
        ++raised;
    }
    cap_raise_.clear();
    cap_seen_.clear();
    cap_graph_ = nullptr;
    if (raised != 0)
        basalt::log::info("basalt verify", "graph_prio_raise: %zu GDN/QSA kernel nodes at stream priority %d", raised,
                     v.priority);
}

}  // namespace basalt::core
