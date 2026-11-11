// src/kernels/cpu/pool_tune.cpp - the CPU expert pool's worker tuning and idle batches.  Read pool.hpp first; it explains the protocol.
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/log.hpp"

#include <algorithm>

namespace basalt::kernels::cpu {

int ExpertPool::set_active_workers(int k) {
    k = (std::min)((std::max)(k, 1), n_);
    // Between batches only: with a shared pool a batch may be in flight on the OTHER card's driver, and the workers
    // park at its end - the gate is the wait for that, so the count changes with everyone parked.
    batch_gate_.acquire();
    set_active_locked(k);
    batch_gate_.release();
    return k;
}

void ExpertPool::set_active_locked(int k) {
    idle_stop();
    wait_parked("before changing the active workers");
    active_.store(k, std::memory_order_release);
    active_.notify_all();
}

int ExpertPool::tune_count(int run, int low, int high) {
    const int b = run / kTuneRuns - 1;   // -1: the warm-up block
    if (b < 0) return high;
    if (b >= kTuneBlocks) return 0;
    return ((b + 1) >> 1) & 1 ? high : low;   // low, high, high, low, low, ...
}

int ExpertPool::tune_pick(int low, int high, double low_time, double high_time) {
    return low_time <= high_time * (1.0 + kTuneMargin) ? low : high;
}

void ExpertPool::tune_step(double ms, double bytes) {
    const int k = tune_count(tune_run_, tune_low_, n_);
    if (tune_run_ >= kTuneRuns) {
        tune_ms_[k == n_] += ms;
        tune_bytes_[k == n_] += bytes;
    }
    const int next = tune_count(++tune_run_, tune_low_, n_);
    if (next == 0) {
        const double t_low = tune_ms_[0] / tune_bytes_[0], t_high = tune_ms_[1] / tune_bytes_[1];
        const int pick = tune_pick(tune_low_, n_, t_low, t_high);
        basalt::log::info("basalt", "expert pool: %d active workers (measured %d: %.3f ms/GB, %d: %.3f ms/GB)", pick,
                          tune_low_, t_low * 1e9, n_, t_high * 1e9);
        tune_low_ = 0;
        if (pick != k) set_active_locked(pick);
    } else if (next != k) {
        set_active_locked(next);
    }
}

void ExpertPool::idle_start(IdleFn fn, void* ctx, int jobs) {
    if (n_ == 1 || fn == nullptr) return;
    // The gate, because `mode_` is plain and a worker reads it after claiming: a native batch's producer holds the
    // gate until its last job is done, so with the gate taken here the `mode_ = 7` write below can never race a
    // worker's successful claim of a NATIVE index (which would then be dispatched through idle_fn_ as a worker
    // index).  The previous batch's claims are dead when the gate is taken - its finish waited `done == n` before
    // releasing - and `idle_stop` below kills a live idle batch the same way before the write.
    batch_gate_.acquire();
    idle_stop();
    idle_fn_ = fn;
    idle_ctx_ = ctx;
    idle_halt_.store(false, std::memory_order_relaxed);
    mode_ = 7;
    njobs_ = jobs > 0 ? jobs : active_.load(std::memory_order_relaxed);
    begin_batch(njobs_);   // the host does not drain it
    idle_live_ = true;
    batch_gate_.release();
}

void ExpertPool::idle_stop() {
    if (!idle_live_) return;
    idle_halt_.store(true, std::memory_order_release);
    // no job of the idle batch can be claimed from here on (a late worker's claim fails), and the claimed ones end
    // before the next batch resets `done`
    uint64_t h = head_.load(std::memory_order_acquire);
    uint32_t claimed = 0;
    for (;;) {
        const uint32_t n = (uint32_t) (h >> 16) & 0xffffu, i = (uint32_t) h & 0xffffu;
        claimed = i < n ? i : n;
        if (i >= n || head_.compare_exchange_weak(h, (h & ~(uint64_t) 0xffffu) | n, std::memory_order_acq_rel,
                                                  std::memory_order_acquire))
            break;
    }
    njobs_ = (int) claimed;
    wait_done((int) claimed);
    idle_live_ = false;
    mode_ = 0;
}
}
