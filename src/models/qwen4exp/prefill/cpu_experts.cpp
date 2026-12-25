#include "experts.hpp"
#include "cpu_selection.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <cmath>
#include <memory>
#include <utility>
#include <vector>
#include <future>

namespace basalt::prefill {
using namespace detail;

void Prefill::Run::Chunk::Experts::Group::cpu_select() {
    if (cpu_maybe) {
        if (m.cpu_adaptive) {
            auto& b = m.balance;
            // Routing already made the previous layer visible. Never wait for a timing sample.
            if (b.pending) {
                float gpu = 0;
                if (cudaEventQuery(m.cpu_gev[1]) == cudaSuccess &&
                    cudaEventElapsedTime(&gpu, m.cpu_gev[0], m.cpu_gev[1]) == cudaSuccess &&
                    b.observe(gpu) && b.updates++ % 32 == 0)
                    basalt::log::info("basalt live", "prefill bin=%d CPU share=%.3f (CPU %.2f ms, GPU %.2f ms)",
                                      b.last, b.bins[b.last].share, b.cpu, (double) gpu);
                b.pending = false;
            }
            m.cpu_share_now = b.choose(T, m.cpu_share_initial);
        }
        // Experts outside the VRAM cache with a host copy and few rows go to the CPU, fewest rows first, up to the
        // share at which the CPU and the GPU's streaming end together.  "Outside" is the cache's own table, not
        // the residency of this read: the slots a read lends, and which lent experts keep a RAM copy, follow its
        // loan (its chunk, the K/V mode's staging), and the CPU rounds an expert differently from the GPU.
        if (m.cpu_share_now <= 0) return;
        CpuSelection<basalt::kernels::cpu::MAXT> cand(on_cpu);
        for (int32_t e = 0; e < m.g->n_expert; ++e) {
            const int32_t c = m.cnt[(size_t) e];
            if (c == 0 || (m.cache && m.cache->slot_of(l, e) >= 0) || (!on_peer.empty() && on_peer[(size_t) e]) ||
                (m.ring_peer && m.ring_peer->exclusive() && m.ring_peer->has(l, e)))
                continue;
            ++n_stream;
            int fd = -1;
            uint64_t fo = 0;
            if (c <= basalt::kernels::cpu::MAXT && (m.src->pinned(l, e) || !m.src->file_extent(l, e, fd, fo)))
                cand.add(e, c, (int) m.g->n_expert);
        }
        int selected;
        rows_cpu = cand.finish((int) std::llround(m.cpu_share_now * (double) n_stream), selected);
        n_cpu = selected;
        rows_local -= rows_cpu;
    }
}

bool Prefill::Run::Chunk::Experts::Group::cpu_start() {
    // unweighted rows land in Dm's row order, so the combine weights them like any other row
    if (rows_cpu > 0) {
        if (!m.cpu_s && cudaStreamCreateWithFlags(&m.cpu_s, cudaStreamNonBlocking) != cudaSuccess) {
            err = "prefill: cannot create the CPU experts' stream";
            return false;
        }
        if (m.cpu_gev[0] == nullptr &&
            (cudaEventCreate(&m.cpu_gev[0]) != cudaSuccess || cudaEventCreate(&m.cpu_gev[1]) != cudaSuccess)) {
            err = "prefill: cannot create the CPU experts' timing events";
            return false;
        }
        const size_t want = (size_t) rows_cpu * N;
        if (m.cpu_rows_n < want) {
            // The routing sync has already retired the previous layer's upload.
            core::progress_at("reading the prompt (batched): the CPU share's rows, page-locked at layer", l, p0);
            if (m.cpu_rows) cudaFreeHost(m.cpu_rows);
            m.cpu_rows = nullptr;
            m.cpu_rows_n = 0;
            const size_t cap = want * 2;   // headroom: few reallocations
            if (cudaHostAlloc((void**) &m.cpu_rows, cap * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                err = "prefill: cannot allocate the CPU experts' rows";
                return false;
            }
            m.cpu_rows_n = cap;
            core::progress_at("reading the prompt (batched): layer", l, p0);
        }
        const int64_t r0c = T * K - rows_cpu;
        m.cpu_inputs.group((size_t) T, src_h + r0c, (size_t) rows_cpu);
        const size_t inputs = m.cpu_inputs.tokens.size();
        const basalt::kernels::cpu::NativeFmt& cf = lay.fmt[(size_t) l];
        namespace kc = basalt::kernels::cpu;
        const bool q2 = kc::q2_native_kernels(cf.gu_type);
        if (q2 && m.cpu_actq.size() < inputs) m.cpu_actq.resize(inputs);
        const size_t act_stride = kc::native_act_stride();   // an EXL3 layer's activation is its floats
        if (!q2 && m.cpu_nact.size() < inputs * act_stride) m.cpu_nact.resize(inputs * act_stride);
        // the jobs are built here: the source's blob() is not for two threads at once
        m.cpu_jobs.clear();
        const bool per_exp = lay.has_per_expert(l);
        std::shared_ptr<std::vector<kc::NativeFmt>> per_fmts;
        if (per_exp) {
            if (!m.cpu_per_fmts) m.cpu_per_fmts = std::make_shared<std::vector<kc::NativeFmt>>();
            m.cpu_per_fmts->clear();
            m.cpu_per_fmts->reserve((size_t) m.g->n_expert);
            per_fmts = m.cpu_per_fmts;
        }
        for (int32_t e = 0; e < m.g->n_expert; ++e) {
            if (!on_cpu[(size_t) e]) continue;
            kc::ExpertJobMulti j;
            j.blob = m.src->blob(l, e);
            if (j.blob == nullptr) { err = "prefill: expert source has no blob"; return false; }
            if (per_exp) {
                kc::NativeFmt ef;
                std::string ferr;
                if (!kc::native_fmt(lay.gu_type(l, e), lay.d_type(l, e), cf.n_embd, cf.n_ff, ef, ferr,
                                    cf.swiglu_limit, lay.up_type(l, e))) {
                    err = "prefill: " + ferr;
                    return false;
                }
                per_fmts->push_back(ef);
                j.fmt = &per_fmts->back();
            }
            j.nt = m.cnt[(size_t) e];
            for (int r = 0; r < j.nt; ++r) {
                const int64_t pr = (int64_t) m.off[(size_t) e] + r;
                const size_t slot = (size_t) m.cpu_inputs.slot[(size_t) src_h[(size_t) pr]];
                if (q2) j.act[r] = &m.cpu_actq[slot];
                else j.nact[r] = m.cpu_nact.data() + slot * act_stride;
                j.out[r] = m.cpu_rows + (size_t) (pr - r0c) * N;
            }
            m.cpu_jobs.push_back(j);
        }
        if (copy_cpu_inputs(m.cpu_rows, m.mixed, (size_t) N, m.cpu_inputs.tokens, m.cpu_s) != cudaSuccess) {
            cudaStreamSynchronize(m.cpu_s);
            err = "prefill: cannot submit CPU expert inputs";
            return false;
        }
        cpu_fut = std::async(std::launch::async, [&m = m, &cf, q2, inputs, &owner = owner, act_stride, per_fmts,
                                                  &cpu_ms = cpu_ms]() -> bool {
            const core::OnDevice od(m.device);
            const auto t0 = Clock::now();
            if (cudaStreamSynchronize(m.cpu_s) != cudaSuccess) return false;
            // Each input may feed several jobs. Finish all quantization before any job writes back to cpu_rows.
            // The rows are independent, so shard the range: shard 0 runs here, the rest on async workers.
            const auto quant_part = [&](size_t a, size_t b) {
                for (size_t i = a; i < b; ++i) {
                    const float* x = m.cpu_rows + i * N;
                    if (q2) kc::act_quant_any(x, (int) N, m.cpu_actq[i]);
                    else kc::native_quant_act(cf, x, m.cpu_nact.data() + i * act_stride);
                }
            };
            constexpr size_t kPerThread = 512;
            const int nt = (int) std::clamp((inputs + kPerThread - 1) / kPerThread, (size_t) 1, (size_t) 8);
            if (nt == 1) {
                quant_part(0, inputs);
            } else {
                std::vector<std::future<void>> fut;
                fut.reserve((size_t) nt - 1);
                for (int w = 1; w < nt; ++w)
                    fut.push_back(std::async(std::launch::async, quant_part, inputs * (size_t) w / (size_t) nt,
                                             inputs * (size_t) (w + 1) / (size_t) nt));
                quant_part(0, inputs / (size_t) nt);
                for (std::future<void>& f : fut) f.get();
            }
            owner.cpu_pool_->run_split_multi_native(cf, m.cpu_jobs.data(), (int) m.cpu_jobs.size());
            cpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            return true;
        });
    }
    return true;
}

}  // namespace basalt::prefill
