// tests/models/qwen4exp/qwen4exp_pf_pending_test.cpp - session_release must forget pf_pending's event handles:
// qsa_state_release destroys pf_e1/pf_e2, and a session_loop error return can leave events queued at teardown.
// A vector that still holds them would have a later re-init's drain_pf cudaStreamWaitEvent on destroyed
// events (UB).  (CPU only: the release path makes no device calls, and the handles are never dereferenced.)
#include "basalt/models/qwen4exp/decode/session.hpp"

#include <cstdint>
#include <cstdio>

int main() {
    basalt::core::SessionState s;
    s.pf_pending.push_back(reinterpret_cast<cudaEvent_t>(static_cast<uintptr_t>(0x1234)));
    s.pf_pending.push_back(reinterpret_cast<cudaEvent_t>(static_cast<uintptr_t>(0x5678)));
    basalt::core::session_release(s);
    if (!s.pf_pending.empty()) {
        std::printf("qwen4exp_pf_pending_test: FAIL pf_pending survives session_release\n");
        return 1;
    }
    std::printf("qwen4exp_pf_pending_test: ok\n");
    return 0;
}