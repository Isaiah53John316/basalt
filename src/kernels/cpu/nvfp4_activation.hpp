// A worker can see the same immutable Q8 input in multiple jobs of one pool drain.
// Never cache across drains: a new layer may reuse the same activation addresses.
#pragma once

namespace basalt::kernels::cpu {
struct ActivationScope {
    inline static thread_local ActivationScope* current = nullptr;
    const void* source = nullptr;
    const void* storage = nullptr;
    int blocks = 0;

    ActivationScope() { current = this; }
    ~ActivationScope() { current = nullptr; }
    ActivationScope(const ActivationScope&) = delete;
    ActivationScope& operator=(const ActivationScope&) = delete;

    bool hit(const void* input, const void* buffer, int n) {
        if (source == input && storage == buffer && blocks == n) return true;
        source = input;
        storage = buffer;
        blocks = n;
        return false;
    }
};
}  // namespace basalt::kernels::cpu
