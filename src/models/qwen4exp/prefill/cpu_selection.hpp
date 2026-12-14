#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>

namespace basalt::prefill {
// Each eligible expert has 1..Width rows. The mask doubles as temporary
// storage until finish converts it to bits in ascending expert ID order.
template<int Width>
struct CpuSelection {
    static_assert(Width >= 1 && Width <= 127);
    std::array<int, Width + 1> counts{};
    std::vector<char>& mask;
    explicit CpuSelection(std::vector<char>& out) : mask(out) { mask.clear(); }

    void add(int expert, int rows, int total) {
        if (mask.empty()) mask.resize(total);
        mask[expert] = static_cast<char>(rows);
        ++counts[rows];
    }

    int finish(int budget, int& selected) {
        selected = 0;
        if (budget <= 0 || mask.empty()) { mask.clear(); return 0; }
        int rows = 0;
        for (int i = 1; i <= Width; ++i) {
            counts[i] = std::min(counts[i], budget);
            selected += counts[i];
            rows += i * counts[i];
            budget -= counts[i];
        }
        for (char& c : mask) {
            const int n = c;
            c = counts[n] > 0 ? 1 : 0;
            counts[n] -= c;
        }
        return rows;
    }
};
}  // namespace basalt::prefill
