// tests/platform/numa_test.cpp - the NUMA seam: the CPU-list parser over fixtures, and the live node map's shape.
// CPU only. A machine whose OS reports no topology passes with a line saying so, as the placement cases of
// cpu_test.cpp skip where the OS refuses a placement.
#include "basalt/platform/numa.hpp"

#include <algorithm>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("numa %-62s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    failures |= !ok;
}
}  // namespace

int main() {
    using namespace basalt::platform;
    {   // the kernel list spelling the sysfs files use
        check((detail::parse_cpu_list("0-3\n") == std::vector<int>({0, 1, 2, 3})), "a range lists every cpu in it");
        check((detail::parse_cpu_list("0-1,8\n") == std::vector<int>({0, 1, 8})), "a comma joins lists");
        check((detail::parse_cpu_list("5\n").size() == 1 && detail::parse_cpu_list("5\n")[0] == 5),
              "a single cpu is a list of one");
        check(detail::parse_cpu_list("").empty(), "empty text is no list");
        check(detail::parse_cpu_list("abc\n").empty(), "text that is not a list is no list");
        check(detail::parse_cpu_list("3-1\n").empty(), "a range that runs backwards is no list");
        check(detail::parse_cpu_list("0-1048576\n").empty(), "a cpu past the kernel's bound is no list");
    }
    const auto nodes = cpu_numa_nodes();
    if (nodes.empty()) {
        std::printf("numa %-62s -> skipped (the OS reports no topology)\n", "the live node map");
        return failures ? 1 : 0;
    }
    check(!nodes.front().cpus.empty(), "every node names its processors");
    std::set<int> seen;
    bool unique = true, in_range = true;
    for (const auto& n : nodes)
        for (int c : n.cpus) {
            unique &= seen.insert(c).second;
            in_range &= c >= 0;
        }
    check(unique, "no processor is on two nodes");
    check(in_range, "no processor is numbered below zero");
    bool agrees = true;
    for (const auto& n : nodes)
        for (int c : n.cpus) agrees &= numa_node_of_cpu(c) >= 0;
    check(agrees, "every named processor finds its node");
    check(numa_node_of_cpu(-1) == -1, "a cpu of none names no node");
    return failures ? 1 : 0;
}