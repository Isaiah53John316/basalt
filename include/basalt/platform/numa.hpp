// include/basalt/platform/numa.hpp - which logical processors share a memory node, and which node a processor is on.
//
// A NUMA node is a socket's (or a die's) processors plus the memory attached to them: a thread that reads memory
// far from its node pays the interconnect's latency and bandwidth. The seam reports the OS's node map so the engine
// can keep a thread's work, and the copies a card drives, on the node their data lives on.
#pragma once

#include <string>
#include <vector>

namespace basalt::platform {

/// One NUMA node: its logical processors, in the OS's order.
struct NumaNode {
    std::vector<int> cpus;
};

/// The machine's NUMA nodes, each with its logical processors, in the OS's order. One node on a machine the OS
/// reports as single-node; empty when the OS reports no topology at all.
std::vector<NumaNode> cpu_numa_nodes();

/// The index of the node whose `cpus` names `cpu`, or -1 when no node names it.
int numa_node_of_cpu(int cpu);

/// Pins the calling thread to `cpus`. False on failure or where the OS does not expose per-set pinning.
bool pin_current_thread_to_cpus(const std::vector<int>& cpus);

namespace detail {

/// A kernel CPU list ("0-7", "0-3,8-11", "5") as the CPUs it names, in order. Empty when the text is not a list.
std::vector<int> parse_cpu_list(const std::string& text);

}  // namespace detail

}  // namespace basalt::platform