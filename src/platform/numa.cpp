// src/platform/numa.cpp - see include/basalt/platform/numa.hpp.
#include "basalt/platform/numa.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

#if defined(_WIN32)
#include "basalt/platform/win.hpp"
#else
#include <pthread.h>
#endif

namespace basalt::platform {

namespace detail {

std::vector<int> parse_cpu_list(const std::string& text) {
    std::vector<int> cpus;
    const char* s = text.c_str();
    while (*s) {
        char* end = nullptr;
        const long lo = std::strtol(s, &end, 10);
        if (end == s || lo < 0) return {};
        long hi = lo;
        s = end;
        if (*s == '-') {
            hi = std::strtol(s + 1, &end, 10);
            if (end == s + 1 || hi < lo) return {};
            s = end;
        }
        if (hi >= 1 << 20) return {};
        for (long c = lo; c <= hi; ++c) cpus.push_back((int) c);
        if (*s == ',')
            ++s;
        else if (*s == '\n' || *s == '\r' || *s == 0)
            break;
        else
            return {};
    }
    return cpus;
}

}  // namespace detail

#if defined(_WIN32)
// --------------------------------------------------------------------------------------------- Windows

std::vector<NumaNode> cpu_numa_nodes() {
    // One entry per node, each naming the node's processors: the same call the L3 groups read, on the node relation.
    std::vector<NumaNode> nodes;
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationNumaNode, nullptr, &len);
    if (len == 0) return nodes;
    std::vector<char> buf(len);
    if (!GetLogicalProcessorInformationEx(RelationNumaNode, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf.data(), &len))
        return nodes;
    for (DWORD off = 0; off < len;) {
        const auto* info = (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*) (buf.data() + off);
        if (info->Relationship == RelationNumaNode) {
            NumaNode node;
            const GROUP_AFFINITY& a = info->NumaNode.GroupMask;
            for (int i = 0; i < 64; ++i)
                if (a.Mask & (KAFFINITY(1) << i)) node.cpus.push_back(a.Group * 64 + i);
            if (!node.cpus.empty()) nodes.push_back(std::move(node));
        }
        off += info->Size;
    }
    return nodes;
}

bool pin_current_thread_to_cpus(const std::vector<int>& cpus) {
    if (cpus.empty() || cpus.front() < 0) return false;
    const int group = cpus.front() / 64;
    if (group >= GetActiveProcessorGroupCount()) return false;
    GROUP_AFFINITY affinity{};
    affinity.Group = static_cast<WORD>(group);
    for (int cpu : cpus) {
        if (cpu < 0 || cpu / 64 != group) return false;
        affinity.Mask |= KAFFINITY(1) << (cpu % 64);
    }
    return SetThreadGroupAffinity(GetCurrentThread(), &affinity, nullptr) != 0;
}

#else
// --------------------------------------------------------------------------------------------- Linux

std::vector<NumaNode> cpu_numa_nodes() {
    // The online nodes as a CPU list, then each node's own cpulist: the same sysfs reads the topology uses.
    std::vector<NumaNode> nodes;
    std::vector<int> online = detail::parse_cpu_list([] {
        std::string text;
        if (std::FILE* f = std::fopen("/sys/devices/system/node/online", "r")) {
            char buf[256];
            const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
            std::fclose(f);
            buf[n] = 0;
            text = buf;
        }
        return text;
    }());
    if (online.empty()) {   // no online file: node 0 is the whole machine when its cpulist reads
        online.push_back(0);
    }
    for (int id : online) {
        const std::string path = "/sys/devices/system/node/node" + std::to_string(id) + "/cpulist";
        std::string text;
        if (std::FILE* f = std::fopen(path.c_str(), "r")) {
            char buf[4096];
            const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
            std::fclose(f);
            buf[n] = 0;
            text = buf;
        }
        std::vector<int> cpus = detail::parse_cpu_list(text);
        if (!cpus.empty()) nodes.push_back(NumaNode{std::move(cpus)});
    }
    return nodes;
}

bool pin_current_thread_to_cpus(const std::vector<int>& cpus) {
    if (cpus.empty()) return false;
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c : cpus) CPU_SET(c, &set);
    return pthread_setaffinity_np(pthread_self(), sizeof set, &set) == 0;
}

#endif

int numa_node_of_cpu(int cpu) {
    const auto nodes = cpu_numa_nodes();
    for (size_t i = 0; i < nodes.size(); ++i)
        for (int c : nodes[i].cpus)
            if (c == cpu) return (int) i;
    return -1;
}

}  // namespace basalt::platform