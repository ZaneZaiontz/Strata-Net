// engine/src/nemochonk/nc_cold_prefill.hpp - --cold-min-tokens: which experts of a prompt chunk that are not in VRAM
// are copied to the GPU, and which the CPU computes.  No CUDA: nc_plan_test.cpp.
#pragma once

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <string>

namespace strata::nemochonk {

/// The three costs below come from replays with the 95B MXFP4 model (3.2 MiB an expert).  This one: the CPU computes one
/// token of an expert with 13 threads, from the extra time of a pass with a cold cache.
constexpr double kNcColdCpuUs = 40.0;
/// The GPU computes one token of an expert that was copied to it.  At most this: the figure still has some copy time in it.
constexpr double kNcColdGpuUs = 2.0;
/// What a copied expert costs besides its time on the link.  Fitted on 2026-12-22 to the chunk times with 4 to 24 tokens as
/// the limit, with the two costs above: about 360 us on an RTX 3080 (26.2 GB/s) and 310 us on an RTX 3070 (6.4 GB/s).
constexpr double kNcColdCopyUs = 320.0;
/// The CPU threads that kNcColdCpuUs and kNcColdCopyUs were measured with.
constexpr int kNcColdCpuThreads = 13;
/// --cold-min-tokens auto: the number is worked out for each GPU from its link and the CPU threads.
constexpr int kNcColdAuto = -1;

/// The fewest tokens of a chunk for which copying an expert of `expert_bytes` over a link of `link_gbs` GB/s takes no
/// longer than computing them on the CPU.  It grows with the CPU threads above 13.  Fewer threads do not lower it: with 5
/// threads and 33 GB/s, 12 was faster than copying every expert, and no lower number was tried.
inline int nc_cold_break_even(double expert_bytes, double link_gbs, int cpu_threads) {
    const double copy_us = kNcColdCopyUs + expert_bytes / (link_gbs * 1e3);
    const double faster_cpu = std::max(1.0, (double)cpu_threads / kNcColdCpuThreads);
    return (int)std::ceil(copy_us / (kNcColdCpuUs - kNcColdGpuUs) * faster_cpu);
}

/// The shortest prompt chunk whose cold experts are all copied to the GPU, 0 when no chunk is treated so: then `auto`
/// chooses for each expert, and without it the CPU computes them all.  PCIe Gen4/5 x16 (22 GB/s or more) beats a CPU with few
/// threads; PCIe Gen3 / x8 does not.  With `can_choose` (`auto` can choose for each expert) few means at most 4 threads: with
/// 5 choosing was faster, fewer were not measured.
inline int nc_cold_copy_all_from(double link_gbs, int cpu_threads, int max_chunk, bool can_choose) {
    if (link_gbs >= 36.0) return 32;
    const int few_threads = can_choose ? 4 : 12;
    return link_gbs >= 22.0 && max_chunk >= 512 && cpu_threads <= few_threads ? 512 : 0;
}

/// Reads the value of --cold-min-tokens: "auto" (kNcColdAuto) or a number of tokens, 0 for off.  False for anything else.
inline bool nc_read_cold_min_tokens(const std::string& text, int& min_tokens) {
    if (text == "auto") {
        min_tokens = kNcColdAuto;
        return true;
    }
    const char* end = text.data() + text.size();
    const auto [stop, ec] = std::from_chars(text.data(), end, min_tokens);
    return ec == std::errc() && stop == end && min_tokens >= 0;
}

/// Whether an expert that `tokens` tokens of a prompt chunk picked is copied to the GPU.  `gpu_way` is the choice for the
/// whole chunk; with a `min_tokens` of 1 every expert follows it.
inline bool nc_cold_to_gpu(bool gpu_way, size_t tokens, int min_tokens) {
    return gpu_way && tokens >= (size_t)min_tokens;
}

}  // namespace strata::nemochonk
