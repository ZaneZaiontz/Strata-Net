// engine/src/nemochonk/nc_cold_prefill.hpp - --cold-min-tokens: which experts of a prompt chunk that are not in VRAM
// are copied to the GPU, and which the CPU computes.  No CUDA: nc_plan_test.cpp.
#pragma once

#include <charconv>
#include <cmath>
#include <cstddef>
#include <string>

namespace strata::nemochonk {

/// The three costs below are worked out from replays of a 2,733-token prompt with the 95B MXFP4 model (3.2 MiB an
/// expert): the extra time of a pass with a cold cache.  This one: the CPU computes one token of an expert (13 threads).
constexpr double kNcColdCpuUs = 40.0;
/// The GPU computes one token of an expert that was copied to it.
constexpr double kNcColdGpuUs = 2.0;
/// What a copied expert costs besides its time on the link: at most 250 us in all, 128 of them on a 26.2 GB/s link.
constexpr double kNcColdCopyUs = 120.0;
/// nc_read_cold_min_tokens: the number is worked out for each GPU from its link.
constexpr int kNcColdAuto = -1;

/// The fewest tokens of a chunk for which copying an expert of `expert_bytes` over a link of `link_gbs` GB/s takes no
/// longer than computing them on the CPU.
inline int nc_cold_break_even(double expert_bytes, double link_gbs) {
    const double copy_us = kNcColdCopyUs + expert_bytes / (link_gbs * 1e3);
    return (int)std::ceil(copy_us / (kNcColdCpuUs - kNcColdGpuUs));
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
/// whole chunk; with the default `min_tokens` of 1 every expert follows it.
inline bool nc_cold_to_gpu(bool gpu_way, size_t tokens, int min_tokens) {
    return gpu_way && tokens >= (size_t)min_tokens;
}

}  // namespace strata::nemochonk
