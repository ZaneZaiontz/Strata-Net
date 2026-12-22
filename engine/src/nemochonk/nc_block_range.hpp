// engine/src/nemochonk/nc_block_range.hpp - which of the model's blocks one process loads, and which GPU runs each.
// Header-only, no GPU: nc_block_range_test.cpp.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace strata::nemochonk {

/// Why `n_gpus` GPUs cannot run blocks [begin, end) of a model of `n_blocks`, or nullptr when they can.
inline const char* nc_block_range_refusal(int begin, int end, int n_blocks, int n_gpus) {
    if (begin < 0 || begin >= end || end > n_blocks)
        return "--stage-begin and --stage-end must name blocks of the model, the first below the last";
    if (end - begin < n_gpus) return "fewer blocks than GPUs: use fewer GPUs or a longer --stage-begin..--stage-end range";
    return nullptr;
}

/// Divides blocks [begin, end) of a model of `n_blocks` over the GPUs in order.  Two GPUs take `split` when it lies
/// inside the range, or `even_split` for the whole 40-block model when their free VRAM is alike.  Otherwise each GPU
/// gets its share of the free VRAM, less `head_bytes` on the last one.
inline void nc_place_blocks(int begin, int end, int n_blocks, int split, int even_split,
                            const std::vector<size_t>& free_vram, double head_bytes,
                            std::vector<int>& block_start, std::vector<int>& block_end) {
    const int n_gpus = (int)free_vram.size();
    block_start.assign((size_t)n_gpus, begin);
    block_end.assign((size_t)n_gpus, end);
    if (n_gpus == 1) return;
    if (n_gpus == 2) {
        const bool whole_nano = begin == 0 && end == n_blocks && n_blocks == 40;
        const double a = (double)free_vram[0], b = (double)free_vram[1];
        int cut = -1;
        if (split > begin && split < end) cut = split;
        else if (whole_nano && std::abs(a - b) < 0.15 * std::max(a, b)) cut = even_split;
        if (cut >= 0) {
            block_end[0] = block_start[1] = cut;
            return;
        }
    }
    std::vector<double> w((size_t)n_gpus, 1.0);
    double wsum = 0.0;
    for (int i = 0; i < n_gpus; ++i) {
        const double avail = (double)free_vram[(size_t)i] - (i == n_gpus - 1 ? head_bytes : 0.0);
        w[(size_t)i] = std::max(1.0e9, avail);
        wsum += w[(size_t)i];
    }
    int cur = begin;
    for (int i = 0; i < n_gpus; ++i) {
        block_start[(size_t)i] = cur;
        int cnt = (i == n_gpus - 1) ? (end - cur)
                                    : std::max(1, (int)std::llround((double)(end - begin) * w[(size_t)i] / wsum));
        cnt = std::min(cnt, end - cur - (n_gpus - 1 - i));
        cur += cnt;
        block_end[(size_t)i] = cur;
    }
}

/// The GPU that runs block `b`, or -1 for a block outside the loaded range.
inline int nc_gpu_of_block(const std::vector<int>& block_start, const std::vector<int>& block_end, int b) {
    for (size_t i = 0; i < block_start.size(); ++i) {
        if (b >= block_start[i] && b < block_end[i]) return (int)i;
    }
    return -1;
}

}  // namespace strata::nemochonk
