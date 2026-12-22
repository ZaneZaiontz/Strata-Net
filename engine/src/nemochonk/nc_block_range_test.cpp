// engine/src/nemochonk/nc_block_range_test.cpp - the block range one process loads (nc_block_range.hpp), no GPU: the
// whole model is divided as without a range, a range is divided over its own blocks only, and wrong ranges are refused.
#include "nc_block_range.hpp"

#include <cstdio>

using namespace strata::nemochonk;

namespace {
int g_fail = 0;
constexpr size_t GIB = (size_t)1 << 30;
constexpr double HEAD = 262144.0 * 3072.0 * 2.0;

/// Counts a failure and prints which check it was.
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_fail;
    }
}

/// True when [begin, end) of 40 blocks over `free_vram` ends at `ends`, one per GPU, with no gap.
bool placed(int begin, int end, int split, const std::vector<size_t>& free_vram, double head, std::vector<int> ends) {
    std::vector<int> b0, b1;
    nc_place_blocks(begin, end, 40, split, 20, free_vram, head, b0, b1);
    std::vector<int> starts{begin};
    starts.insert(starts.end(), ends.begin(), ends.end() - 1);
    return b0 == starts && b1 == ends;
}
}  // namespace

int main() {
    check(placed(0, 40, -1, {24 * GIB}, HEAD, {40}), "whole model, one GPU");
    check(placed(0, 40, 23, {10 * GIB, 8 * GIB}, HEAD, {23, 40}), "whole model, --split 23");
    check(placed(0, 40, 40, {24 * GIB, 24 * GIB}, HEAD, {20, 40}), "whole model, --split past the end is ignored");
    check(placed(0, 40, -1, {24 * GIB, 23 * GIB}, HEAD, {20, 40}), "whole model, alike GPUs");
    check(placed(0, 40, -1, {10 * GIB, 8 * GIB}, HEAD, {24, 40}), "whole model, by free VRAM less the head");
    check(placed(0, 40, -1, {8 * GIB, 8 * GIB, 8 * GIB}, HEAD, {14, 28, 40}), "whole model, three GPUs");

    check(placed(23, 40, -1, {11 * GIB}, 0.0, {40}), "last blocks, one GPU");
    check(placed(8, 40, 23, {10 * GIB, 8 * GIB}, 0.0, {23, 40}), "last blocks, --split counts from block 0");
    check(placed(23, 40, 8, {10 * GIB, 10 * GIB}, 0.0, {32, 40}), "a --split outside the range is ignored");
    check(placed(0, 23, -1, {10 * GIB, 8 * GIB}, HEAD, {14, 23}), "first blocks, by free VRAM");
    check(placed(38, 40, -1, {24 * GIB, 1 * GIB}, 0.0, {39, 40}), "every GPU gets a block");

    const std::vector<int> b0{8, 23}, b1{23, 40};
    check(nc_gpu_of_block(b0, b1, 7) == -1, "a block before the range has no GPU");
    check(nc_gpu_of_block(b0, b1, 8) == 0 && nc_gpu_of_block(b0, b1, 22) == 0, "first GPU's blocks");
    check(nc_gpu_of_block(b0, b1, 23) == 1 && nc_gpu_of_block(b0, b1, 39) == 1, "second GPU's blocks");
    check(nc_gpu_of_block({0}, {23}, 23) == -1, "a block after the range has no GPU");

    check(nc_block_range_refusal(0, 40, 40, 2) == nullptr, "the whole model");
    check(nc_block_range_refusal(39, 40, 40, 1) == nullptr, "one block");
    check(nc_block_range_refusal(-1, 40, 40, 1) != nullptr, "a negative begin is refused");
    check(nc_block_range_refusal(23, 23, 40, 1) != nullptr, "an empty range is refused");
    check(nc_block_range_refusal(0, 41, 40, 1) != nullptr, "an end past the model is refused");
    check(nc_block_range_refusal(39, 40, 40, 2) != nullptr, "fewer blocks than GPUs is refused");

    std::printf("nc_block_range_test: %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
