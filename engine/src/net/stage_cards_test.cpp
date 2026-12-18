// src/net/stage_cards_test.cpp - a remote main's cuts and GPUs (include/strata/net/stage_cards.hpp), no GPU: the
// one-GPU form as before, several GPUs with one fewer than cuts, the refusals, and where each GPU's layers end.
#include "strata/net/stage_cards.hpp"

#include <cstdio>

using strata::net::main_cards_refusal;
using strata::net::stage_end;
using strata::net::stage_of;

namespace {
int g_fail = 0;

/// Counts a failure and says which.
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_fail;
    }
}
}  // namespace

int main() {
    check(main_cards_refusal({30}, {0}, false, false) == nullptr, "one GPU: --layer-split K --split-device 0");
    check(main_cards_refusal({30}, {0}, false, true) == nullptr, "one GPU keeps ignoring STRATA_SPLIT_OVERLAP");
    check(main_cards_refusal({2, 30}, {1}, false, false) == nullptr, "two GPUs: two cuts, one later GPU");
    check(main_cards_refusal({2, 20, 30}, {1, 2}, false, false) == nullptr, "three GPUs");
    check(main_cards_refusal({}, {1}, true, false) != nullptr, "auto is refused");
    check(main_cards_refusal({2, 30}, {0}, false, false) != nullptr, "--split-device 0 with two cuts");
    check(main_cards_refusal({30}, {1}, false, false) != nullptr, "one GPU per cut is the split in one process");
    check(main_cards_refusal({2, 30}, {1, 2}, false, false) != nullptr, "as many GPUs as cuts");
    check(main_cards_refusal({2, 30}, {}, false, false) != nullptr, "no GPU for two cuts");
    check(main_cards_refusal({2, 30}, {1}, false, true) != nullptr, "STRATA_SPLIT_OVERLAP on several GPUs");

    check(stage_end({24, 36}, 0, 48) == 36 && stage_end({24, 36}, 1, 48) == 48, "a split in one process");
    check(stage_end({2, 30}, 0, 48) == 30, "beside a remote stage the last GPU ends at the pool's cut");
    check(stage_end({2, 20, 30}, 0, 48) == 20 && stage_end({2, 20, 30}, 1, 48) == 30, "three GPUs and a worker");
    check(stage_end({36}, 0, 40) == 40, "a worker's GPUs end at its own last layer");

    check(stage_of({24, 36}, 2, 0) == 0 && stage_of({24, 36}, 2, 24) == 1 && stage_of({24, 36}, 2, 47) == 2,
          "a split in one process: each layer on its own GPU");
    check(stage_of({2, 30}, 1, 1) == 0 && stage_of({2, 30}, 1, 2) == 1 && stage_of({2, 30}, 1, 29) == 1,
          "beside a remote stage: CUDA0, then the last GPU");
    check(stage_of({2, 30}, 1, 30) == 1 && stage_of({2, 30}, 1, 47) == 1,
          "a layer past the pool's cut maps to the last GPU, never past it");
    check(stage_of({2, 20, 30}, 2, 40) == 2, "three GPUs: a worker's layer maps to the last of them");

    if (g_fail == 0) std::printf("stage_cards_test: all passed\n");
    else std::printf("stage_cards_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
