// src/net/stage_cards_test.cpp - a remote main's cuts and GPUs (include/strata/net/stage_cards.hpp), no GPU: the
// one-GPU form as before, several GPUs with one fewer than cuts, the refusals, and where each GPU's layers end; and a
// stage worker's cuts inside its own layers.
#include "strata/net/stage_cards.hpp"

#include <cstdio>

using strata::net::main_cards_refusal;
using strata::net::stage_end;
using strata::net::stage_of;
using strata::net::worker_cards_refusal;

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

    check(worker_cards_refusal({}, {}, 30, 48, false, false) == nullptr, "a worker on one GPU as before");
    check(worker_cards_refusal({}, {}, 30, 48, false, true) == nullptr, "one GPU keeps ignoring STRATA_SPLIT_OVERLAP");
    check(worker_cards_refusal({36}, {1}, 30, 48, false, false) == nullptr, "a worker on two GPUs");
    check(worker_cards_refusal({34, 40}, {1, 2}, 30, 44, false, false) == nullptr, "a relay worker on three GPUs");
    check(worker_cards_refusal({}, {1}, 30, 48, true, false) != nullptr, "auto is refused on a worker");
    check(worker_cards_refusal({36}, {0}, 30, 48, false, false) != nullptr, "--split-device 0 on a worker");
    check(worker_cards_refusal({36}, {1, 2}, 30, 48, false, false) != nullptr, "one GPU per cut on a worker");
    check(worker_cards_refusal({30}, {1}, 30, 48, false, false) != nullptr, "a cut at the worker's first layer");
    check(worker_cards_refusal({20}, {1}, 30, 48, false, false) != nullptr, "a cut before the worker's layers");
    check(worker_cards_refusal({44}, {1}, 30, 44, false, false) != nullptr, "a cut at a relay's end");
    check(worker_cards_refusal({36}, {1}, 30, 48, false, true) != nullptr, "STRATA_SPLIT_OVERLAP on a split worker");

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
    check(stage_of({45}, 1, 18) == 0 && stage_of({45}, 1, 44) == 0 && stage_of({45}, 1, 45) == 1 &&
              stage_of({45}, 1, 47) == 1,
          "a worker from layer 18: CUDA0 to the cut, then the later GPU");
    check(stage_of({45}, 1, 5) == 0, "a worker: a main's layer maps to CUDA0, whose cache never holds it");
    check(stage_of({30}, 1, 29) == 0 && stage_of({30}, 1, 39) == 1 && stage_of({30}, 1, 40) == 1,
          "a relay to layer 40: the next worker's layers map to its last GPU");
    check(stage_of({30, 36}, 2, 35) == 1 && stage_of({30, 36}, 2, 36) == 2, "a worker on three GPUs");

    if (g_fail == 0) std::printf("stage_cards_test: all passed\n");
    else std::printf("stage_cards_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
