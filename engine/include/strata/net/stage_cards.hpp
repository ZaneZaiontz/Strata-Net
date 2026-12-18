// include/strata/net/stage_cards.hpp - a remote stage's processes on several GPUs: the cuts and GPUs each takes, and
// where each GPU's layers end.
//
// --layer-split K1[,K2..],K --split-device D1[,D2..] --remote-stage ADDR: CUDA0 runs [0, K1), D1 runs [K1, K2) and so
// on, the last GPU runs up to K, and the worker runs K onwards.  The last cut is the pool's, so there is one GPU fewer
// than cuts.  --layer-split K --split-device 0 is the one-GPU form.  A --stage-worker that runs [K, K2) takes
// --layer-split K1[,..] --split-device D1[,..], one GPU per cut, each cut inside (K, K2).  Header-only, no GPU:
// stage_cards_test.cpp.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::net {

/// Why a remote stage's main process cannot run `cuts` on `devs`, or nullptr when it can.  `split_auto`: --layer-split
/// auto; `overlap`: STRATA_SPLIT_OVERLAP is on.  Rising cuts and valid, distinct GPUs are checked where they are read.
inline const char* main_cards_refusal(const std::vector<int64_t>& cuts, const std::vector<int>& devs, bool split_auto,
                                      bool overlap) {
    if (split_auto)
        return "--layer-split auto does not work with --remote-stage yet: list the cuts, the worker's first layer last";
    if (devs.size() == 1 && devs[0] == 0)
        return cuts.size() == 1 ? nullptr : "--split-device 0 takes one cut, the worker's first layer";
    if (cuts.size() < 2 || devs.size() + 1 != cuts.size())
        return "--remote-stage needs --layer-split K --split-device 0, or --layer-split K1[,K2..],K with one GPU fewer "
               "in --split-device (layers K.. run in the worker)";
    if (overlap) return "STRATA_SPLIT_OVERLAP does not work with --remote-stage on several GPUs yet: unset it";
    return nullptr;
}

/// Why a stage worker that runs layers [begin, end) cannot run `cuts` on `devs`, or nullptr when it can.  No cuts is
/// the one-GPU worker.  Rising cuts and valid, distinct GPUs are checked where they are read.
inline const char* worker_cards_refusal(const std::vector<int64_t>& cuts, const std::vector<int>& devs, int64_t begin,
                                        int64_t end, bool split_auto, bool overlap) {
    if (split_auto) return "--layer-split auto does not work with --stage-worker yet: list the cuts inside its layers";
    if (cuts.empty()) return nullptr;
    if (devs.size() != cuts.size()) return "a --stage-worker's --layer-split needs one GPU per cut in --split-device";
    for (const int d : devs)
        if (d == 0)
            return "a --stage-worker's --split-device names its later GPUs (1 and up): GPU 0 runs its first layers";
    for (const int64_t k : cuts)
        if (k <= begin || k >= end)
            return "a --stage-worker's cuts must lie inside its own layers: above --stage-begin and below --stage-end "
                   "(or the layer count)";
    if (overlap) return "STRATA_SPLIT_OVERLAP does not work with --stage-worker on several GPUs yet: unset it";
    return nullptr;
}

/// Where later GPU `i`'s layers end: the next cut, or `end` after the last one.  In one process `end` is the layer
/// count; beside a remote stage the cuts hold one more than the GPUs, so the last GPU ends at the pool's cut.
inline int64_t stage_end(const std::vector<int64_t>& cuts, size_t i, int64_t end) {
    return i + 1 < cuts.size() ? cuts[i + 1] : end;
}

/// The GPU that runs layer `l`: 0 is CUDA0, i is later GPU i - 1 (`later_gpus` of them).  A layer past the last GPU's
/// range, which beside a remote stage is the worker's, maps to the last GPU, whose cache never holds it.
inline int stage_of(const std::vector<int64_t>& cuts, size_t later_gpus, int64_t l) {
    size_t st = 0;
    while (st < later_gpus && st < cuts.size() && l >= cuts[st]) ++st;
    return (int) st;
}

}  // namespace strata::net
