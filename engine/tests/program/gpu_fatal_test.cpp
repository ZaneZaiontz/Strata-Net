// tests/program/gpu_fatal_test.cpp - a fatal fault of this GPU ends the engine, one the remote stage reports does not.
#include "strata/program/gpu_fatal.hpp"

#include <cstdio>

int main() {
    using strata::program::gpu_fatal_text;
    using strata::program::worker_fatal_text;
    const char* const fault = "verify: launch: an illegal memory access was encountered";
    const struct { std::string err; bool fatal; } cases[] = {
        {fault, true},
        {"verify: the graph failed: unspecified launch failure", true},
        {"verify: commit launch: out of memory", false},
        {"", false},
        {std::string("remote stage (worker): ") + fault, false},
        {std::string("remote stage (worker): relay: the next worker: remote stage (worker): ") + fault, false},
        {std::string("relay: the next worker: remote stage (worker): ") + fault, false},
        {std::string("stage worker: before a checkpoint: ") + fault, true},
        {"remote stage: receive failed: timed out", false},
    };
    int failed = 0;
    for (const auto& c : cases)
        if (gpu_fatal_text(c.err) != c.fatal) {
            std::fprintf(stderr, "FAIL: \"%s\" should %send the engine\n", c.err.c_str(), c.fatal ? "" : "not ");
            ++failed;
        }
    const std::string late = "verify: timed out at layer 3; its GPU waits were released and the GPU finished (#267)";
    const struct { std::string err; bool ends; } worker_cases[] = {
        {fault, true},
        {late, true},
        {"verify: an earlier window never finished on the GPU (#267); restart the engine", true},
        {"remote stage (worker): " + late, false},
        {"relay: the next worker: remote stage (worker): " + late, false},
        {"verify: commit launch: out of memory", false},
    };
    for (const auto& c : worker_cases)
        if (worker_fatal_text(c.err) != c.ends) {
            std::fprintf(stderr, "FAIL: \"%s\" should %send a worker\n", c.err.c_str(), c.ends ? "" : "not ");
            ++failed;
        }
    if (gpu_fatal_text(late)) {
        std::fprintf(stderr, "FAIL: a window that timed out is not a fatal GPU error of a main process\n");
        ++failed;
    }
    std::printf("gpu_fatal_test: %d failed\n", failed);
    return failed != 0;
}
