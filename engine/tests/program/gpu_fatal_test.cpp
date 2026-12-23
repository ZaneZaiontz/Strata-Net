// tests/program/gpu_fatal_test.cpp - a fatal fault of this GPU ends the engine, one the remote stage reports does not.
#include "strata/program/gpu_fatal.hpp"

#include <cstdio>

int main() {
    using strata::program::gpu_fatal_text;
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
    std::printf("gpu_fatal_test: %d failed\n", failed);
    return failed != 0;
}
