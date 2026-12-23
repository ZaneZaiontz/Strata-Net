// strata/program/gpu_fatal.hpp - which error texts mean that this process's GPU context cannot be used again (#4350,
// #10775).  Header-only, checked by tests/program/gpu_fatal_test.cpp.
#pragma once

#include <string>

namespace strata::program {

/// Whether `err` is a fatal fault of this process's GPU, by the phrases of the CUDA, HIP and SYCL runtimes.  Never for an
/// error of the remote stage ("remote stage: ..." for the link, "remote stage (worker): ..." for the worker's own) or one a
/// relay passes on ("relay: the next worker: ..."): its text is about another PC's GPU, and only the request ends.
inline bool gpu_fatal_text(const std::string& err) {
    if (err.rfind("remote stage", 0) == 0 || err.rfind("relay: ", 0) == 0) return false;
    static const char* const gone[] = {"illegal memory access", "illegal address", "unspecified launch failure", "launch failure",
                                       "hardware exception", "illegal instruction", "misaligned address", "uncorrectable", "launch timed out",
                                       "device-side assert", "device lost"};
    for (const char* w : gone)
        if (err.find(w) != std::string::npos) return true;
    return false;
}

}  // namespace strata::program
