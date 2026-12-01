// src/net/request_split_test.cpp - a request's time split (include/strata/net/request_split.hpp), no GPU: the parts
// and the leftover add up to each part's whole, a prompt read as windows stays out of the decode, a prompt read in
// chunks counts only its last chunk's worker time, and the line's words.
#include "strata/net/request_split.hpp"

#include <cmath>
#include <cstdio>
#include <string>

using strata::net::SplitMark;
using strata::net::SplitPart;
using strata::net::split_line;
using strata::net::split_part;

namespace {
int g_fail = 0;

/// Counts a failure and says which.
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_fail;
    }
}

/// Whether two ms figures agree.
bool near(double a, double b) { return std::fabs(a - b) < 1e-9; }

/// Whether a part's figures add up to its whole.
bool adds_up(const SplitPart& p) {
    return near(p.network_ms + p.main_ms + p.worker_ms + p.drive_ms + p.left_ms, p.whole_ms);
}
}  // namespace

int main() {
    {
        const SplitMark start{100, 900.0, 600.0, 2000.0, 50.0, 7.0};
        const SplitMark read{102, 920.0, 612.0, 2030.0, 50.0, 8.0};
        const SplitMark end{112, 1020.0, 672.0, 2280.0, 50.0, 12.0};
        const SplitPart p = split_part(start, read, 60.0);
        const SplitPart d = split_part(read, end, 400.0);
        check(p.windows == 2 && d.windows == 10, "the short prompt's two windows are the prompt's, not the decode's");
        check(near(p.network_ms, 8.0) && near(p.worker_ms, 12.0) && near(p.main_ms, 29.0) && near(p.drive_ms, 1.0) &&
                  near(p.left_ms, 10.0),
              "the short prompt: round trips less the worker, the time between them less the drive wait");
        check(near(d.network_ms, 40.0) && near(d.worker_ms, 60.0) && near(d.main_ms, 246.0) && near(d.drive_ms, 4.0) &&
                  near(d.left_ms, 50.0),
              "the decode: the same rule on its own windows");
        check(adds_up(p) && adds_up(d), "each part adds up to its whole");
    }
    {
        const SplitMark start{0, 0.0, 0.0, 0.0, 1000.0, 0.0};
        const SplitMark read{1, 9.0, 6.0, 0.0, 9000.0, 30.0};
        const SplitPart p = split_part(start, read, 14726.0, 14600.0, 291.0, 120.0);
        check(p.windows == 1, "the prompt's short tail read as a window");
        check(near(p.worker_ms, 297.0) && near(p.network_ms, 3.0 + 14600.0 - 8000.0 - 291.0 - 120.0) &&
                  near(p.main_ms, 8000.0 + 120.0 - 30.0) && near(p.left_ms, 14726.0 - 9.0 - 14600.0),
              "chunks: the last chunk's worker time, the main's work after its reply is main, the rest is network");
        check(adds_up(p), "a chunked prompt adds up to its whole");
    }
    {
        const SplitPart p = split_part(SplitMark{}, SplitMark{}, 0.0);
        const SplitPart d = split_part(SplitMark{}, SplitMark{3, 30.0, 18.0, 40.0, 0.0, 0.0}, 75.5);
        check(split_line(p, d) ==
                  "strata remote: request 75.5 ms: prompt 0.0 ms, 0 windows = network 0.0 + main 0.0 + worker 0.0 + "
                  "drive 0.0 + left 0.0; decode 75.5 ms, 3 windows = network 12.0 + main 40.0 + worker 18.0 + drive 0.0 "
                  "+ left 5.5",
              "the line's fixed words");
    }
    if (g_fail == 0) std::printf("request_split_test: all passed\n");
    else std::printf("request_split_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
