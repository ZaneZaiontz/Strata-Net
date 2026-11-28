// include/strata/net/request_split.hpp - with STRATA_REMOTE_TIMING=1, one request's time on a remote stage's main
// process: its prompt and its decode apart, each split into network wait, this process's own work, the workers' own
// work, drive wait and the rest, which add up to the part's whole time.
//
// The engine marks its running totals when a request starts, when its prompt is read and when it ends, and a part is
// the difference of two marks.  A prompt read as windows (--short-read) counts as prompt.  Header-only, no GPU:
// request_split_test.cpp checks the arithmetic.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>

namespace strata::net {

/// The main process's running totals at one moment.
struct SplitMark {
    int64_t windows = 0;     ///< round trips (StageStats::runs)
    double run_ms = 0;       ///< their wall time
    double worker_ms = 0;    ///< the worker's own share of them
    double between_ms = 0;   ///< this process's own time between them (StageStats::ms_between)
    double own_ms = 0;       ///< this process's own time on prompt chunks (PrefillStats::ms_stage_own)
    double drive_ms = 0;     ///< the engine's own count of time waiting on expert reads (crit_us)
};

/// One part of a request: network + main + worker + drive + left adds up to whole_ms.
struct SplitPart {
    int64_t windows = 0;
    double whole_ms = 0, network_ms = 0, main_ms = 0, worker_ms = 0, drive_ms = 0, left_ms = 0;
};

/// The part between marks `a` and `b`, which took `whole_ms`.  For its prompt reads in chunks, `chunk_ms` is their
/// wall time, `chunk_worker_ms` the worker's own time on each read's last chunk and `chunk_after_ms` this process's
/// work after that chunk's reply.  Earlier chunks overlap this process's own work, so only the last one is taken out.
/// Network wait is the windows' round trips less the worker's share, plus the rest of the chunk reads' time.  The
/// drive wait is taken out of this process's own time.
inline SplitPart split_part(const SplitMark& a, const SplitMark& b, double whole_ms, double chunk_ms = 0,
                            double chunk_worker_ms = 0, double chunk_after_ms = 0) {
    const double window_worker = b.worker_ms - a.worker_ms, own = b.own_ms - a.own_ms;
    SplitPart p;
    p.windows = b.windows - a.windows;
    p.whole_ms = whole_ms;
    p.drive_ms = b.drive_ms - a.drive_ms;
    p.worker_ms = window_worker + chunk_worker_ms;
    p.network_ms = (b.run_ms - a.run_ms - window_worker) + (chunk_ms - own - chunk_worker_ms - chunk_after_ms);
    p.main_ms = (b.between_ms - a.between_ms) + own + chunk_after_ms - p.drive_ms;
    p.left_ms = whole_ms - p.network_ms - p.main_ms - p.worker_ms - p.drive_ms;
    return p;
}

/// The request's line: its prompt `p` and its decode `d`, in ms.
inline std::string split_line(const SplitPart& p, const SplitPart& d) {
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "strata remote: request %.1f ms: prompt %.1f ms, %lld windows = network %.1f + main %.1f + worker "
                  "%.1f + drive %.1f + left %.1f; decode %.1f ms, %lld windows = network %.1f + main %.1f + worker "
                  "%.1f + drive %.1f + left %.1f",
                  p.whole_ms + d.whole_ms, p.whole_ms, (long long) p.windows, p.network_ms, p.main_ms, p.worker_ms,
                  p.drive_ms, p.left_ms, d.whole_ms, (long long) d.windows, d.network_ms, d.main_ms, d.worker_ms,
                  d.drive_ms, d.left_ms);
    return buf;
}

}  // namespace strata::net
