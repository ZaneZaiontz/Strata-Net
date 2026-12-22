// engine/src/nemochonk/nc_stage.hpp - the model's blocks split over two PCs.  The main process runs the first blocks and
// the head, a worker process runs the rest, and they exchange the residual streams over the stage link
// (strata/net/stage_link.hpp).  No GPU code: nc_stage_test.cpp runs both ends without a card.
#pragma once

#include "nc_config.hpp"
#include "strata/net/stage_link.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata::nemochonk {

/// The most rows of one decode window: the last token and up to five drafted ones.
constexpr int kNcMaxWindow = 6;

/// Whether an engine at position `pos` can run `T` rows and return those from `skip` on.  A drafted window has at most
/// kNcMaxWindow rows because the rollback history holds no more.
inline bool nc_rows_fit(int T, int skip, bool drafted, int pos, int max_chunk, int max_ctx) {
    return T > 0 && T <= (drafted ? std::min(max_chunk, kNcMaxWindow) : max_chunk) && skip >= 0 && skip <= T && pos + T <= max_ctx;
}

/// The most prefix checkpoints a worker keeps its part of: the four of the main process and one that is being saved.
constexpr int kNcMaxCheckpointParts = 5;

/// STRATA_REMOTE_TIMING=1: print each side's own time per prompt chunk and per 64 windows.
inline bool nc_remote_timing() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_REMOTE_TIMING");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

/// Reads `--layer-split` and `--split-device` for a process whose own blocks begin at `begin`, in a model of `n_blocks`.
/// With `remote_main` the last cut is the worker's first block and goes to `first_remote`.  One more cut divides the
/// process's own blocks over two cards: it goes to `split_block`, and `gpu_ids` gets both.  Returns why the flags
/// cannot be used, or an empty string.
std::string nc_read_layer_split(const std::string& cuts, const std::string& devices, bool remote_main, int begin,
                                int n_blocks, int& first_remote, int& split_block, std::vector<int>& gpu_ids);

/// Why the flags that name a process's cards cannot be combined, or an empty string.  `own` is a flag of this engine
/// (--gpus, --gpu-ids, --split) and `pool` one of the pool's (--gpu, --layer-split, --split-device), empty when not given.
std::string nc_card_flags_refusal(const std::string& own, const std::string& pool);

/// The model's fingerprint for a split at `block`: every shard's header and the first 4 KiB of each tensor of that block.
/// A worker that holds only its own blocks has all of these bytes.  The fingerprint does not cover other
/// blocks or what follows those 4 KiB.
bool nc_model_hash(const NcGgufDir& gguf, int block, uint64_t& hash, std::string& err);

/// What both sides must agree on, for a worker that runs blocks [first_remote, cfg.num_blocks()).
net::StageHello nc_stage_hello(const NcConfig& cfg, int first_remote, int kv_type, int max_ctx, int chunk,
                               uint64_t model_hash);

/// Puts the row formats of STRATA_REMOTE_ROWS (and STRATA_REMOTE_ROWS_WINDOW, _PROMPT and _DRAFT, one stream each) into a
/// main process's hello.  Every stream is fp32 when they are not set.
bool nc_ask_rows(net::StageHello& hello, std::string& err);

/// The blocks after the engine's own, wherever they run.
class NcRemoteBlocks {
public:
    virtual ~NcRemoteBlocks() = default;
    /// Puts the blocks at position 0.  `held` names the checkpoints that stay valid; it comes back empty when the blocks
    /// have lost theirs.
    virtual bool reset(std::vector<int64_t>& held, std::string& err) = 0;
    /// Called between two requests: whether the blocks are still as the last call left them.  If not, only reset helps.
    virtual bool ready() = 0;
    /// Saves the blocks' state at position `pos` as checkpoint `id`, a number never used before; the checkpoints that
    /// `held` does not name are dropped.  False with an empty `err`: not saved, and nothing else changed.
    virtual bool save(int64_t id, int pos, const std::vector<int64_t>& held, std::string& err) = 0;
    /// Puts the blocks back to checkpoint `id`, saved at `pos`; those that `held` does not name are dropped.  When it
    /// returns false, only reset helps.
    virtual bool restore(int64_t id, int pos, const std::vector<int64_t>& held) = 0;
    /// Runs the blocks on `T` rows of the tokens `ids` (nullptr for image rows) at position `pos`.  The rows [skip, T)
    /// come back in place.  With `skip` = `T` none do and the call returns while the blocks still run: `rows` must not
    /// change until `settle`, which every other call does first.
    virtual bool forward(const int* ids, int T, int pos, int skip, float* rows, std::string& err) = 0;
    /// Runs the blocks on the `T` rows of a decode window, at most kNcMaxWindow: the last token and the drafted ones
    /// after it.  All of the rows come back in place.  The next call must be `commit`, `reset` or `restore`.
    virtual bool window(const int* ids, int T, int pos, float* rows, std::string& err) = 0;
    /// Keeps the first `n_keep` rows of the last window, 1 or more, and rolls the blocks back to the state after them.
    /// An error in the blocks is reported by the next call.
    virtual bool commit(int n_keep, std::string& err) = 0;
    /// Waits for the rows that are still running.  False with `err` when they failed.
    virtual bool settle(std::string& err) = 0;
};

/// The main process's end of the link.
class NcStageMain : public NcRemoteBlocks {
public:
    NcStageMain(std::string address, const net::StageHello& hello, std::shared_ptr<net::TlsCredentials> cred);
    ~NcStageMain() override;

    /// Links with the worker and resets it.  A worker that does not answer yet is tried for STRATA_REMOTE_CONNECT_S
    /// seconds (180).
    bool connect(std::string& err);

    /// From now on requests wait for the worker: a wait prints `INFO remote_stage_wait=S` every 10 s, and `stop` ends
    /// a wait for a new link or a reset.
    void serve_requests(const std::atomic<bool>* stop);

    /// Resets the worker.  A link found lost is made again first: the worker then holds no checkpoint.
    bool reset(std::vector<int64_t>& held, std::string& err) override;
    bool ready() override;
    bool save(int64_t id, int pos, const std::vector<int64_t>& held, std::string& err) override;
    bool restore(int64_t id, int pos, const std::vector<int64_t>& held) override;

    bool forward(const int* ids, int T, int pos, int skip, float* rows, std::string& err) override;
    bool window(const int* ids, int T, int pos, float* rows, std::string& err) override;
    bool commit(int n_keep, std::string& err) override;
    bool settle(std::string& err) override;

private:
    using Clock = std::chrono::steady_clock;

    /// Marks the time the main process waits for its worker.
    struct Waiting {
        explicit Waiting(NcStageMain& stage);
        ~Waiting();
        NcStageMain& stage;
    };

    bool link(std::string& err);
    bool fail(const std::string& err);
    void say_waits();
    void note_gap();

    const std::string address_;
    const net::StageHello hello_;
    net::StageHello peer_;
    net::StageClient link_;
    net::StageRelay sender_{link_};
    const std::atomic<bool>* stop_ = nullptr;
    std::vector<int64_t> tokens_;
    std::string failed_;
    float* chunk_rows_ = nullptr;
    int chunk_T_ = 0;
    int chunk_skip_ = 0;

    Clock::time_point last_window_{};
    double gap_ms_ = 0.0;
    int gaps_ = 0;

    std::mutex mu_;
    std::condition_variable cv_;
    std::thread wait_lines_;
    Clock::time_point waiting_since_{};
    long long next_line_s_ = 0;
    bool ending_ = false;
};

/// Ends a request with `ERR`.  After a lost link or a stopped wait the process stays, says so before the ERR, and links
/// again at the next request.  After any other error of the stage the process ends here, once `unload` has run or
/// 10 s have passed: the thread that reads stdin cannot be joined while stdin is open.
void nc_request_failed(const std::string& err, const std::function<void()>& unload);

/// What a worker's link needs from its engine.
struct NcWorkerBlocks {
    /// Runs the blocks on `T` rows; `out` receives the rows [skip, T).  With `drafted` a `rollback` may follow.
    std::function<bool(const float* rows, int T, int skip, bool drafted, float* out, std::string& err)> forward;
    /// Rolls the blocks back to the state after the first `n_keep` of the `T` drafted rows they ran last.
    std::function<bool(int T, int n_keep, std::string& err)> rollback;
    std::function<int()> pos;
    std::function<void()> reset;
    /// Copies the running state into `state`, and puts such a copy back at position `pos`.
    std::function<bool(std::vector<uint8_t>& state, std::string& err)> save;
    std::function<bool(const std::vector<uint8_t>& state, int pos, std::string& err)> restore;
    /// Ends the process.  Called when `stop` is set while a main process keeps sending.
    std::function<void()> quit;
};

/// The floats of the buffer nc_serve_stage needs for a worker with this hello.
size_t nc_stage_buffer_floats(const net::StageHello& mine);

/// Serves main processes, one at a time, until `stop` is set.  Returns the process's exit code.  When `blocks` hang the
/// process ends with code 1 after STRATA_WATCHDOG_S seconds (60) without a core::progress_beat.
int nc_serve_stage(const std::string& bind_addr, int port, std::shared_ptr<net::TlsCredentials> cred,
                   const net::StageHello& mine, const NcWorkerBlocks& blocks, float* buffer,
                   const std::atomic<bool>* stop);

}  // namespace strata::nemochonk
