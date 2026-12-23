// engine/src/nemochonk/nc_stage.cpp - see nc_stage.hpp.
#include "nc_stage.hpp"

#include "strata/core/progress.hpp"
#include "strata/core/watchdog_limits.hpp"
#include "strata/net/stage_cards.hpp"
#include "strata/net/stage_ckpt_store.hpp"
#include "strata/program/gpu_fatal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <utility>

namespace strata::nemochonk {

using net::StageHello;
using net::StageRows;
using net::StageStream;

namespace {

double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

/// The numbers of "a,b,c"; false for anything else.
template <class T>
bool parse_list(const std::string& s, std::vector<T>& out) {
    std::stringstream in(s);
    std::string item;
    while (std::getline(in, item, ',')) {
        if (item.empty() || item.size() > 6 || item.find_first_not_of("0123456789") != std::string::npos) return false;
        out.push_back((T)std::atoi(item.c_str()));
    }
    return s.empty() || s.back() != ',';
}

/// FNV-1a, 64 bits, continued from `h`.
uint64_t fnv1a(const char* p, size_t n, uint64_t h) {
    for (size_t i = 0; i < n; ++i) h = (h ^ (unsigned char)p[i]) * 1099511628211ull;
    return h;
}

/// Prints which certificate this PC uses for the link.
void print_credentials(const net::TlsCredentials& cred) {
    std::fprintf(stderr, "strata serve: remote stage: TLS 1.3, this PC is \"%s\" %s, %d certificate%s accepted\n",
                 cred.name().c_str(), net::stage_tls_short(cred.fingerprint()).c_str(), cred.accepted(),
                 cred.accepted() == 1 ? "" : "s");
}

}  // namespace

std::string nc_read_layer_split(const std::string& cuts, const std::string& devices, bool remote_main, int begin,
                                int n_blocks, int& first_remote, int& split_block, std::vector<int>& gpu_ids) {
    std::vector<int64_t> at;
    std::vector<int> devs;
    const bool split_auto = cuts == "auto";
    if (!split_auto && !parse_list(cuts, at)) return "--layer-split needs block numbers: \"" + cuts + "\"";
    if (!parse_list(devices, devs)) return "--split-device needs card numbers: \"" + devices + "\"";
    const char* why = remote_main ? net::main_cards_refusal(at, devs, split_auto, false)
                                  : net::worker_cards_refusal(at, devs, begin, n_blocks, split_auto, false);
    if (why != nullptr) return why;
    if (at.empty()) return devs.empty() ? "" : "--split-device needs --layer-split";
    for (size_t i = 0; i < at.size(); ++i) {
        if (at[i] <= (i > 0 ? at[i - 1] : begin) || at[i] >= n_blocks)
            return "--layer-split needs rising cuts from 1 to " + std::to_string(n_blocks - 1) + ": \"" + cuts + "\"";
    }
    if (remote_main) {
        first_remote = (int)at.back();
        at.pop_back();
    }
    if (at.size() > 1) return "--layer-split divides a PC's blocks over two cards at most";
    gpu_ids = {0};
    if (at.empty()) return "";
    split_block = (int)at[0];
    gpu_ids.push_back(devs[0]);
    return "";
}

std::string nc_card_flags_refusal(const std::string& own, const std::string& pool) {
    if (own.empty() || pool.empty()) return "";
    return own + " does not work with " + pool + ": use --gpu and --layer-split, or --gpu-ids and --split";
}

bool nc_model_hash(const NcGgufDir& gguf, int block, uint64_t& hash, std::string& err) {
    hash = 1469598103934665603ull;
    std::vector<char> buf;
    const auto& paths = gguf.shard_paths();
    for (size_t i = 0; i < paths.size(); ++i) {
        std::error_code ec;
        uint64_t header = std::filesystem::file_size(paths[i], ec);
        for (const auto& [name, t] : gguf.tensors()) {
            if (t.shard_idx == (int)i) header = std::min(header, t.file_offset);
        }
        buf.resize(ec ? 0 : (size_t)header);
        std::ifstream f(paths[i], std::ios::binary);
        if (ec || !f.read(buf.data(), (std::streamsize)buf.size())) {
            err = "cannot read the header of " + paths[i];
            return false;
        }
        hash = fnv1a(buf.data(), buf.size(), hash);
    }
    const std::string prefix = "blk." + std::to_string(block) + ".";
    std::map<std::string, uint64_t> tensors;
    for (const auto& [name, t] : gguf.tensors()) {
        if (name.rfind(prefix, 0) == 0) tensors[name] = std::min<uint64_t>(t.nbytes, 4096);
    }
    for (const auto& [name, bytes] : tensors) {
        buf.resize((size_t)bytes);
        if (!gguf.read_slice(name, 0, buf.data(), buf.size(), err)) return false;
        hash = fnv1a(buf.data(), buf.size(), hash);
    }
    return true;
}

StageHello nc_stage_hello(const NcConfig& cfg, int first_remote, int kv_type, int max_ctx, int chunk,
                          uint64_t model_hash) {
    StageHello h;
    h.n_embd = cfg.dim;
    h.hc = cfg.num_residuals;
    h.n_layers = cfg.num_blocks();
    h.n_expert = cfg.num_experts;
    h.layer_begin = first_remote;
    h.max_t = kNcMaxWindow;
    h.kv_type = kv_type;
    h.max_context = max_ctx;
    h.chunk = chunk;
    h.handoff_floats = (int64_t)cfg.num_residuals * cfg.dim;
    h.pack_hash = model_hash;
    h.ckpt_max = kNcMaxCheckpointParts;
    std::snprintf(h.build, sizeof h.build, "strata-nemochonk remote-stage");
    return h;
}

bool nc_ask_rows(StageHello& hello, std::string& err) {
    StageRows formats[3] = {StageRows::F32, StageRows::F32, StageRows::F32};
    const char* names[3] = {"STRATA_REMOTE_ROWS_WINDOW", "STRATA_REMOTE_ROWS_PROMPT", "STRATA_REMOTE_ROWS_DRAFT"};
    for (int i = 0; i < 3; ++i) {
        const char* name = names[i];
        const char* v = std::getenv(name);
        if (v == nullptr || *v == '\0') v = std::getenv(name = "STRATA_REMOTE_ROWS");
        if (v == nullptr || *v == '\0' || net::stage_rows_parse(v, formats[i])) continue;
        err = std::string(name) + "=" + v + ": expected fp32 or bf16";
        return false;
    }
    net::stage_rows_ask(hello, formats[0], formats[1], formats[2]);
    return true;
}

// ---- the main process's end

NcStageMain::NcStageMain(std::string address, const StageHello& hello, std::shared_ptr<net::TlsCredentials> cred)
    : address_(std::move(address)), hello_(hello) {
    print_credentials(*cred);
    link_.set_credentials(std::move(cred));
}

NcStageMain::~NcStageMain() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        ending_ = true;
    }
    cv_.notify_all();
    if (wait_lines_.joinable()) wait_lines_.join();
}

NcStageMain::Waiting::Waiting(NcStageMain& s) : stage(s) {
    std::lock_guard<std::mutex> lk(stage.mu_);
    stage.waiting_since_ = Clock::now();
    stage.next_line_s_ = 10;
}

NcStageMain::Waiting::~Waiting() {
    std::lock_guard<std::mutex> lk(stage.mu_);
    stage.waiting_since_ = {};
}

/// The thread that prints the wait lines.  It prints under the lock that ends a wait, so no line comes after the wait.
void NcStageMain::say_waits() {
    std::unique_lock<std::mutex> lk(mu_);
    while (!cv_.wait_for(lk, std::chrono::seconds(1), [this] { return ending_; })) {
        if (waiting_since_ == Clock::time_point{}) continue;
        const long long s = std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - waiting_since_).count();
        if (s < next_line_s_) continue;
        next_line_s_ = s + 10;
        std::printf("INFO remote_stage_wait=%lld\n", s);
        std::fflush(stdout);
    }
}

void NcStageMain::serve_requests(const std::atomic<bool>* stop) {
    stop_ = stop;
    if (!wait_lines_.joinable()) wait_lines_ = std::thread([this] { say_waits(); });
}

/// Links with the worker and resets it, trying again while nothing answers; `err` is empty once it has linked.
bool NcStageMain::link(std::string& err) {
    const char* v = std::getenv("STRATA_REMOTE_CONNECT_S");
    const int wait_s = v != nullptr && *v != '\0' ? std::max(0, std::atoi(v)) : 180;
    const Clock::time_point t0 = Clock::now();
    const auto stopped = [this] { return stop_ != nullptr && stop_->load(); };
    for (bool said = false;;) {
        const double spent = ms_since(t0) / 1000.0;
        const int left = wait_s > 0 ? std::min(net::io_timeout_s(), std::max(1, (int)std::ceil(wait_s - spent))) : 0;
        link_.close();
        if (link_.connect(address_, hello_, peer_, err, left, stop_) && link_.reset({}, err, stop_)) break;
        if (stopped() || !net::stage_link_lost(err) || ms_since(t0) / 1000.0 + 2 > wait_s) return false;
        if (!said) {
            std::fprintf(stderr, "strata serve: remote stage: waiting for the worker at %s (%s), up to %d s "
                                 "(STRATA_REMOTE_CONNECT_S)\n", address_.c_str(), err.c_str(), wait_s);
            std::fflush(stderr);
            said = true;
        }
        for (int i = 0; i < 8 && !stopped(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(250));
    }
    err.clear();
    return true;
}

bool NcStageMain::connect(std::string& err) {
    if (!link(err)) return false;
    std::fprintf(stderr, "strata serve: remote stage %s: layers %d-%d there (prompt chunk %lld, context %lld, rows %s; "
                         "prompt rows %s out, %s back; %s)\n", address_.c_str(), peer_.layer_begin, peer_.n_layers - 1,
                 (long long)peer_.chunk, (long long)peer_.max_context,
                 net::stage_rows_name(link_.rows(StageStream::Window)),
                 net::stage_rows_name(link_.rows(StageStream::Prompt)),
                 net::stage_rows_name(link_.rows(StageStream::Draft)), link_.tls_peer().c_str());
    std::fflush(stderr);
    return true;
}

/// Keeps the error that ended the worker's session: every call returns it until a reset links again.  Returns false.
bool NcStageMain::fail(const std::string& err) {
    failed_ = err;
    return false;
}

bool NcStageMain::ready() {
    std::string err;
    return settle(err) && (link_.alive(err) || fail(err));
}

bool NcStageMain::reset(std::vector<int64_t>& held, std::string& err) {
    const bool up = ready();
    const Waiting waiting(*this);
    last_window_ = {};
    if (up && link_.reset(held, err, stop_)) return true;
    held.clear();
    if (!up) err = failed_;
    if (!net::stage_link_lost(err)) return false;
    const std::string lost = err, prefix = "remote stage: ";
    if (!link(err)) {
        err = lost + "; connecting again: " + (err.rfind(prefix, 0) == 0 ? err.substr(prefix.size()) : err);
        return false;
    }
    failed_.clear();
    std::fprintf(stderr, "strata serve: remote stage: the link to %s was lost (%s): connected again\n",
                 address_.c_str(), lost.c_str());
    std::fflush(stderr);
    return true;
}

bool NcStageMain::save(int64_t id, int pos, const std::vector<int64_t>& held, std::string& err) {
    if (!settle(err)) return false;
    const Waiting waiting(*this);
    bool stored = false;
    if (!link_.ckpt_save(id, pos, held, stored, err)) return fail(err);
    std::fprintf(stderr, stored ? "strata serve: remote stage: checkpoint %lld at %d tokens saved on the worker\n"
                                : "strata serve: the remote stage did not store checkpoint %lld at %d tokens\n",
                 (long long)id, pos);
    return stored;
}

bool NcStageMain::restore(int64_t id, int pos, const std::vector<int64_t>& held) {
    std::string err;
    bool missing = false;
    const bool up = settle(err);
    const Waiting waiting(*this);
    if (up && link_.ckpt_restore(id, pos, held, missing, err, stop_)) {
        std::fprintf(stderr, "strata serve: remote stage: checkpoint %lld at %d tokens restored on the worker\n",
                     (long long)id, pos);
        return true;
    }
    std::fprintf(stderr, "strata serve: remote stage: checkpoint %lld at %d tokens is not restored (%s)\n", (long long)id,
                 pos, err.c_str());
    return missing || net::stage_wait_cancelled(err) ? false : fail(err);
}

/// Adds the time since the last window's reply to the sum and prints it every 64 windows.  A gap of a second or more
/// is between two requests and is not counted.
void NcStageMain::note_gap() {
    if (!nc_remote_timing() || last_window_ == Clock::time_point{}) return;
    const double ms = ms_since(last_window_);
    if (ms >= 1000.0) return;
    gap_ms_ += ms;
    if (++gaps_ % 64 != 0) return;
    std::fprintf(stderr, "strata remote: main process between windows %.2f ms each (64 windows: head, sampling, layers "
                         "0-%d)\n", gap_ms_ / 64, hello_.layer_begin - 1);
    gap_ms_ = 0.0;
}

/// Reads the reply to the last prompt chunk, unless that is done (`chunk_T_` is 0).
bool NcStageMain::settle(std::string& err) {
    if (!failed_.empty()) {
        err = failed_;
        return false;
    }
    if (chunk_T_ == 0) return true;
    const Waiting waiting(*this);
    const int T = std::exchange(chunk_T_, 0);
    return (sender_.wait(err) && link_.prefill_recv(chunk_rows_, (size_t)hello_.handoff_floats, T, chunk_skip_, err)) ||
           fail(err);
}

bool NcStageMain::forward(const int* ids, int T, int pos, int skip, float* rows, std::string& err) {
    const size_t row = (size_t)hello_.handoff_floats;
    if (!settle(err)) return false;
    if (T > 1 || skip == T) {
        last_window_ = {};
        tokens_.assign((size_t)T, -1);
        if (ids != nullptr) std::copy(ids, ids + T, tokens_.begin());
        if (!sender_.send(tokens_.data(), T, pos, 0, rows, row, skip, err)) return fail(err);
        chunk_rows_ = rows;
        chunk_T_ = T;
        chunk_skip_ = skip;
        return skip == T || settle(err);
    }
    return window(ids, T, pos, rows, err) && commit(T, err);
}

bool NcStageMain::window(const int* ids, int T, int pos, float* rows, std::string& err) {
    if (!settle(err)) return false;
    note_gap();
    std::vector<int32_t> tokens((size_t)T, -1);
    if (ids != nullptr) std::copy(ids, ids + T, tokens.begin());
    const size_t floats = (size_t)T * (size_t)hello_.handoff_floats;
    const Waiting waiting(*this);
    const bool ok = link_.run(T, tokens.data(), pos, rows, floats, rows, floats, err);
    last_window_ = Clock::now();
    return ok || fail(err);
}

bool NcStageMain::commit(int n_keep, std::string& err) {
    return settle(err) && (link_.commit(n_keep, err) || fail(err));
}

void nc_request_failed(const std::string& err, const std::function<void()>& unload) {
    const bool stage = err.rfind("remote stage", 0) == 0;
    const bool kept = stage && (net::stage_link_lost(err) || net::stage_wait_cancelled(err));
    if (kept)
        std::fprintf(stderr, "strata serve: %s: the request ends, the engine stays and the next request connects "
                             "again\n", err.c_str());
    std::printf("%sERR %s\n", kept ? "INFO remote_stage_kept=1\n" : "", err.c_str());
    std::fflush(stdout);
    if (!stage || kept) return;
    std::thread([] {
        std::this_thread::sleep_for(std::chrono::seconds(10));
        std::_Exit(1);
    }).detach();
    unload();
    std::_Exit(1);
}

// ---- the worker's end

namespace {

/// Marks the time this worker's blocks work on a message.
struct Busy {
    Busy() { core::progress().busy.store(true); }
    ~Busy() {
        core::progress_beat();
        core::progress().busy.store(false);
    }
};

/// Starts the thread that ends a worker whose blocks work on a message without finishing one of them for STRATA_WATCHDOG_S
/// seconds (60; 0: never), as the Flash Next worker's watchdog does.  Nothing else ends a card call that never returns.
void start_watchdog() {
    bool bad = false;
    const int limit = core::watchdog_seconds(std::getenv("STRATA_WATCHDOG_S"), 60, &bad);
    if (bad) std::fprintf(stderr, "strata serve: STRATA_WATCHDOG_S is not a whole number of seconds (0 to 604800): using 60 s\n");
    if (limit == 0) return;
    std::thread([limit] {
        const core::Progress& p = core::progress();
        uint64_t last = p.beats.load();
        for (auto since = std::chrono::steady_clock::now();;) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            const uint64_t beats = p.beats.load();
            if (!p.busy.load() || beats != last) {
                last = beats;
                since = std::chrono::steady_clock::now();
            } else if (ms_since(since) >= limit * 1000.0) {
                std::fprintf(stderr, "strata serve: stage worker: no progress for %d s (STRATA_WATCHDOG_S): ending\n", limit);
                std::fflush(stderr);
                std::_Exit(1);
            }
        }
    }).detach();
}

}  // namespace

size_t nc_stage_buffer_floats(const StageHello& mine) {
    return 2 * (size_t)(mine.max_t + 2 * mine.chunk) * (size_t)mine.handoff_floats;
}

int nc_serve_stage(const std::string& bind_addr, int port, std::shared_ptr<net::TlsCredentials> cred,
                   const StageHello& mine, const NcWorkerBlocks& blocks, float* buffer,
                   const std::atomic<bool>* stop) {
    const size_t row = (size_t)mine.handoff_floats;
    net::StageBuffers buf;
    buf.handoff_floats = buf.pf_row_floats = mine.handoff_floats;
    buf.run_floats = (size_t)mine.max_t * row;
    buf.pf_floats = (size_t)mine.chunk * row;
    buf.run_in = buffer;
    buf.run_out = buf.run_in + buf.run_floats;
    buf.pf_in[0] = buf.run_out + buf.run_floats;
    buf.pf_in[1] = buf.pf_in[0] + buf.pf_floats;
    buf.pf_out[0] = buf.pf_in[1] + buf.pf_floats;
    buf.pf_out[1] = buf.pf_out[0] + buf.pf_floats;

    net::StageCkptStore parts;
    int uncommitted = 0;
    bool needs_reset = false;
    double own_ms = 0.0;
    int windows = 0;
    const auto pass = [&](const float* rows, int64_t T, int64_t skip, int64_t pos0, bool drafted, float* out,
                          std::string& err) {
        const Busy busy;
        if (stop->load()) blocks.quit();
        if (needs_reset) err = "this worker needs a reset first: an earlier pass failed or the connection is new";
        else if (uncommitted > 0) err = "the last window has no commit";
        else if (pos0 != blocks.pos())
            err = "the main process is at position " + std::to_string(pos0) + ", this worker is at " +
                  std::to_string(blocks.pos());
        else if (pos0 + T > mine.max_context)
            err = std::to_string(T) + " rows at position " + std::to_string(pos0) + " do not fit this worker's context (" +
                  std::to_string(mine.max_context) + ")";
        if (!err.empty()) return false;
        needs_reset = !blocks.forward(rows, (int)T, (int)skip, drafted, out, err);
        return !needs_reset;
    };

    net::StageHandlers h;
    h.hello = [&](const StageHello& theirs, StageHello& reply, std::string& err) {
        reply = mine;
        if (theirs.protocol != net::kStageProtocol) return true;
        if (theirs.chunk > mine.chunk)
            err = "the main process reads prompts in chunks of " + std::to_string(theirs.chunk) +
                  " tokens, this worker's chunk is " + std::to_string(mine.chunk) + " (start it with --prefill " +
                  std::to_string(theirs.chunk) + ")";
        else if (theirs.max_context > mine.max_context || theirs.max_t > mine.max_t)
            err = "the main process's context (" + std::to_string(theirs.max_context) + ") or window (" +
                  std::to_string(theirs.max_t) + ") is larger than this worker's (" + std::to_string(mine.max_context) +
                  ", " + std::to_string(mine.max_t) + ")";
        else if (theirs.ckpt_max > mine.ckpt_max)
            err = "this worker keeps " + std::to_string(mine.ckpt_max) + " conversation checkpoints, the main process " +
                  std::to_string(theirs.ckpt_max);
        reply.chunk = theirs.chunk;
        return err.empty();
    };
    h.disconnected = [&] {
        parts.clear();
        needs_reset = true;
    };
    h.reset = [&](const std::vector<int64_t>& held, std::string&) {
        const Busy busy;
        blocks.reset();
        parts.prune(held);
        uncommitted = 0;
        needs_reset = false;
        return true;
    };
    h.ckpt_save = [&](int64_t id, int64_t L, const std::vector<int64_t>& held, std::string& err) {
        const Busy busy;
        if (needs_reset || uncommitted > 0 || L != blocks.pos()) {
            err = "a checkpoint at " + std::to_string(L) + ": this worker is at " + std::to_string(blocks.pos()) +
                  (needs_reset ? " and needs a reset first" : uncommitted > 0 ? " with a window that has no commit" : "");
            return -1;
        }
        if (parts.size_after(id, held) > (size_t)mine.ckpt_max) return 0;
        net::StageCkptStore::Part part;
        part.L = L;
        if (!blocks.save(part.state.gdn, err)) return -1;
        parts.put(id, std::move(part), held);
        return 1;
    };
    h.ckpt_restore = [&](int64_t id, int64_t L, const std::vector<int64_t>& held, std::string& err) {
        const Busy busy;
        const auto* part = parts.find(id);
        if (part == nullptr) err = net::kStageCkptMissing + std::to_string(id);
        else if (needs_reset) err = "this worker needs a reset first: an earlier pass failed or the connection is new";
        else if (part->L != L)
            err = "checkpoint " + std::to_string(id) + " was saved at " + std::to_string(part->L) + ", not at " +
                  std::to_string(L);
        if (!err.empty()) return false;
        needs_reset = !blocks.restore(part->state.gdn, (int)L, err);
        if (needs_reset) return false;
        uncommitted = 0;
        parts.prune(held);
        return true;
    };
    h.run = [&](int T, const int32_t*, int64_t pos0, std::string& err) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!pass(buf.run_in, T, 0, pos0, T > 1, buf.run_out, err)) return false;
        uncommitted = T;
        own_ms += ms_since(t0);
        if (++windows % 64 == 0) {
            if (nc_remote_timing())
                std::fprintf(stderr, "strata stage worker: windows: own layers %.2f ms each (64 windows)\n", own_ms / 64);
            own_ms = 0.0;
        }
        return true;
    };
    h.commit = [&](int n_keep, std::string& err) {
        const Busy busy;
        const int T = std::exchange(uncommitted, 0);
        if (needs_reset || n_keep < 1 || n_keep > T) {
            err = "a commit of " + std::to_string(n_keep) + " rows after a window of " + std::to_string(T);
            needs_reset = true;
        } else if (n_keep < T) {
            needs_reset = !blocks.rollback(T, n_keep, err);
        }
        return !needs_reset;
    };
    h.prefill = [&](const int64_t*, int64_t T, int64_t pos0, int64_t, int64_t skip, const float* rows_in,
                    float* rows_out, std::string& err) {
        return pass(rows_in, T, skip, pos0, false, rows_out + (size_t)skip * row, err);
    };

    h.failed = [](const std::string& err) {
        if (!program::worker_fatal_text(err)) return;
        std::fprintf(stderr, "strata serve: stage worker: fatal GPU error (%s): ending\n", err.c_str());
        std::fflush(stderr);
        std::_Exit(3);
    };

    start_watchdog();
    print_credentials(*cred);
    std::fprintf(stderr, "strata serve: stage worker: layers %d-%d, no head, prompt chunk %lld, port %d\n",
                 mine.layer_begin, mine.n_layers - 1, (long long)mine.chunk, port);
    std::fflush(stderr);
    net::StageStats stats;
    return net::serve_stage(bind_addr, port, std::move(cred), h, buf, stats, stop);
}

}  // namespace strata::nemochonk
