// engine/src/nemochonk/nc_stage_test.cpp - the split over two PCs (nc_stage.hpp) without a card.  The main process and the
// worker run as processes of their own over loopback, with the real link, handlers and endings around small stand-ins for
// the blocks: the worker adds up the rows it was given, so an answer is only right when every row arrived once, in order
// and after a reset.
#include "nc_stage.hpp"
#include "strata/core/progress.hpp"

#include <algorithm>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <numeric>
#include <random>
#include <sstream>
#include <utility>

#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

using namespace strata::nemochonk;
namespace net = strata::net;

namespace {

constexpr int kCut = 2, kContext = 4096, kChunk = 8, kBadToken = 5000, kHangToken = 5001, kFaultToken = 5002, kSlowToken = 6000;
constexpr int kHangSave = 701, kHangRestore = 702, kHangRollback = 703;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %-90s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    std::fflush(stdout);
    if (!ok) ++g_fail;
}

bool contains(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

/// The hello of a model with four blocks and rows of six floats.
net::StageHello hello_of(int cut, int chunk, uint64_t hash) {
    NcConfig cfg;
    cfg.dim = 2;
    cfg.num_residuals = 3;
    cfg.num_experts = 4;
    cfg.blocks.resize(4);
    return nc_stage_hello(cfg, cut, 0, kContext, chunk, hash);
}

/// The key of this PC, from STRATA_STAGE_TLS.
std::shared_ptr<net::TlsCredentials> key() {
    std::string err;
    auto cred = net::TlsCredentials::load(net::stage_tls_dir(), err);
    if (!cred) std::fprintf(stderr, "%s\n", err.c_str());
    return cred;
}

/// The answer to a prompt 1..prompt: each token is the sum of all tokens so far, modulo 1000.
std::vector<int> expected(int prompt, int n) {
    std::vector<int> out;
    int sum = prompt * (prompt + 1) / 2 % 1000;
    for (int i = 0; i < n; ++i) {
        out.push_back(sum);
        sum = (sum + sum) % 1000;
    }
    return out;
}

// ---- the two child processes

std::atomic<bool> g_stop{false};

/// `worker PORT`: serves blocks that add up their rows; the row of kBadToken fails, that of kFaultToken as on a dead GPU, that of kSlowToken takes 50 ms, that of
/// kHangToken makes progress for 6 s and then never returns.  Saving the sum kHangSave and restoring the sum kHangRestore
/// never return either, nor does a rollback to the sum kHangRollback.
int worker_child(int port) {
    std::signal(SIGTERM, [](int) { g_stop = true; });
    const net::StageHello hello = hello_of(kCut, kChunk, 1);
    std::vector<float> buffer(nc_stage_buffer_floats(hello));
    const size_t row = (size_t)hello.handoff_floats;
    int pos = 0, sum = 0;
    std::vector<int> history;
    NcWorkerBlocks blocks;
    blocks.forward = [&](const float* rows, int T, int skip, bool drafted, float* out, std::string& err) {
        history.clear();
        for (int t = 0; t < T; ++t) {
            const float* in = rows + (size_t)t * row;
            if ((int)in[0] == kSlowToken) std::this_thread::sleep_for(std::chrono::milliseconds(50));
            if ((int)in[0] == kBadToken) {
                err = "this worker's own error";
                return false;
            }
            if ((int)in[0] == kFaultToken) {
                err = "CUDA error at nc_engine.cu:1: unspecified launch failure";
                return false;
            }
            for (int s = 0; (int)in[0] == kHangToken; ++s) {
                if (s < 6) strata::core::progress_beat();
                std::this_thread::sleep_for(std::chrono::seconds(1));
            }
            sum = (sum + (int)in[row - 1]) % 1000;
            if (drafted) history.push_back(sum);
            if (t >= skip) std::fill_n(out + (size_t)(t - skip) * row, row, (float)sum);
        }
        pos += T;
        return true;
    };
    blocks.rollback = [&](int T, int n_keep, std::string& err) {
        if ((int)history.size() != T) {
            err = "no history";
            return false;
        }
        sum = history[(size_t)n_keep - 1];
        while (sum == kHangRollback) std::this_thread::sleep_for(std::chrono::seconds(1));
        pos -= T - n_keep;
        return true;
    };
    blocks.pos = [&] { return pos; };
    blocks.reset = [&] { pos = sum = 0; };
    blocks.save = [&](std::vector<uint8_t>& state, std::string&) {
        while (sum == kHangSave) std::this_thread::sleep_for(std::chrono::seconds(1));
        state.resize(sizeof sum);
        std::memcpy(state.data(), &sum, sizeof sum);
        return true;
    };
    blocks.restore = [&](const std::vector<uint8_t>& state, int at, std::string&) {
        std::memcpy(&sum, state.data(), sizeof sum);
        while (sum == kHangRestore) std::this_thread::sleep_for(std::chrono::seconds(1));
        pos = at;
        return true;
    };
    const auto unload = [] {
        std::printf("UNLOADED\n");
        std::fflush(stdout);
    };
    blocks.quit = [&unload] {
        unload();
        std::_Exit(0);
    };
    const int rc = nc_serve_stage("127.0.0.1", port, key(), hello, blocks, buffer.data(), &g_stop);
    unload();
    return rc;
}

/// `main ADDR CUT CHUNK HASH`: answers `GEN n prompt` lines from stdin as the engine's serve loop does.  Its own blocks
/// make a row of the token; `LOOK n prompt` also drafts 3 tokens per window, of which 0 to 3 are right in turn; `BAD`
/// sends the token the worker fails on in the first of two prompt chunks, `BADS` does too and never finishes the unload,
/// `HANG` the one it hangs on.
int main_child(const std::string& addr, int cut, int chunk, uint64_t hash) {
    const net::StageHello hello = hello_of(cut, chunk, hash);
    const size_t row = (size_t)hello.handoff_floats;
    NcStageMain stage(addr, hello, key());
    std::string err;
    if (!stage.connect(err)) {
        std::printf("REFUSED %s\n", err.c_str());
        return 1;
    }
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> lines;
    bool eof = false;
    std::atomic<bool> stop{false};
    std::thread reader([&] {
        for (std::string line; std::getline(std::cin, line);) {
            if (line == "STOP") {
                stop = true;
                continue;
            }
            std::lock_guard<std::mutex> lk(mu);
            lines.push_back(line);
            cv.notify_all();
        }
        std::lock_guard<std::mutex> lk(mu);
        eof = true;
        cv.notify_all();
    });
    stage.serve_requests(&stop);
    std::printf("READY\n");
    std::fflush(stdout);
    std::string line;
    const auto unload = [&line] {
        while (line == "BADS") std::this_thread::sleep_for(std::chrono::seconds(1));
        std::printf("UNLOADED\n");
        std::fflush(stdout);
    };
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return !lines.empty() || eof; });
            if (lines.empty()) break;
            line = lines.front();
            lines.pop_front();
        }
        stop = false;
        int n = 0, prompt = 0, pos = 0;
        std::istringstream(line.substr(4)) >> n >> prompt;
        std::vector<int> ids((size_t)prompt);
        std::iota(ids.begin(), ids.end(), 1);
        if (line.rfind("BAD", 0) == 0 || line == "HANG") {
            ids.assign((size_t)hello.chunk + 1, 1);
            ids[0] = line == "HANG" ? kHangToken : kBadToken;
        }
        std::vector<float> buffers[2];
        for (auto& b : buffers) b.resize((size_t)hello.chunk * row);
        bool last = true;
        std::vector<int64_t> held;
        bool ok = stage.reset(held, err) && err.empty();
        const auto pass = [&](const int* t, int T) {
            std::vector<float>& rows = buffers[(size_t)(pos / hello.chunk) % 2];
            for (int i = 0; i < T; ++i) std::fill_n(rows.begin() + (std::ptrdiff_t)((size_t)i * row), row, (float)t[i]);
            ok = stage.forward(t, T, pos, last ? T - 1 : T, rows.data(), err);
            pos += T;
            return (int)rows[(size_t)(T - 1) * row];
        };
        int next = 0;
        for (size_t at = 0; ok && at < ids.size(); at += (size_t)hello.chunk) {
            last = at + (size_t)hello.chunk >= ids.size();
            next = pass(ids.data() + at, (int)std::min(ids.size() - at, (size_t)hello.chunk));
        }
        const auto write = [&](int i) {
            if (i >= n) return;
            std::printf("T %d\n", next);
            std::fflush(stdout);
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        };
        int windows = 0;
        const auto draft = [&](int& i) {
            int ids4[4] = {next};
            for (int t = 1; t < 4; ++t) ids4[t] = (2 * ids4[t - 1] + (t > windows % 4 ? 1 : 0)) % 1000;
            std::vector<float>& rows = buffers[0];
            for (int t = 0; t < 4; ++t) std::fill_n(rows.begin() + (std::ptrdiff_t)((size_t)t * row), row, (float)ids4[t]);
            if (!stage.window(ids4, 4, pos, rows.data(), err)) return false;
            ++windows;
            int kept = 0;
            do {
                next = (int)rows[(size_t)kept++ * row];
                if (kept < 4 && ids4[kept] == next) write(++i);
            } while (kept < 4 && ids4[kept] == next);
            pos += kept;
            return stage.commit(kept, err);
        };
        for (int i = 0; ok && i < n; ++i) {
            write(i);
            if (line.rfind("LOOK", 0) == 0) ok = draft(i);
            else next = pass(&next, 1);
        }
        if (!ok) nc_request_failed(err, unload);
        else std::printf("DONE\n");
        std::fflush(stdout);
        err.clear();
    }
    reader.join();
    return 0;
}

// ---- the test's side

std::string g_self, g_dir;

/// A child process: its stdin is a pipe that stays open, its output goes to a file.
class Child {
public:
    explicit Child(std::vector<std::string> args) {
        static int count = 0;
        log_ = g_dir + "/child-" + std::to_string(++count) + ".txt";
        int in[2] = {-1, -1};
        if (::pipe(in) != 0) return;
        ::fcntl(in[1], F_SETFD, FD_CLOEXEC);
        const int out = ::open(log_.c_str(), O_CREAT | O_WRONLY | O_APPEND, 0600);
        args.insert(args.begin(), g_self);
        std::vector<char*> argv;
        for (std::string& a : args) argv.push_back(a.data());
        argv.push_back(nullptr);
        pid_ = ::fork();
        if (pid_ == 0) {
            ::dup2(in[0], 0);
            ::dup2(out, 1);
            ::dup2(out, 2);
            ::execv(g_self.c_str(), argv.data());
            ::_exit(127);
        }
        ::close(in[0]);
        ::close(out);
        in_ = in[1];
    }
    ~Child() {
        signal(SIGKILL);
        (void)ended(5);
        ::close(in_);
    }
    Child(const Child&) = delete;
    Child& operator=(const Child&) = delete;

    void send(const std::string& line) {
        const std::string s = line + "\n";
        if (::write(in_, s.data(), s.size()) != (ssize_t)s.size()) std::printf("  (a child took no input)\n");
    }
    void end_input() {
        ::close(in_);
        in_ = -1;
    }
    void signal(int s) {
        if (pid_ > 0 && !over_) ::kill(pid_, s);
    }
    std::string output() const {
        std::ifstream f(log_);
        return {std::istreambuf_iterator<char>(f), {}};
    }
    /// Waits up to `seconds` until the output has `part` for the `times`th time.
    bool says(const std::string& part, double seconds, int times = 1) const {
        return within(seconds, [&] {
            const std::string s = output();
            size_t at = 0;
            for (int i = 0; i < times; ++i, ++at)
                if ((at = s.find(part, at)) == std::string::npos) return false;
            return true;
        });
    }
    /// Waits up to `seconds` until the process is gone; `code` is its exit code, 128 and up for a signal.
    bool ended(double seconds) {
        return within(seconds, [&] {
            int st = 0;
            if (over_ || ::waitpid(pid_, &st, WNOHANG) != pid_) return over_;
            code = WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
            return over_ = true;
        });
    }
    /// The last request's tokens: those after the second-last READY, DONE or ERR.
    std::vector<int> last_answer() const {
        std::vector<int> now, last;
        std::istringstream in(output());
        for (std::string line; std::getline(in, line);) {
            if (line.rfind("T ", 0) == 0) now.push_back(std::atoi(line.c_str() + 2));
            if (line == "DONE" || line.rfind("ERR ", 0) == 0) last = std::exchange(now, {});
        }
        return last;
    }

    int code = -1;

private:
    template <class F>
    static bool within(double seconds, F&& ok) {
        const auto t0 = std::chrono::steady_clock::now();
        while (!ok()) {
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > seconds) return false;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return true;
    }

    std::string log_;
    pid_t pid_ = -1;
    int in_ = -1;
    bool over_ = false;
};

std::string g_port;

std::unique_ptr<Child> start_worker() {
    auto w = std::make_unique<Child>(std::vector<std::string>{"worker", g_port});
    return w->says("listening on", 10) ? std::move(w) : nullptr;
}

std::unique_ptr<Child> start_main(int cut = kCut, int chunk = kChunk, int hash = 1) {
    return std::make_unique<Child>(std::vector<std::string>{"main", "127.0.0.1:" + g_port, std::to_string(cut),
                                                            std::to_string(chunk), std::to_string(hash)});
}

/// The flags --layer-split and --split-device, for a main process, a worker and a PC alone.
void test_layer_split() {
    struct Case {
        const char *cuts, *devices;
        bool remote;
        int begin, first_remote, split;
        std::vector<int> cards;
        const char* why;
    };
    const Case cases[] = {
        {"23", "0", true, 0, 23, -1, {0}, ""},
        {"1", "0", true, 0, 1, -1, {0}, ""},
        {"39", "0", true, 0, 39, -1, {0}, ""},
        {"8,23", "1", true, 0, 23, 8, {0, 1}, ""},
        {"30", "1", false, 23, 23, 30, {0, 1}, ""},
        {"", "", false, 23, 23, -1, {7}, ""},
        {"40", "0", true, 0, 0, -1, {}, "rising cuts from 1 to 39"},
        {"0", "0", true, 0, 0, -1, {}, "rising cuts from 1 to 39"},
        {"23,8", "1", true, 0, 0, -1, {}, "rising cuts"},
        {"8", "1", true, 0, 0, -1, {}, "--remote-stage needs"},
        {"", "", true, 0, 0, -1, {}, "--remote-stage needs"},
        {"4,8,23", "1,2", true, 0, 0, -1, {}, "two cards at most"},
        {"22", "1", false, 23, 0, -1, {}, "inside its own layers"},
        {"8x", "0", true, 0, 0, -1, {}, "needs block numbers"},
        {"auto", "0", true, 0, 0, -1, {}, "auto does not work"},
    };
    for (const Case& c : cases) {
        int first_remote = c.begin, split = -1;
        std::vector<int> cards{7};
        const std::string why =
            nc_read_layer_split(c.cuts, c.devices, c.remote, c.begin, 40, first_remote, split, cards);
        const bool right = c.why[0] != '\0' ? contains(why, c.why)
                                            : why.empty() && first_remote == c.first_remote && split == c.split &&
                                                  cards == c.cards;
        check(right, std::string("--layer-split \"") + c.cuts + "\" --split-device \"" + c.devices + "\"" +
                         (c.remote ? " --remote-stage" : "") + (why.empty() ? "" : ": refused"));
    }
}

/// The two ways to name the cards, which one start cannot mix.
void test_card_flags() {
    check(contains(nc_card_flags_refusal("--gpu-ids", "--layer-split"), "--gpu-ids does not work with --layer-split"),
          "--gpu-ids beside --layer-split: refused");
    check(nc_card_flags_refusal("--split", "").empty() && nc_card_flags_refusal("", "--gpu").empty(), "either way alone is not");
}

/// The limits on the rows of one engine pass.
void test_rows_fit() {
    check(nc_rows_fit(6, 0, true, 0, 64, 1024) && !nc_rows_fit(7, 0, true, 0, 64, 1024), "a drafted window has 6 rows at most");
    check(nc_rows_fit(64, 64, false, 960, 64, 1024) && !nc_rows_fit(65, 0, false, 0, 64, 1024) &&
              !nc_rows_fit(64, 0, false, 961, 64, 1024), "a prompt chunk fits the chunk and the context");
}

/// A GGUF with one F32 tensor of 2,048 values in each of blocks 0 and 1, filled with `a` and `b`.
std::string write_gguf(const std::string& name, float a, float b) {
    const std::string path = g_dir + "/" + name + ".gguf";
    std::ofstream f(path, std::ios::binary);
    const auto put = [&f](auto v) { f.write(reinterpret_cast<const char*>(&v), sizeof v); };
    f.write("GGUF", 4);
    put(uint32_t{3});
    put(uint64_t{2});
    put(uint64_t{0});
    for (int b = 0; b < 2; ++b) {
        const std::string tensor = "blk." + std::to_string(b) + ".x";
        put((uint64_t)tensor.size());
        f << tensor;
        put(uint32_t{1});
        put(uint64_t{2048});
        put(uint32_t{0});
        put((uint64_t)b * 8192);
    }
    while (f.tellp() % 32 != 0) f.put('\0');
    for (const float v : {a, b})
        for (int i = 0; i < 2048; ++i) put(v);
    return path;
}

uint64_t hash_of(const std::string& path, int block) {
    NcGgufDir gguf;
    std::string err;
    uint64_t hash = 0;
    if (!gguf.open(path, err) || !nc_model_hash(gguf, block, hash, err)) std::printf("  %s\n", err.c_str());
    return hash;
}

/// The model's fingerprint covers the header and block K, not blocks a worker may lack.
void test_model_hash() {
    const uint64_t whole = hash_of(write_gguf("whole", 1, 2), 1);
    check(whole != 0 && whole == hash_of(write_gguf("part", 0, 2), 1), "a copy without block 0 matches at block 1");
    check(whole != hash_of(write_gguf("other", 1, 3), 1), "another block 1 does not");
}

/// What the worker refuses from a main process that breaks the order of messages.
void test_worker_checks() {
    net::StageHello hello = hello_of(kCut, kChunk, 1), peer;
    std::vector<float> rows((size_t)(kChunk * hello.handoff_floats), 1.0f);
    const std::vector<int64_t> ids((size_t)kChunk, 1);
    const int32_t id = 1;
    const size_t row = (size_t)hello.handoff_floats;
    net::StageClient c;
    c.set_credentials(key());
    std::string err;
    const auto run = [&](int64_t pos) {
        err.clear();
        return c.run(1, &id, pos, rows.data(), row, rows.data(), row, err);
    };
    const auto chunk = [&](int64_t pos) {
        err.clear();
        return c.prefill_send(ids.data(), kChunk, pos, 0, rows.data(), row, 0, err) &&
               c.prefill_recv(rows.data(), row, kChunk, 0, err);
    };
    check(c.connect("127.0.0.1:" + g_port, hello, peer, err, 10) && c.reset({}, err), "a main process is served");
    check(!run(5) && contains(err, "at position 5, this worker is at 0"), "a window at another position: refused");
    check(!chunk(3) && contains(err, "at position 3, this worker is at 0"), "a prompt chunk at another position: refused");
    check(run(0) && !run(1) && contains(err, "has no commit"), "a window before the last one's commit: refused");
    check(c.reset({}, err) && run(0) && c.commit(0, err) && !run(1) && contains(err, "a commit of 0 rows after a window of 1"),
          "a commit of no row: refused at the next message");
    check(c.reset({}, err) && run(0) && c.commit(2, err) && !run(1) && contains(err, "a commit of 2 rows after a window of 1"),
          "a commit of more rows than the window: refused");
    check(c.reset({}, err) && run(0) && c.commit(1, err) && c.commit(1, err) && !run(1) && contains(err, "after a window of 0"),
          "a second commit of the same window: refused");
    check(!run(0) && contains(err, "needs a reset"), "after an error only a reset helps");
    bool ok = c.reset({}, err);
    for (int pos = 0; ok && pos < kContext; pos += kChunk) ok = chunk(pos);
    check(ok && !run(kContext) && contains(err, "do not fit this worker's context"), "a row past the context: refused");
    ok = c.reset({}, err) && run(0) && c.commit(1, err);
    c.close();
    check(ok && c.connect("127.0.0.1:" + g_port, hello, peer, err, 10) && !run(1) && contains(err, "needs a reset"),
          "a new connection that goes on without a reset: refused");
    hello.max_context = kContext + 1;
    c.close();
    check(!c.connect("127.0.0.1:" + g_port, hello, peer, err, 10) && contains(err, "larger than this worker's"),
          "a larger context: refused");
}

/// The main process's end for the checks below: the rows of a token are the token, and the answer is the sum of all
/// tokens the worker has read.
struct Reader {
    explicit Reader(const std::string& addr) : hello(hello_of(kCut, kChunk, 1)), stage(addr, hello, key()) {}

    /// Reads `T` times the token `id`.  Returns the last row's sum, or -1.
    int read(int id, int T) {
        const size_t row = (size_t)hello.handoff_floats;
        const std::vector<int> ids((size_t)T, id);
        rows.assign((size_t)T * row, (float)id);
        err.clear();
        if (!stage.forward(ids.data(), T, pos, T - 1, rows.data(), err)) return -1;
        pos += T;
        return (int)rows.back();
    }
    /// Sends `T` times the token `id` and does not wait for the worker.
    bool send(int id, int T) {
        const std::vector<int> ids((size_t)T, id);
        sent.assign((size_t)T * (size_t)hello.handoff_floats, (float)id);
        err.clear();
        if (!stage.forward(ids.data(), T, pos, T, sent.data(), err)) return false;
        pos += T;
        return true;
    }
    /// Runs the tokens `ids` as one decode window.  Returns the sum of each row, or an empty list on an error.
    std::vector<int> window(const std::vector<int>& ids) {
        const size_t row = (size_t)hello.handoff_floats;
        rows.clear();
        for (const int id : ids) rows.insert(rows.end(), row, (float)id);
        err.clear();
        if (!stage.window(ids.data(), (int)ids.size(), pos, rows.data(), err)) return {};
        std::vector<int> sums;
        for (size_t t = 0; t < ids.size(); ++t) sums.push_back((int)rows[t * row]);
        return sums;
    }
    /// Keeps the first `n_keep` rows of the last window.
    bool commit(int n_keep) {
        pos += n_keep;
        err.clear();
        return stage.commit(n_keep, err);
    }
    bool save(int64_t id, const std::vector<int64_t>& held) {
        err.clear();
        return stage.save(id, pos, held, err);
    }
    bool restore(int64_t id, int at, const std::vector<int64_t>& held) {
        pos = at;
        return stage.restore(id, at, held);
    }
    bool reset(std::vector<int64_t>& held) {
        pos = 0;
        err.clear();
        return stage.reset(held, err);
    }

    const net::StageHello hello;
    NcStageMain stage;
    std::vector<float> rows, sent;
    std::string err;
    int pos = 0;
};

/// Prompt chunks that ask for no row: the main process goes on while the worker runs them.
void test_overlap() {
    Reader m("127.0.0.1:" + g_port);
    std::vector<int64_t> held;
    const auto t0 = std::chrono::steady_clock::now();
    const auto ms = [&t0] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); };
    check(m.stage.connect(m.err) && m.send(1, 8), "a chunk that asks for no row is sent");
    check(m.read(2, 8) == 24, "the next chunk gets its own reply, not the late one");
    const double before = ms();
    check(m.send(kSlowToken, 8) && ms() - before < 200, "a chunk of 400 ms: the main process goes on at once");
    check(m.stage.settle(m.err) && ms() - before >= 400, "and waits for the rest when it asks");
    check(m.send(3, 8) && m.save(1, {1}) && m.send(4, 1) && m.restore(1, 32, {1}) && m.read(1, 1) == 49,
          "a save and a restore read the late reply first");
    check(m.send(5, 8) && m.stage.ready() && m.reset(held) && m.read(7, 1) == 7, "so do the end of a request and a reset");
    check(m.send(kBadToken, 8) && m.read(1, 1) == -1 && contains(m.err, "remote stage (worker): this worker's own error"),
          "an error in such a chunk comes with the next call");
    check(!m.stage.ready() && !m.reset(held) && contains(m.err, "this worker's own error"), "and a reset does not hide it");
}

/// The worker's part of the prefix checkpoints: saved, restored and dropped by the main process's numbers, and gone with
/// the link.
void test_checkpoints(std::unique_ptr<Child>& worker) {
    const std::string addr = "127.0.0.1:" + g_port;
    std::vector<int64_t> held;
    {
        Reader m(addr);
        check(m.stage.connect(m.err) && m.read(1, 8) == 8 && m.save(1, {1}), "checkpoint 1 at 8 rows: saved");
        check(m.read(2, 3) == 14 && m.save(2, {1, 2}) && m.read(5, 1) == 19, "checkpoint 2 at 11 rows: saved");
        check(m.restore(1, 8, {1, 2}) && m.read(3, 1) == 11, "back to checkpoint 1: the sum goes on from there");
        check(m.restore(2, 11, {2}) && m.read(1, 2) == 16, "on to checkpoint 2, dropping 1");
        check(m.stage.ready() && !m.restore(1, 8, {2}), "a dropped checkpoint is not restored");
        held = {2};
        check(m.reset(held) && held == std::vector<int64_t>{2} && m.read(4, 2) == 8, "both start from 0 then, and 2 is still held");
        check(m.restore(2, 11, {2}) && m.read(1, 1) == 15, "2 is restored after that");
        held.clear();
        check(m.reset(held) && !m.restore(2, 11, {}), "a reset that names no checkpoint drops them all");
        held.clear();
        bool all = m.reset(held);
        for (int64_t id = 11; id < 11 + kNcMaxCheckpointParts; ++id) {
            held.push_back(id);
            all = all && m.read(1, 1) > 0 && m.save(id, held);
        }
        check(all && !m.save(99, held) && m.err.empty() && m.read(1, 1) == 6, "one more than the worker keeps: not saved, no error");
    }
    {
        net::StageClient c;
        net::StageHello peer;
        c.set_credentials(key());
        std::string err;
        bool missing = false;
        check(c.connect(addr, hello_of(kCut, kChunk, 1), peer, err, 10) && !c.ckpt_restore(11, 1, {11}, missing, err) && missing,
              "another main process gets nothing by the same number, even without a reset");
    }
    Reader m(addr);
    check(m.stage.connect(m.err) && !m.restore(11, 1, {11}), "nor with one");
    held.clear();
    check(m.reset(held) && m.read(1, 8) == 8 && m.save(1, {1}), "it saves its own");
    worker->signal(SIGKILL);
    worker->ended(5);
    worker = start_worker();
    held = {1};
    check(worker && !m.stage.ready(), "worker started again: not ready");
    check(m.reset(held) && held.empty() && m.read(2, 2) == 4, "a reset links again and says that no checkpoint is left");
    check(!m.restore(1, 8, {1}), "the old number is not accepted");
    held = {};
    check(m.reset(held) && m.read(1, 1) == 1 && m.read(kBadToken, 1) == -1 && !m.save(3, {3}) &&
              contains(m.err, "this worker's own error"), "after a failed pass nothing is saved");
    check(!m.stage.ready() && !m.reset(held) && contains(m.err, "this worker's own error"), "and a reset says why");
}

/// Drafted windows: every row comes back, and the worker goes on from the last row that is kept.
void test_windows() {
    using Sums = std::vector<int>;
    Reader m("127.0.0.1:" + g_port);
    std::vector<int64_t> held;
    check(m.stage.connect(m.err) && m.read(1, 8) == 8 && m.window({2, 3, 4}) == Sums{10, 13, 17}, "a window of 3 rows: 3 rows come back");
    check(m.commit(1) && m.window({5, 6}) == Sums{15, 21}, "1 of them kept: the next window goes on after it");
    check(m.commit(2) && m.read(1, 1) == 22, "both kept: so does the next token");
    check(m.window({1, 2, 3, 4, 5, 6}) == Sums{23, 25, 28, 32, 37, 43} && m.commit(4) && m.read(1, 8) == 40,
          "4 of 6 kept: so does a prompt chunk");
    check(m.window({1, 1, 1}).size() == 3 && m.commit(2) && m.save(1, {1}) && m.read(3, 1) == 45, "a checkpoint after a rollback: saved");
    check(m.window({7, 7}).size() == 2 && m.commit(1) && m.restore(1, m.pos - 2, {1}) && m.read(4, 1) == 46, "and restored after another one");
    check(m.window({7, 7}).size() == 2 && m.restore(1, m.pos - 1, {1}) && m.read(5, 1) == 47, "a window without a commit, then a restore");
    held = {1};
    check(m.window({7, 7}).size() == 2 && m.reset(held) && m.read(5, 2) == 10, "a window without a commit, then a reset");
    check(m.window({7, 7}).size() == 2 && m.read(1, 1) == -1 && contains(m.err, "the last window has no commit"),
          "a window without a commit, then a token: refused");
}

/// A link lost between a window and its commit: its rows are dropped, and both ends start from 0 after a reset.
void test_lost_window(std::unique_ptr<Child>& worker) {
    using Sums = std::vector<int>;
    const std::string addr = "127.0.0.1:" + g_port;
    std::vector<int64_t> held;
    const auto restart = [&worker] {
        worker->signal(SIGKILL);
        worker->ended(5);
        worker = start_worker();
        return worker != nullptr;
    };
    {
        Reader m(addr);
        check(m.stage.connect(m.err) && m.read(1, 1) == 1 && m.window({2, 3}) == Sums{3, 6} && restart() && !m.stage.ready(),
              "the worker is lost between a window and its commit");
        check(!m.commit(1) && net::stage_link_lost(m.err), "the commit is refused: the link is lost");
        check(m.reset(held) && m.window({4, 5}) == Sums{4, 9} && m.commit(1) && m.read(1, 1) == 5, "after a reset both start from 0");
        check(m.window({4, 5}).size() == 2 && restart() && !(m.commit(1) && m.read(1, 1) >= 0) && net::stage_link_lost(m.err),
              "lost without anyone looking: the commit or the next token says so");
        check(m.reset(held) && m.read(1, 1) == 1 && m.window({2, 3}).size() == 2, "a reset links again");
    }
    net::StageClient c;
    net::StageHello peer;
    c.set_credentials(key());
    std::string err;
    std::vector<float> row(6, 1.0f);
    const int32_t id = 1;
    check(c.connect(addr, hello_of(kCut, kChunk, 1), peer, err, 10) && c.commit(1, err) &&
              !c.run(1, &id, 2, row.data(), row.size(), row.data(), row.size(), err) && contains(err, "a commit of 1 rows"),
          "another main process cannot commit the last one's window");
    check(c.reset({}, err) && c.run(1, &id, 0, row.data(), row.size(), row.data(), row.size(), err) && row[0] == 1.0f,
          "and starts from 0 after its reset");
}

/// Both ends as processes: refusals, answers, a lost worker, a stopped one and a worker's own error.
void test_processes() {
    std::unique_ptr<Child> worker;
    std::mt19937 rng(std::random_device{}());
    for (int i = 0; i < 8 && !worker; ++i) {
        g_port = std::to_string(20000 + rng() % 12000);
        worker = start_worker();
    }
    check(worker != nullptr, "a worker listens");
    if (!worker) return;

    const struct {
        const char* what;
        int cut, chunk, hash;
        const char* why;
    } wrong[] = {{"another model hash", kCut, kChunk, 2, "the two sides differ"},
                 {"another K", kCut + 1, kChunk, 1, "the two sides differ"},
                 {"a larger prompt chunk", kCut, kChunk * 2, 1, "start it with --prefill 16"}};
    for (const auto& w : wrong) {
        const auto m = start_main(w.cut, w.chunk, w.hash);
        check(m->ended(5) && m->code == 1 && contains(m->output(), "REFUSED remote stage:") && contains(m->output(), w.why),
              std::string(w.what) + ": refused at the start");
    }
    test_worker_checks();
    test_overlap();
    test_checkpoints(worker);
    if (!worker) return;
    test_windows();
    test_lost_window(worker);
    if (!worker) return;

    auto m = start_main();
    check(m->says("READY", 5), "the right main process links with the same worker");
    m->send("GEN 20 21");
    check(m->says("DONE", 5) && m->last_answer() == expected(21, 20), "21 prompt rows in chunks of 8, 20 tokens: the right answer");
    m->send("GEN 3 8");
    check(m->says("DONE", 5, 2) && m->last_answer() == expected(8, 3), "the next request starts from 0");
    m->send("LOOK 30 21");
    check(m->says("DONE", 5, 3) && m->last_answer() == expected(21, 30), "the same with drafted windows, none to all of a window kept");
    m->end_input();
    check(m->ended(5) && m->code == 0, "the main process ends when its input does");
    m = start_main();
    check(m->says("READY", 5), "a second main process links");

    const auto lost = [&](const std::string& what) {
        check(m->says("INFO remote_stage_kept=1\nERR remote stage: ", 5), what + ": kept=1 and ERR within 5 s");
        check(!m->ended(0.3), what + ": the main process stays");
    };
    m->send("GEN 4000 9");
    check(m->says("T ", 5, 3), "an answer is on its way");
    worker->signal(SIGKILL);
    lost("worker killed");
    m->send("GEN 5 9");
    check(m->says("INFO remote_stage_wait=1", 14), "the next request says that it waits after 10 s");
    worker = start_worker();
    check(worker && m->says("DONE", 10) && m->last_answer() == expected(9, 5),
          "worker started again: the same main process answers that request");

    m->send("GEN 4000 9");
    check(m->says("T ", 5, 60) && worker, "another answer is on its way");
    worker->signal(SIGTERM);
    check(worker->ended(5) && worker->code == 0 && worker->says("UNLOADED", 0), "SIGTERM during an answer: the worker unloads and ends");
    check(m->says("INFO remote_stage_kept=1\nERR remote stage: ", 5, 2), "and the main process stays");
    m->send("GEN 5 9");
    const bool waits = m->says("remote stage: waiting for the worker", 10, 2);
    m->send("STOP");
    check(waits && m->says("INFO remote_stage_kept=1\nERR remote stage: ", 2, 3), "STOP ends the wait for the worker");

    worker = start_worker();
    m->send("GEN 5 9");
    check(worker && m->says("DONE", 10, 2) && m->last_answer() == expected(9, 5), "and the request after it is answered");
    worker->signal(SIGTERM);
    check(worker->ended(5) && worker->code == 0, "SIGTERM between two requests: the worker ends");
    worker = start_worker();
    m->send("BAD ");
    check(worker && m->ended(8) && m->code == 1, "a worker's own error: the main process ends with its input still open");
    check(m->says("ERR remote stage (worker): this worker's own error\nUNLOADED\n", 0) && !m->says("ERR ", 0, 5),
          "with ERR first and once, then the unload");
    m = start_main();
    check(m->says("READY", 5), "a third main process links");
    m->send("BADS");
    check(m->ended(15) && m->code == 1, "an unload that hangs does not keep it for 15 s");

    worker = start_worker();
    {
        Reader r("127.0.0.1:" + g_port);
        check(worker && r.stage.connect(r.err) && r.read(kBadToken, 1) == -1 && !worker->ended(1), "a worker's own error does not end it");
    }
    {
        Reader r("127.0.0.1:" + g_port);
        check(worker && r.stage.connect(r.err) && r.read(kFaultToken, 1) == -1 && worker->ended(5) && worker->code == 3,
              "a fatal GPU error does, with exit 3");
        check(contains(r.err, "unspecified launch failure"), "after its error reached the main process");
    }

    worker.reset();
    ::setenv("STRATA_WATCHDOG_S", "3", 1);
    worker = start_worker();
    ::unsetenv("STRATA_WATCHDOG_S");
    m = start_main();
    check(worker && m->says("READY", 5), "a fourth main process links");
    if (!worker) return;
    m->send("HANG");
    check(!worker->ended(5), "a worker whose pass is slow but moves stays past STRATA_WATCHDOG_S");
    check(worker->ended(15) && worker->code == 1, "one whose pass hangs ends");
    check(m->says("INFO remote_stage_kept=1\nERR remote stage: ", 5), "and the main process stays");
    for (const int sum : {kHangSave, kHangRestore, kHangRollback}) {
        ::setenv("STRATA_WATCHDOG_S", "1", 1);
        worker = start_worker();
        ::unsetenv("STRATA_WATCHDOG_S");
        Reader r("127.0.0.1:" + g_port);
        const bool ready = worker && r.stage.connect(r.err) && r.read(sum, 1) == sum;
        const bool passes = sum == kHangRollback ? r.window({0, 1}).size() == 2 && r.commit(1) && r.read(1, 1) >= 0
                                                 : r.save(1, {1}) && r.restore(1, 1, {1});
        check(ready && !passes && worker->ended(5) && worker->code == 1,
              std::string("a ") + (sum == kHangSave ? "save" : sum == kHangRestore ? "restore" : "rollback") +
                  " that hangs ends the worker too");
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "worker") return worker_child(std::atoi(argv[2]));
    if (mode == "main") return main_child(argv[2], std::atoi(argv[3]), std::atoi(argv[4]), std::strtoull(argv[5], nullptr, 10));

    std::printf("nc_stage_test\n");
    std::signal(SIGPIPE, SIG_IGN);
    g_self = std::filesystem::absolute(argv[0]).string();
    g_dir = (std::filesystem::temp_directory_path() / ("nc_stage_test_" + std::to_string(std::random_device{}()))).string();
    std::filesystem::create_directories(g_dir);
    test_layer_split();
    test_card_flags();
    test_rows_fit();
    test_model_hash();
    if (net::stage_tls_available()) {
        std::string fingerprint, err;
        check(net::stage_keygen(g_dir + "/key", "test", fingerprint, err), "a key for both ends " + err);
        ::setenv("STRATA_STAGE_TLS", (g_dir + "/key").c_str(), 1);
        ::unsetenv("STRATA_REMOTE_CONNECT_S");
        test_processes();
    } else {
        std::printf("nc_stage_test: the link's checks skipped (no TLS in this build)\n");
    }
    std::error_code ec;
    if (g_fail == 0) std::filesystem::remove_all(g_dir, ec);
    else std::printf("nc_stage_test: %d failed, the children's output is in %s\n", g_fail, g_dir.c_str());
    return g_fail == 0 ? 0 : 1;
}
