// src/net/stage_split_test.cpp - the split search without a GPU: placements, the RAM and pin limits, the measured
// timings and their file, failed splits, and the ranking a node of a range saves.
#include "strata/net/stage_split.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

using namespace strata::pool;

static int failures = 0;
#define CHECK(c)                                                                     \
    do {                                                                             \
        if (!(c)) {                                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);        \
            ++failures;                                                              \
        }                                                                            \
    } while (0)

static void test_parse_split() {
    std::vector<int64_t> at;
    CHECK(parse_split("24", at) && at.size() == 1 && at[0] == 24);
    CHECK(parse_split("16,32", at) && at.size() == 2 && !parse_split("32,16", at) && !parse_split("a", at));
}

static void test_split() {
    SplitModel m;
    m.n_layers = 48;
    for (int r = 0; r < 12288; ++r) m.profile.push_back({(int32_t) (r % 48), (int32_t) (r / 48)});
    m.slot_bytes = [](int64_t) { return (int64_t) 1 << 20; };              // 1 MiB per cached expert
    m.layer_arena_bytes.assign(48, (int64_t) 1 << 30);                     // 1 GiB of experts per layer
    m.session_bytes = [](int64_t lb, int64_t le) { return (le - lb) * ((int64_t) 8 << 20); };
    NodeCap a{"desktop", (int64_t) 4 << 30, (int64_t) 40 << 30, 0.5};
    NodeCap b{"laptop", (int64_t) 3 << 30, (int64_t) 20 << 30, 0.6};
    const SplitPlan p = auto_split(m, {a, b});
    CHECK(p.ok && p.at.size() == 1);
    CHECK(p.at[0] >= 28 && p.at[0] <= 40);                  // the laptop's RAM holds at most 20 of the 48 layers
    CHECK(p.node_arena[1] <= b.ram_room && p.node_arena[0] <= a.ram_room);
    CHECK(p.held > 0 && p.mass > 0 && p.mass <= 1.0);
    // a manual split the laptop's RAM cannot hold
    const SplitPlan bad = evaluate_split(m, {a, b}, {10});
    CHECK(!bad.ok && bad.why.find("RAM") != std::string::npos);
    // two PCs whose RAM together cannot hold the model: no placement
    NodeCap tiny{"tiny", (int64_t) 4 << 30, (int64_t) 10 << 30, 0.5};
    const SplitPlan none = auto_split(m, {tiny, tiny});
    CHECK(!none.ok && !none.why.empty());
    // three nodes: every boundary rising, every range non-empty
    const SplitPlan three = auto_split(m, {a, b, b});
    CHECK(three.ok && three.at.size() == 2 && three.at[0] >= 2 && three.at[1] > three.at[0] && three.at[1] < 48);
    // more VRAM -> more cached experts predicted
    NodeCap big_b{"laptop+", (int64_t) 12 << 30, (int64_t) 20 << 30, 0.6};
    const SplitPlan more = auto_split(m, {a, big_b});
    CHECK(more.ok && more.held >= p.held);
    // the coordinator keeps layers 0 and 1
    const SplitPlan one = evaluate_split(m, {a, b}, {1});
    CHECK(!one.ok);
}

static void test_measured_split() {
    SplitModel m;
    m.n_layers = 48;
    for (int r = 0; r < 12288; ++r) m.profile.push_back({(int32_t) (r % 48), (int32_t) (r / 48)});
    m.slot_bytes = [](int64_t) { return (int64_t) 1 << 20; };
    m.layer_arena_bytes.assign(48, (int64_t) 1 << 28);
    m.session_bytes = [](int64_t lb, int64_t le) { return (le - lb) * ((int64_t) 8 << 20); };
    NodeCap a{"desktop", (int64_t) 4 << 30, (int64_t) 40 << 30, 0.5};
    NodeCap b{"laptop", (int64_t) 3 << 30, (int64_t) 40 << 30, 0.5};
    const SplitPlan base = auto_split(m, {a, b});
    CHECK(base.ok && !base.measured && base.node_pred.size() == 2);
    double sum = 0;
    for (const double x : base.node_ms) sum += x;
    CHECK(std::fabs(base.ms - (sum + m.hop_ms * 2.0)) < 1e-9);   // the per-node parts add up to the old total
    // too few windows: not used
    SplitCalib c;
    c.add({20.0, 10.0}, {10.0, 10.0}, 12.0, 3.0, 100, base.at);
    CHECK(!c.usable(2) && std::fabs(c.scale[0] - 2.0) < 1e-9 && std::fabs(c.fixed_ms - 12.0) < 1e-9);
    c.add({20.0, 10.0}, {10.0, 10.0}, 12.0, 3.0, 150, base.at);
    CHECK(c.usable(2) && !c.usable(3) && c.windows == 250);
    SplitCalib unseen = c;
    unseen.seen.clear();
    CHECK(!unseen.usable(2));   // an entry without its measured splits is not used
    // measured: the coordinator's layers cost twice the estimate, the laptop's as estimated -> the laptop gets more
    m.calib = &c;
    const SplitPlan cal = auto_split(m, {a, b});
    CHECK(cal.ok && cal.measured && cal.at[0] < base.at[0]);
    CHECK(std::fabs(cal.ms - (cal.node_ms[0] + cal.node_ms[1] + 12.0 + 3.0)) < 1e-9);
    CHECK(std::fabs(cal.node_ms[0] - 2.0 * cal.node_pred[0]) < 1e-9);
    // measured at one split, the search stays within kTrust layers of it
    SplitCalib near_c = c;
    near_c.seen = {std::to_string(base.at[0])};
    m.calib = &near_c;
    const SplitPlan close = auto_split(m, {a, b});
    CHECK(close.ok && close.measured && std::llabs(close.at[0] - base.at[0]) <= SplitCalib::kTrust);
    CHECK(near_c.near_seen({base.at[0] + 3}) && !near_c.near_seen({base.at[0] + 4}));
    SplitCalib far_c = c;
    far_c.seen = {"16,32"};                   // measured with another pool's shape: the built-in estimate
    m.calib = &far_c;
    const SplitPlan fb = auto_split(m, {a, b});
    CHECK(fb.ok && fb.at == base.at && !fb.measured);
    m.calib = &c;
    // a bad measurement (a node without its own timing) changes nothing
    SplitCalib before = c;
    c.add({0.0, 10.0}, {10.0, 10.0}, 12.0, 3.0, 500);
    CHECK(c.windows == before.windows && c.scale == before.scale);
    // the file: round trip, other pools kept, the entry replaced
    const std::string path = "strata-pool-test-calib.txt";
    std::remove(path.c_str());
    std::string err;
    SplitCalib other;
    other.add({5.0}, {10.0}, 1.0, 0.0, 300);
    CHECK(save_calib(path, "pool A", other, err) && save_calib(path, "pool B", c, err) && save_calib(path, "pool B", c, err));
    SplitCalib r;
    CHECK(load_calib(path, "pool B", r) && r.windows == c.windows && r.scale.size() == 2 &&
          std::fabs(r.scale[0] - c.scale[0]) < 1e-3 && std::fabs(r.fixed_ms - c.fixed_ms) < 1e-3);
    CHECK(load_calib(path, "pool A", r) && r.scale.size() == 1 && !load_calib(path, "pool C", r));
    SplitCalib s2;
    s2.add({20.0, 10.0}, {10.0, 10.0}, 12.0, 3.0, 300, {33});
    s2.add({20.0, 10.0}, {10.0, 10.0}, 12.0, 3.0, 300, {30});
    CHECK(save_calib(path, "pool S", s2, err) && load_calib(path, "pool S", r) && r.seen.size() == 2 &&
          r.seen[0] == "33" && r.seen[1] == "30" && r.near_seen({27}) && !r.near_seen({26}));
    std::remove(path.c_str());
}

static void test_rank_for_range() {
    // 4 layers x 3 experts; prior ranks by expert then layer: (0,0) (1,0) (2,0) (3,0) (0,1) ...
    using P = std::pair<int32_t, int32_t>;
    std::vector<P> prior;
    for (int e = 0; e < 3; ++e)
        for (int l = 0; l < 4; ++l) prior.push_back({l, e});
    // a node of layers [2, 4) learned: its resident pairs first ((3,2) (2,1)), then the rest of the whole model
    std::vector<P> learned = {{3, 2}, {2, 1}, {2, 0}, {3, 0}, {3, 1}, {2, 2}};
    for (int e = 0; e < 3; ++e)
        for (int l = 0; l < 2; ++l) learned.push_back({l, e});
    const std::vector<P> r = rank_for_range(learned, prior, 2, 4, 4, 3);
    CHECK(r.size() == 12);
    // layers 0 and 1 keep prior's places; layers 2-3 take prior's places of layers 2-3 in learned's order
    const std::vector<P> want = {{0, 0}, {1, 0}, {3, 2}, {2, 1}, {0, 1}, {1, 1}, {2, 0}, {3, 0},
                                 {0, 2}, {1, 2}, {3, 1}, {2, 2}};
    CHECK(r == want);
    // a whole-model node, or no prior: learned as it is
    CHECK(rank_for_range(learned, prior, 0, 4, 4, 3) == learned);
    CHECK(rank_for_range(learned, {}, 2, 4, 4, 3) == learned);
    // a prior that lacks pairs: they follow at the end, every pair once
    std::vector<P> short_prior(prior.begin(), prior.begin() + 6);
    const std::vector<P> r2 = rank_for_range(learned, short_prior, 2, 4, 4, 3);
    CHECK(r2.size() == 12);
    std::vector<P> sorted = r2;
    std::sort(sorted.begin(), sorted.end());
    CHECK(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end());
}

static void test_split_kv_and_failures() {
    SplitModel m;
    m.n_layers = 48;
    for (int r = 0; r < 12288; ++r) m.profile.push_back({(int32_t) (r % 48), (int32_t) (r / 48)});
    m.slot_bytes = [](int64_t) { return (int64_t) 1 << 20; };
    m.layer_arena_bytes.assign(48, (int64_t) 1 << 30);                     // 1 GiB of experts per layer
    m.session_bytes = [](int64_t lb, int64_t le) { return (le - lb) * ((int64_t) 8 << 20); };
    for (int64_t l = 0; l < 48; ++l) m.layer_kv.push_back(l % 4 == 3 ? 1 : 0);   // a QSA layer every 4th
    NodeCap a{"desktop", (int64_t) 4 << 30, (int64_t) 40 << 30, 0.5};
    NodeCap b{"laptop", (int64_t) 3 << 30, (int64_t) 20 << 30, 0.4};
    b.kv_host_layer = (int64_t) 1 << 28;                                   // 0.25 GiB per QSA layer per session
    // one session: [28, 48) = 20 GiB of experts + 5 x 0.25 GiB of K/V does not fit 20 GiB; [29, 48) does
    const SplitPlan one = auto_split(m, {a, b});
    CHECK(one.ok && one.at[0] >= 29 && one.node_kv[1] > 0 && one.node_arena[1] + one.node_kv[1] <= b.ram_room);
    // three sessions (--batch 2): [31, 48) = 17 + 5 x 0.75 > 20; [32, 48) = 16 + 4 x 0.75 = 19 fits
    m.kv_copies = 3;
    const SplitPlan three = auto_split(m, {a, b});
    CHECK(three.ok && three.at[0] == 32);
    const SplitPlan at28 = evaluate_split(m, {a, b}, {28});
    CHECK(!at28.ok && at28.why.find("K/V") != std::string::npos);
    // plenty of RAM but a pin limit (Windows: about half of it): the same arithmetic against that
    NodeCap pb = b;
    pb.ram_room = (int64_t) 40 << 30;
    pb.pin_room = (int64_t) 15 << 30;
    const SplitPlan pin = auto_split(m, {a, pb});
    CHECK(pin.ok && pin.node_arena[1] + pin.node_kv[1] <= pb.pin_room);
    const SplitPlan pin30 = evaluate_split(m, {a, pb}, {30});
    CHECK(!pin30.ok && pin30.why.find("pin") != std::string::npos);
    // a split the laptop failed to load: nothing that gives it as much or more
    SplitCalib f;
    f.add_failed({35});
    f.add_failed({35});
    CHECK(f.failed.size() == 1 && f.excludes({35}, 48) && f.excludes({33}, 48) && !f.excludes({36}, 48));
    m.failures = &f;
    const SplitPlan after = auto_split(m, {a, b});
    CHECK(after.ok && after.at[0] >= 36);
    // nothing left: says why
    SplitCalib all;
    all.add_failed({47});
    m.failures = &all;
    const SplitPlan none = auto_split(m, {a, b});
    CHECK(!none.ok && none.why.find("failed to load") != std::string::npos);
    m.failures = nullptr;
    // three nodes: a worker whose range contains its failed one is excluded
    SplitCalib f3;
    f3.add_failed({16, 32});
    CHECK(f3.excludes({16, 33}, 48) && f3.excludes({17, 32}, 48) && !f3.excludes({17, 33}, 48));
    // the file keeps failed splits, also in an entry without timings yet
    const std::string path = "strata-pool-test-failed.txt";
    std::remove(path.c_str());
    std::string err;
    SplitCalib r;
    CHECK(save_calib(path, "pool F", f, err) && load_calib(path, "pool F", r) && r.failed.size() == 1 &&
          r.failed[0] == "35" && !r.usable(2) && r.excludes({30}, 48));
    std::remove(path.c_str());
}

/// A window's network time from link speeds and delays: Mbit/s against bytes, bf16 rows, unknown or nonsense speeds
/// priced as a LAN, a delay given by either node, and no link facts at all meaning the old constant per crossing.
static void test_link_cost() {
    SplitModel m;
    m.hop_overhead_ms = 0;
    const NodeCap main_pc{"main", 0, 0, 0.5}, worker{"worker", 0, 0, 0.5};
    auto net = [&](const NodeCap& a, const NodeCap& b) { return evaluate_split(m, {a, b}, {30}).ms - 24.0; };
    auto near = [](double x, double want) { return std::fabs(x - want) < 1e-9; };
    const double lan_row = 51216.0 / 117500.0;
    CHECK(near(net(main_pc, worker), 2.0 * m.hop_ms));
    NodeCap a = main_pc, b = worker;
    a.up_mbit = a.down_mbit = b.up_mbit = b.down_mbit = 20;
    CHECK(near(net(a, b), 2.0 * 20.4864));
    m.window_rows = 4;
    CHECK(near(net(a, b), 8.0 * 20.4864));
    m.window_rows = 1;
    m.row_bytes = 25608;
    CHECK(near(net(a, b), 20.4864));
    m.row_bytes = 51216;
    a = main_pc;
    a.up_mbit = 20;
    b = worker;
    b.down_mbit = -5;
    CHECK(near(net(a, b), 20.4864 + lan_row));
    a.up_mbit = 940;
    CHECK(near(net(a, b), 2.0 * lan_row));
    a = main_pc;
    a.delay_ms["worker"] = 15;
    m.hop_overhead_ms = 1.2;
    CHECK(near(net(a, worker), 2.0 * (15 + 1.2 + lan_row)));
    b.delay_ms["main"] = 15;
    CHECK(near(net(main_pc, b), 2.0 * (15 + 1.2 + lan_row)));
}

/// Crossings a window: a chain goes out and back through every node, 2(N - 1); a ring returns from the last node
/// straight to the coordinator, N.  Two nodes are the same either way.
static void test_chain_and_ring() {
    SplitModel m;
    NodeCap a{"a", 0, 0, 0.5}, b{"b", 0, 0, 0.5}, c{"c", 0, 0, 0.5};
    a.delay_ms = {{"b", 10}, {"c", 10}};
    b.delay_ms = {{"c", 10}};
    const double hop = 10 + 1.2 + 51216.0 / 117500.0;
    auto crossings_of = [&](const std::vector<NodeCap>& nodes, const std::vector<int64_t>& at) {
        return (evaluate_split(m, nodes, at).ms - 24.0) / hop;
    };
    CHECK(std::fabs(crossings_of({a, b, c}, {16, 32}) - 4) < 1e-9 && std::fabs(crossings_of({a, b}, {30}) - 2) < 1e-9);
    m.ring = true;
    CHECK(std::fabs(crossings_of({a, b, c}, {16, 32}) - 3) < 1e-9 && std::fabs(crossings_of({a, b}, {30}) - 2) < 1e-9);
}

/// auto_pool: the order of the workers (c is far from the coordinator, b near both), and a worker behind a slow
/// upload that costs more than its faster GPU gives.
static void test_pool_order() {
    SplitModel m;
    m.layer_arena_bytes.assign(48, (int64_t) 1 << 30);
    NodeCap a{"a", 0, (int64_t) 20 << 30, 0.5}, b{"b", 0, (int64_t) 16 << 30, 0.5}, c{"c", 0, (int64_t) 16 << 30, 0.5};
    a.delay_ms = {{"b", 1}, {"c", 30}};
    b.delay_ms = {{"c", 1}};
    const SplitPlan given = auto_split(m, {a, c, b});
    const SplitPlan best = auto_pool(m, {a, c, b});
    CHECK(given.ok && best.ok && best.order == std::vector<int>({0, 2, 1}) && best.ms < given.ms - 50);
    SplitModel open;
    NodeCap head{"head", 0, 0, 0.5}, fast{"fast", 0, 0, 0.2};
    const SplitPlan lan = auto_pool(open, {head, fast});
    CHECK(lan.ok && lan.order.size() == 2);
    fast.up_mbit = 2;
    const SplitPlan slow = auto_pool(open, {head, fast});
    CHECK(slow.ok && slow.order == std::vector<int>({0}) && slow.at.empty());
}

/// The estimate against the slow-link measurement: two PCs (layers 0-29 and 30-47) through a proxy that adds a
/// delay and a speed limit each way, fp32 or bf16 rows.  Decode, per workload (a story, code): tokens per window n is
/// 30 ms over the ms per token that 15 ms of delay each way added to the unshaped run, rows per window is n rounded
/// up, and the GPU time is the unshaped run's window less its two LAN crossings.  Prompt (4,179 tokens in chunks of
/// 2,944): the per-layer prompt times are fitted to the LAN run (4.4 s) and the same pair's 30K-token prompt at about
/// 1,900 tok/s.  Every measured value within 20%.
static void test_slow_link_measurement() {
    struct Row { double delay, mbit; bool bf16; double story, code, prompt_s; };
    const Row rows[] = {{0, 0, false, 61.7, 77.9, 4.4},   {0, 0, false, 62.8, 76.3, 4.5},
                        {5, 300, false, 42.1, 55.2, 9.6}, {15, 0, false, 29.2, 45.4, 4.4},
                        {15, 20, false, 11.2, 14.9, 119}, {15, 20, true, 16.4, 22.8, 61},
                        {40, 0, false, 18.4, 26.9, 0},    {40, 20, false, 8.5, 12.3, 0},
                        {40, 20, true, 12.1, 16.9, 0}};
    auto within = [](double predicted, double measured) { return std::fabs(predicted / measured - 1.0) <= 0.2; };
    for (const Row& r : rows) {
        SplitModel m;
        m.row_bytes = r.bf16 ? 25608 : 51216;
        m.prompt_row_bytes = r.bf16 ? 20480 : 40960;
        NodeCap main_pc{"main", 0, 0, 0}, worker{"worker", 0, 0, 0};
        main_pc.delay_ms["worker"] = r.delay;
        main_pc.up_mbit = main_pc.down_mbit = worker.up_mbit = worker.down_mbit = r.mbit;
        double predicted[2];
        const double unshaped[2] = {62.8, 76.3}, delayed[2] = {29.2, 45.4};
        for (int w = 0; w < 2; ++w) {
            const double n = 30.0 / (1000.0 / delayed[w] - 1000.0 / unshaped[w]);
            m.window_tokens = n;
            m.window_rows = (int64_t) std::ceil(n);
            const double lan = 2.0 * (1.2 + (double) m.window_rows * 51216.0 / 117500.0);
            main_pc.layer_ms = worker.layer_ms = (n * 1000.0 / unshaped[w] - lan) / 48.0;
            predicted[w] = evaluate_split(m, {main_pc, worker}, {30}).decode_tok_s;
        }
        m.prompt_tokens = 4179;
        main_pc.pf_layer_ms = 14.62;
        worker.pf_layer_ms = 11.73;
        const double prompt_s = evaluate_split(m, {main_pc, worker}, {30}).prompt_ms / 1000.0;
        std::printf("delay %2.0f ms, %3.0f Mbit/s, %s: story %5.1f (measured %5.1f), code %5.1f (%5.1f), prompt %6.1f s "
                    "(%5.1f)\n", r.delay, r.mbit, r.bf16 ? "bf16" : "fp32", predicted[0], r.story, predicted[1], r.code,
                    prompt_s, r.prompt_s);
        CHECK(within(predicted[0], r.story) && within(predicted[1], r.code));
        CHECK(r.prompt_s == 0 || within(prompt_s, r.prompt_s));
    }
}

/// The prompt estimate against the slow-link tuning runs: the same two PCs, all rows bf16, prompts of 4,188 and 12,781
/// tokens in chunks of 2,944 to 368, over the LAN, link A (15 ms, 20 Mbit/s each way) and link C (5 ms, 300 Mbit/s),
/// and with the engine's default rows (fp32 out, bf16 back) over the LAN and link A.  The main's 415 ms a chunk plus
/// 0.300 ms a token over its 30 layers are fitted to the LAN runs with bf16 rows; the rest are not.
/// Then the 12,781-token prompt on the LAN with 38 layers on the main, where the chunk cost grew with the layers: a
/// cost per chunk that stayed with the main whatever its layers would be 20% low there.  Measured is the mean of each
/// setting's runs.  Every run within 20%.
static void test_prompt_measurement() {
    struct Link { const char* name; double delay, mbit; int64_t out_row; };
    const Link links[] = {{"LAN", 0, 0, 20480}, {"A", 15, 20, 20480}, {"C", 5, 300, 20480},
                          {"LAN defaults", 0, 0, 40960}, {"A defaults", 15, 20, 40960}};
    auto check = [](const Link& l, int64_t tokens, int64_t chunk, int64_t at, double measured) {
        SplitModel m;
        m.prompt_row_bytes = l.out_row;
        m.drafter_row_bytes = 20480;
        m.prompt_tokens = tokens;
        m.prompt_chunk = chunk;
        NodeCap main_pc{"main", 0, 0, 0.5}, worker{"worker", 0, 0, 0.5};
        main_pc.pf_layer_ms = 300.0 / 30;
        main_pc.pf_layer_chunk_ms = 415.0 / 30;
        worker.pf_layer_ms = 11.73;
        main_pc.delay_ms["worker"] = l.delay;
        main_pc.up_mbit = main_pc.down_mbit = worker.up_mbit = worker.down_mbit = l.mbit;
        const double s = evaluate_split(m, {main_pc, worker}, {at}).prompt_ms / 1000.0;
        std::printf("%-12s %5lld tokens, chunk %4lld, main %lld layers: prompt %6.2f s (measured %6.2f)\n", l.name,
                    (long long) tokens, (long long) chunk, (long long) at, s, measured);
        CHECK(std::fabs(s / measured - 1.0) <= 0.2);
    };
    struct Row { int64_t tokens, chunk; double measured[5]; };
    const Row rows[] = {{4188, 2944, {3.20, 60.7, 5.90, 3.70, 84.9}},
                        {4188, 1472, {3.40, 48.0, 4.55, 3.60, 80.5}},
                        {4188, 736, {4.27, 41.7, 4.75, 4.37, 74.1}},
                        {4188, 368, {6.13, 38.5, 6.40, 6.20, 71.85}},
                        {12781, 2944, {6.70, 131.1, 10.50, 7.20, 227.8}},
                        {12781, 1472, {8.30, 118.4, 9.45, 8.47, 219.4}},
                        {12781, 736, {11.90, 112.1, 12.35, 12.00, 214.8}},
                        {12781, 368, {18.33, 108.9, 18.70, 18.53, 212.9}}};
    for (const Row& r : rows)
        for (int k = 0; k < 5; ++k) check(links[k], r.tokens, r.chunk, 30, r.measured[k]);
    check(links[0], 12781, 2944, 38, 8.09);
    check(links[0], 12781, 736, 38, 15.75);
    check(links[0], 12781, 368, 38, 24.71);
}

/// A request's time decides: a worker on a 100 Mbit/s link speeds up the answer, but a long prompt sends every row
/// over that link, so for a 30K-token prompt the coordinator alone is quicker.
static void test_request_objective() {
    SplitModel m;
    NodeCap head{"head", 0, 0, 0.5}, fast{"fast", 0, 0, 0.2};
    head.pf_layer_ms = 10;
    fast.pf_layer_ms = 4;
    fast.up_mbit = fast.down_mbit = 100;
    m.answer_tokens = 300;
    const SplitPlan answer = auto_pool(m, {head, fast});
    CHECK(answer.ok && answer.order.size() == 2 && answer.prompt_ms == 0);
    CHECK(std::fabs(answer.request_ms - 300 * answer.ms) < 1e-6 && std::fabs(answer.decode_tok_s * answer.ms - 1000) < 1e-6);
    m.prompt_tokens = 30000;
    const SplitPlan prompt = auto_pool(m, {head, fast});
    CHECK(prompt.ok && prompt.order.size() == 1 && std::fabs(prompt.prompt_ms - 30000 * 48 * 10 / 1000.0) < 1e-6);
}

/// A three-PC chain over 20 Mbit/s, 15 ms links (layers 30, 9 and 9, bf16 rows, chunks of 736): the middle PC sends
/// rows on to the last and back to the main at once.  Its two sends share one upload and its two receives one
/// download, so the prompt is far slower than with a full upload each way (51.7 s for 4K tokens); half its upload
/// each way is the high end.  Two PCs, decode and a chain without link facts stay as they were.
static void test_prompt_shares_a_middle_upload() {
    SplitModel m;
    m.prompt_row_bytes = m.drafter_row_bytes = 20480;
    m.prompt_chunk = 736;
    NodeCap main_pc{"main", 0, 0, 0.5}, b{"b", 0, 0, 0.5}, c{"c", 0, 0, 0.5};
    main_pc.pf_layer_ms = 300.0 / 30;
    main_pc.pf_layer_chunk_ms = 415.0 / 30;
    b.pf_layer_ms = c.pf_layer_ms = 11.73;
    const std::vector<NodeCap> lan = {main_pc, b, c};
    main_pc.delay_ms["b"] = b.delay_ms["c"] = 15;
    for (NodeCap* n : {&main_pc, &b, &c}) n->up_mbit = n->down_mbit = 20;
    auto plan = [&](const std::vector<NodeCap>& nodes, int64_t tokens, bool half) {
        m.prompt_tokens = tokens;
        m.split_uplink = half;
        return evaluate_split(m, nodes, nodes.size() == 3 ? std::vector<int64_t>{30, 39} : std::vector<int64_t>{30});
    };
    const double low_4k = plan({main_pc, b, c}, 4000, false).prompt_ms / 1000.0;
    const double low_30k = plan({main_pc, b, c}, 30000, false).prompt_ms / 1000.0;
    const double high_4k = plan({main_pc, b, c}, 4000, true).prompt_ms / 1000.0;
    const double high_30k = plan({main_pc, b, c}, 30000, true).prompt_ms / 1000.0;
    std::printf("three PCs, 20 Mbit/s: 4K prompt %.2f to %.2f s, 30K prompt %.2f to %.2f s\n", low_4k, high_4k, low_30k,
                high_30k);
    CHECK(low_4k >= 72 && low_4k <= 78 && low_30k >= 498 && low_30k <= 517);
    CHECK(std::fabs(high_4k / 90.5 - 1.0) <= 0.02 && std::fabs(high_30k / 516.5 - 1.0) <= 0.02);
    CHECK(std::fabs(plan({main_pc, b}, 4000, false).prompt_ms - plan({main_pc, b}, 4000, true).prompt_ms) < 0.1);
    const double decode = 1000.0 / (24.0 + 4.0 * (15 + 1.2 + 51216.0 / 2500.0));
    CHECK(std::fabs(plan({main_pc, b, c}, 4000, false).decode_tok_s - decode) < 0.01 &&
          std::fabs(plan({main_pc, b, c}, 4000, true).decode_tok_s - decode) < 0.01);
    CHECK(std::fabs(plan(lan, 4000, false).prompt_ms - 3985.47) < 0.1 &&
          std::fabs(plan(lan, 4000, true).prompt_ms - 3985.47) < 0.1);
}

/// The relay night's runs, described at test_relay_night: per run its setting (a, b, c), workload, tok/s, counted
/// tokens and rows per window, and per prompt its setting, tokens and measured seconds.
namespace relay_night {
struct Run { int set, work; double tok_s, n, rows; };
struct Prompt { int set; int64_t tokens; double measured_s; };
const double row[3] = {51216, 25608, 25608};
const int64_t prompt_row[3] = {40960, 20480, 20480};
const int64_t chunk[3] = {2944, 2944, 736};
const char* const work[3] = {"story", "code", "explain"};
const Run lan[] = {{0, 0, 65.9, 1.980, 2.853}, {0, 1, 80.2, 3.175, 4.008}, {0, 2, 71.2, 2.480, 3.519},
                   {1, 0, 69.8, 1.967, 2.735}, {1, 1, 83.4, 3.158, 3.903}, {1, 2, 74.7, 2.490, 3.405},
                   {2, 0, 71.7, 1.846, 2.319}, {2, 1, 82.6, 3.750, 4.779}, {2, 2, 75.6, 2.511, 3.265}};
const Run simulated[] = {{0, 0, 10.9, 1.911, 2.845}, {0, 1, 14.3, 3.226, 4.046}, {0, 2, 12.2, 2.459, 3.445},
                         {1, 0, 15.2, 1.863, 2.769}, {1, 1, 20.5, 3.158, 3.919}, {1, 2, 18.0, 2.609, 3.500},
                         {2, 0, 16.5, 1.818, 2.229}, {2, 1, 21.7, 3.846, 4.810}, {2, 2, 18.6, 2.542, 3.238}};
const Run relay[] = {{0, 0, 15.50, 1.9355, 2.7717}, {0, 1, 18.20, 3.1579, 4.0445}, {0, 2, 16.50, 2.5641, 3.5028},
                     {1, 0, 25.35, 1.9298, 2.8043}, {1, 1, 31.95, 3.1947, 3.8711}, {1, 2, 29.25, 2.4809, 3.4516},
                     {2, 0, 29.40, 1.7751, 2.3243}, {2, 1, 34.00, 3.7975, 4.8002}, {2, 2, 31.10, 2.4000, 3.2355},
                     {2, 0, 28.40, 1.7751, 2.2793}, {2, 1, 32.00, 3.4483, 4.5434}, {2, 2, 31.40, 2.5000, 3.2116}};
const Prompt lan_prompts[] = {{0, 3804, 3.58}, {0, 30137, 14.70}, {0, 1884, 2.50}, {1, 3804, 3.07},
                              {1, 30137, 14.21}, {1, 1884, 2.17}, {2, 3804, 3.92}, {2, 30137, 30.01},
                              {2, 1884, 2.24}};
const Prompt simulated_prompts[] = {{0, 3804, 74.45}, {0, 30137, 468.8}, {0, 1884, 43.95}, {1, 3804, 52.40},
                                    {1, 30137, 248.87}, {1, 1884, 29.84}, {2, 3804, 35.11}, {2, 30137, 231.60},
                                    {2, 1884, 20.78}};
const Prompt relay_prompts[] = {{0, 3804, 82.71}, {0, 1884, 42.41}, {1, 3804, 56.20},
                                {1, 1884, 28.71}, {2, 3804, 45.16}, {2, 1884, 23.64}};
}  // namespace relay_night

/// The relay night: the same two PCs (layers 0-29 and 30-47) over the LAN, a simulated link (22 ms each way,
/// 22 Mbit/s) and a relay (22 Mbit/s each way, 10.5 ms one way: half the 21 ms ping measured during the
/// runs), with three settings: a (fp32 rows, chunks of 2944), b (bf16 rows, 2944) and c (bf16 rows, 736).  Decode
/// uses each run's own counted tokens and rows per window; fractional rows go in as window_rows = 1 with row_bytes
/// scaled to them.  The GPU time comes from the LAN run with the same settings and workload (its window less its two
/// LAN crossings), so the LAN decode rows match by construction and only check the crossing arithmetic; the
/// simulated link and the relay rows test the planner.  Prompt costs are the LAN fit test_prompt_measurement uses.
/// The relay runs faster than the planner says, so those rows only pin a band: never widen one to get a pass.
static void test_relay_night() {
    using namespace relay_night;
    auto pair = [](double delay, double mbit, double layer_ms) {
        NodeCap main_pc{"main", 0, 0, layer_ms}, worker{"worker", 0, 0, layer_ms};
        main_pc.delay_ms["worker"] = delay;
        main_pc.up_mbit = main_pc.down_mbit = worker.up_mbit = worker.down_mbit = mbit;
        main_pc.pf_layer_ms = 300.0 / 30;
        main_pc.pf_layer_chunk_ms = 415.0 / 30;
        worker.pf_layer_ms = 11.73;
        return std::vector<NodeCap>{main_pc, worker};
    };
    auto decode = [&](const char* name, const Run& r, double delay, double mbit) {
        const Run& l = lan[r.set * 3 + r.work];
        const double gpu = l.n * 1000.0 / l.tok_s - 2.0 * (1.2 + l.rows * row[l.set] / 117500.0);
        SplitModel m;
        m.window_tokens = r.n;
        m.row_bytes = std::llround(r.rows * row[r.set]);
        const double planned = evaluate_split(m, pair(delay, mbit, gpu / 48.0), {30}).decode_tok_s;
        std::printf("%-9s set %c, %-7s decode %6.2f tok/s (measured %5.2f)\n", name, "abc"[r.set], work[r.work],
                    planned, r.tok_s);
        return planned;
    };
    auto within = [](double planned, double measured, double band) {
        return std::fabs(planned / measured - 1.0) <= band;
    };
    for (const Run& r : lan) CHECK(within(decode("LAN", r, 0, 940), r.tok_s, 0.001));
    for (const Run& r : simulated) CHECK(within(decode("simulated", r, 22, 22), r.tok_s, 0.05));
    for (const Run& r : relay) {
        const double planned = decode("relay", r, 10.5, 22);
        CHECK(r.tok_s >= planned && r.tok_s <= planned * 1.50);
    }
    auto prompt = [&](const char* name, const Prompt& p, double delay, double mbit) {
        SplitModel m;
        m.prompt_tokens = p.tokens;
        m.prompt_chunk = chunk[p.set];
        m.prompt_row_bytes = prompt_row[p.set];
        m.drafter_row_bytes = 20480;
        const double planned = evaluate_split(m, pair(delay, mbit, 0.5), {30}).prompt_ms / 1000.0;
        std::printf("%-9s set %c, %5lld-token prompt %7.2f s (measured %6.2f)\n", name, "abc"[p.set],
                    (long long) p.tokens, planned, p.measured_s);
        return planned;
    };
    for (const Prompt& p : lan_prompts) CHECK(within(prompt("LAN", p, 0, 940), p.measured_s, 0.12));
    for (const Prompt& p : simulated_prompts) CHECK(within(prompt("simulated", p, 22, 22), p.measured_s, 0.05));
    for (const Prompt& p : relay_prompts) {
        const double planned = prompt("relay", p, 10.5, 22);
        CHECK(p.measured_s >= planned * 0.95 && p.measured_s <= planned * 1.35);
    }
}

/// Joins two nodes by a LAN link: 940 Mbit/s each way over a path of their own.
static void join_lan(NodeCap& x, NodeCap& y) {
    x.link_mbit[y.name] = y.link_mbit[x.name] = 940;
    x.lan.insert(y.name);
    y.lan.insert(x.name);
}

/// The relay night's runs over a chain of four PCs, a and b in one home and c and d in another (layers 0-28, 29, 30-46
/// and 47: the two PCs' GPU time, split), the slow hop between b and c.  No four-PC run was measured, so each expected
/// figure is a two-PC run plus what the two LAN hops add: four LAN crossings a decode window, and in a prompt each LAN
/// crossing's time for one chunk (the first chunk going out, the last one coming back).  The LAN pairs are lan=1
/// links.  The slow hop is an unmarked link once and per-PC numbers on b and c once, which give the same plan with
/// either split_uplink: b and c each send only once over their own line.  The bands are test_relay_night's, and the
/// prompts meet them with either split_uplink (decode does not use it).
static void test_four_pcs_slow_middle_link() {
    using namespace relay_night;
    auto chain = [](double delay, bool as_link, double layer_ms) {
        NodeCap a{"a", 0, 0, layer_ms}, b{"b", 0, 0, layer_ms}, c{"c", 0, 0, layer_ms}, d{"d", 0, 0, layer_ms};
        join_lan(a, b);
        join_lan(c, d);
        b.delay_ms["c"] = delay;
        if (as_link) b.link_mbit["c"] = c.link_mbit["b"] = 22;
        else b.up_mbit = b.down_mbit = c.up_mbit = c.down_mbit = 22;
        a.pf_layer_ms = b.pf_layer_ms = 300.0 / 30;
        a.pf_layer_chunk_ms = b.pf_layer_chunk_ms = 415.0 / 30;
        c.pf_layer_ms = d.pf_layer_ms = 11.73;
        return std::vector<NodeCap>{a, b, c, d};
    };
    const std::vector<int64_t> at = {29, 30, 47};
    auto lan_ms = [](double bytes) { return 1.2 + bytes / 117500.0; };
    auto decode = [&](const char* name, const Run& r, double delay) {
        const Run& l = lan[r.set * 3 + r.work];
        const double gpu = l.n * 1000.0 / l.tok_s - 2.0 * lan_ms(l.rows * row[l.set]);
        SplitModel m;
        m.window_tokens = r.n;
        m.row_bytes = std::llround(r.rows * row[r.set]);
        const double planned = evaluate_split(m, chain(delay, true, gpu / 48.0), at).decode_tok_s;
        CHECK(std::fabs(planned - evaluate_split(m, chain(delay, false, gpu / 48.0), at).decode_tok_s) < 1e-9);
        const double expected = r.n * 1000.0 / (r.n * 1000.0 / r.tok_s + 4.0 * lan_ms((double) m.row_bytes));
        std::printf("four PCs, %-9s set %c, %-7s decode %6.2f tok/s (expected %5.2f)\n", name, "abc"[r.set],
                    work[r.work], planned, expected);
        return std::pair<double, double>{planned, expected};
    };
    auto prompt = [&](const char* name, const Prompt& p, double delay, bool half) {
        SplitModel m;
        m.prompt_tokens = p.tokens;
        m.prompt_chunk = chunk[p.set];
        m.prompt_row_bytes = prompt_row[p.set];
        m.drafter_row_bytes = 20480;
        m.split_uplink = half;
        CHECK(std::fabs(evaluate_split(m, chain(delay, true, 0.5), at).prompt_ms -
                        evaluate_split(m, chain(delay, false, 0.5), at).prompt_ms) < 1e-6);
        const double planned = evaluate_split(m, chain(delay, true, 0.5), at).prompt_ms / 1000.0;
        const int64_t first = std::min(p.tokens, m.prompt_chunk);
        const int64_t last = p.tokens - (p.tokens - 1) / m.prompt_chunk * m.prompt_chunk;
        const double lan_s = lan_ms((double) (first * m.prompt_row_bytes)) +
                             lan_ms((double) (last * m.prompt_row_bytes)) +
                             2.0 * lan_ms((double) (last * m.drafter_row_bytes));
        const double expected = p.measured_s + lan_s / 1000.0;
        std::printf("four PCs, %-9s set %c, %5lld-token prompt, split_uplink=%d: %7.2f s (expected %6.2f)\n", name,
                    "abc"[p.set], (long long) p.tokens, half ? 1 : 0, planned, expected);
        return std::pair<double, double>{planned, expected};
    };
    auto within = [](double planned, double expected, double band) {
        return std::fabs(planned / expected - 1.0) <= band;
    };
    for (const Run& r : simulated) {
        const auto [planned, expected] = decode("simulated", r, 22);
        CHECK(within(planned, expected, 0.05));
    }
    for (const Run& r : relay) {
        const auto [planned, expected] = decode("relay", r, 10.5);
        CHECK(expected >= planned && expected <= planned * 1.50);
    }
    for (const bool half : {false, true}) {
        for (const Prompt& p : simulated_prompts) {
            const auto [planned, expected] = prompt("simulated", p, 22, half);
            CHECK(within(planned, expected, 0.05));
        }
        for (const Prompt& p : relay_prompts) {
            const auto [planned, expected] = prompt("relay", p, 10.5, half);
            CHECK(expected >= planned * 0.95 && expected <= planned * 1.35);
        }
    }
}

/// An unmarked link is priced like per-PC numbers in everything but its speed: test_prompt_shares_a_middle_upload's
/// three PCs (20 Mbit/s, 15 ms) give the same plan either way, with either split_uplink.  Then the middle PC's two
/// links at different speeds (22 Mbit/s to the main, 200 to the last) over one chunk with no GPU time, so the
/// crossings follow each other: with split_uplink=1 its two sends get half of their link's speed, with 0 all of it.
/// Last, two chunks and no delay.  With split_uplink=0 the middle PC's upload carries both its sends and its download
/// both its receives, so the second chunk waits for the first to come back.  With 1 each crossing has a slot of its
/// own, the middle PC's sends are halved and the second chunk's return waits for the first's.  Marked lan=1, the link
/// to the last PC leaves both queues and is never halved.
static void test_unmarked_links_share_like_pc_numbers() {
    SplitModel m;
    m.prompt_row_bytes = m.drafter_row_bytes = 20480;
    m.prompt_chunk = 736;
    m.prompt_tokens = 4000;
    NodeCap main_pc{"main", 0, 0, 0.5}, b{"b", 0, 0, 0.5}, c{"c", 0, 0, 0.5};
    main_pc.pf_layer_ms = 300.0 / 30;
    main_pc.pf_layer_chunk_ms = 415.0 / 30;
    b.pf_layer_ms = c.pf_layer_ms = 11.73;
    main_pc.delay_ms["b"] = b.delay_ms["c"] = 15;
    std::vector<NodeCap> pcs = {main_pc, b, c}, links = pcs;
    for (NodeCap& n : pcs) n.up_mbit = n.down_mbit = 20;
    links[0].link_mbit["b"] = links[1].link_mbit["main"] = links[1].link_mbit["c"] = links[2].link_mbit["b"] = 20;
    for (const bool half : {false, true}) {
        m.split_uplink = half;
        const SplitPlan p = evaluate_split(m, pcs, {30, 39}), l = evaluate_split(m, links, {30, 39});
        CHECK(std::fabs(p.prompt_ms - l.prompt_ms) < 1e-9 && std::fabs(p.ms - l.ms) < 1e-9);
    }
    m.prompt_tokens = m.prompt_chunk = 2944;
    for (NodeCap& n : links) n.pf_layer_ms = n.pf_layer_chunk_ms = 0;
    links[0].link_mbit["b"] = links[1].link_mbit["main"] = 22;
    links[1].link_mbit["c"] = links[2].link_mbit["b"] = 200;
    auto cross = [](double mbit) { return 15 + 1.2 + 2944.0 * 20480 / (mbit * 125.0); };
    for (const bool half : {false, true}) {
        m.split_uplink = half;
        const double share = half ? 0.5 : 1.0;
        const double want = cross(22) + cross(200 * share) + cross(200) + cross(22 * share);
        CHECK(std::fabs(evaluate_split(m, links, {30, 39}).prompt_ms - want) < 1e-6);
    }
    m.prompt_tokens = 2 * m.prompt_chunk;
    for (NodeCap& n : links) n.delay_ms.clear();
    auto hop = [](double mbit) { return 1.2 + 2944.0 * 20480 / (mbit * 125.0); };
    const double queued = 3 * hop(22) + 4 * hop(200), halved = hop(22) + hop(200) + hop(100) + 2 * hop(11);
    const double own = 3 * hop(22) + 2 * hop(200);
    auto prompt_ms = [&](bool half) {
        m.split_uplink = half;
        return evaluate_split(m, links, {30, 39}).prompt_ms;
    };
    const double unmarked_queue = prompt_ms(false), unmarked_half = prompt_ms(true);
    links[1].lan.insert("c");
    links[2].lan.insert("b");
    const double lan_queue = prompt_ms(false), lan_half = prompt_ms(true);
    std::printf("two chunks over 22 and 200 Mbit/s: unmarked %.2f ms (by hand %.2f), with split_uplink=1 %.2f (%.2f), "
                "lan=1 %.2f and %.2f (%.2f)\n",
                unmarked_queue, queued, unmarked_half, halved, lan_queue, lan_half, own);
    CHECK(std::fabs(unmarked_queue - queued) < 1e-6 && std::fabs(unmarked_half - halved) < 1e-6);
    CHECK(std::fabs(lan_queue - own) < 1e-6 && std::fabs(lan_half - own) < 1e-6);
}

/// A ring of three where only the closing hop (c back to a) is slow, a 22 Mbit/s link with 10.5 ms of delay, the other
/// two LAN links: a decode window and a one-chunk prompt with no GPU time (the crossings follow each other) price each
/// crossing with its own link, with either split_uplink.
static void test_ring_one_slow_link() {
    SplitModel m;
    m.ring = true;
    m.prompt_tokens = m.prompt_chunk;
    NodeCap a{"a", 0, 0, 0.5}, b{"b", 0, 0, 0.5}, c{"c", 0, 0, 0.5};
    join_lan(a, b);
    join_lan(b, c);
    c.link_mbit["a"] = a.link_mbit["c"] = 22;
    c.delay_ms["a"] = 10.5;
    const double lan_row = 1.2 + 51216.0 / 117500.0, slow_row = 10.5 + 1.2 + 51216.0 / 2750.0;
    const double lan_chunk = 1.2 + 2944.0 * 40960 / 117500.0, slow_chunk = 10.5 + 1.2 + 2944.0 * 40960 / 2750.0;
    for (const bool half : {false, true}) {
        m.split_uplink = half;
        const SplitPlan p = evaluate_split(m, {a, b, c}, {16, 32});
        CHECK(std::fabs(p.ms - (24.0 + 2.0 * lan_row + slow_row)) < 1e-9);
        CHECK(std::fabs(p.prompt_ms - (2.0 * lan_chunk + slow_chunk)) < 1e-6);
    }
}

/// auto_pool over four PCs given as a, c, b, d, all four needed for their RAM: a and b share a LAN, so do c and d, b
/// and c have a 22 Mbit/s link, and every other pair only the PCs' own 5 Mbit/s.  The order it picks puts the LAN
/// pairs side by side with the 22 Mbit/s link between them, and its window is priced with those links.
static void test_pool_order_follows_links() {
    SplitModel m;
    m.layer_arena_bytes.assign(48, (int64_t) 1 << 30);
    const int64_t ram = (int64_t) 13 << 30;
    NodeCap a{"a", 0, ram, 0.5}, b{"b", 0, ram, 0.5}, c{"c", 0, ram, 0.5}, d{"d", 0, ram, 0.5};
    for (NodeCap* n : {&a, &b, &c, &d}) n->up_mbit = n->down_mbit = 5;
    join_lan(a, b);
    join_lan(c, d);
    b.link_mbit["c"] = c.link_mbit["b"] = 22;
    const SplitPlan best = auto_pool(m, {a, c, b, d});
    const double net = 4.0 * (1.2 + 51216.0 / 117500.0) + 2.0 * (1.2 + 51216.0 / 2750.0);
    CHECK(best.ok && best.order == std::vector<int>({0, 2, 1, 3}) && std::fabs(best.ms - (24.0 + net)) < 1e-9);
}

int main() {
    test_parse_split();
    test_split();
    test_rank_for_range();
    test_measured_split();
    test_split_kv_and_failures();
    test_link_cost();
    test_chain_and_ring();
    test_pool_order();
    test_slow_link_measurement();
    test_prompt_measurement();
    test_request_objective();
    test_prompt_shares_a_middle_upload();
    test_relay_night();
    test_four_pcs_slow_middle_link();
    test_unmarked_links_share_like_pc_numbers();
    test_ring_one_slow_link();
    test_pool_order_follows_links();
    if (failures) { std::fprintf(stderr, "%d check(s) failed\n", failures); return 1; }
    std::printf("stage_split_test: all checks passed\n");
    return 0;
}
