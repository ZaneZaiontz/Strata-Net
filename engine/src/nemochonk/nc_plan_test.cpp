// engine/src/nemochonk/nc_plan_test.cpp - --plan-sizes (nc_plan.hpp) without a card: the lines for a small GGUF against
// sizes worked out here, the work buffers of the 95B model, and --cold-min-tokens (nc_cold_prefill.hpp).
#include "nc_cold_prefill.hpp"
#include "nc_plan.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>

using namespace strata::nemochonk;

namespace {

int g_fail = 0;

/// Counts a failure and prints which check it was.
void check(bool ok, const char* what) {
    if (ok) return;
    std::printf("FAIL: %s\n", what);
    ++g_fail;
}

struct Tensor {
    std::string name;
    uint32_t type;
    std::vector<uint64_t> dims;
    uint64_t bytes;
};

/// Writes a GGUF header with these values and tensors, and zeros for their data.
void write_gguf(const std::string& path, const std::vector<std::pair<std::string, std::vector<uint32_t>>>& values,
                const std::vector<Tensor>& tensors) {
    std::ofstream f(path, std::ios::binary);
    const auto put = [&f](auto v) { f.write(reinterpret_cast<const char*>(&v), sizeof v); };
    const auto text = [&](const std::string& s) {
        put((uint64_t)s.size());
        f << s;
    };
    f << "GGUF";
    put(uint32_t{3});
    put((uint64_t)tensors.size());
    put((uint64_t)values.size() + 1);
    text("general.architecture");
    put(uint32_t{8});
    text("nemochonk");
    for (const auto& [key, v] : values) {
        text("nemochonk." + key);
        put(uint32_t{v.size() > 1 ? 9u : 4u});
        if (v.size() > 1) {
            put(uint32_t{4});
            put((uint64_t)v.size());
        }
        for (const uint32_t x : v) put(x);
    }
    uint64_t at = 0;
    for (const Tensor& t : tensors) {
        text(t.name);
        put((uint32_t)t.dims.size());
        for (const uint64_t d : t.dims) put(d);
        put(t.type);
        put(at);
        at += (t.bytes + 31) / 32 * 32;
    }
    const uint64_t header = ((uint64_t)f.tellp() + 31) / 32 * 32;
    f.close();
    std::filesystem::resize_file(path, header + at);
}

/// True when `lines` has the line `line`.
bool has(const std::string& lines, const std::string& line) {
    return ("\n" + lines).find("\n" + line + "\n") != std::string::npos;
}

/// The model's config from the header at `path`.
NcConfig cfg_of(const std::string& path) {
    NcGgufDir gguf;
    NcConfig cfg;
    std::string err;
    check(gguf.open(path, err) && parse_nc_config_from_gguf(gguf, cfg, err), "the header is read");
    return cfg;
}

/// The whole number of the line `key`=N.
uint64_t number(const std::string& lines, const std::string& key) {
    return std::strtoull(lines.c_str() + ("\n" + lines).find("\n" + key + "=") + key.size() + 1, nullptr, 10);
}

/// The VRAM the pool takes off a node's `cards` cards before its blocks: the keep once per card, the base once per PC.
uint64_t node_charge(const std::string& lines, uint64_t cards) {
    return cards * (number(lines, "vram_keep_node_mib") << 20) + number(lines, "session_base_bytes");
}

/// Three blocks: a dense one, attention with MXFP4 experts, and one with Q4_K experts whose size needs padding.
void test_small_model(const std::string& path) {
    constexpr uint64_t MXFP4_EXPERT = 2 * 256 * 512 / 32 * 17, Q4_EXPERT = 2 * 256 * 768 / 256 * 144;
    write_gguf(path,
               {{"block_count", {3}}, {"embedding_length", {256}}, {"expert_count", {4}}, {"expert_used_count", {2}},
                {"moe_latent_size", {256}}, {"vocab_size", {100}}, {"attention.head_count", {4}},
                {"attention.key_length", {32}}, {"attention.indexer.key_length", {16}}, {"hyper_connection.count", {3}},
                {"ssm.group_count", {2}}, {"ssm.state_size", {16}}, {"ssm.time_step_rank", {2}}, {"ssm.inner_size", {16}},
                {"feed_forward_length", {512, 0, 0}}, {"expert_feed_forward_length", {0, 512, 768}},
                {"attention.head_count_kv", {0, 1, 0}}},
               {{"token_embd.weight", 30, {256, 100}, 256 * 100 * 2},
                {"output.weight", 30, {256, 100}, 256 * 100 * 2},
                {"blk.0.ffn_up.weight", 12, {256, 512}, 512 * 144},
                {"blk.1.attn_q.weight", 39, {256, 128}, 256 * 128 / 32 * 17},
                {"blk.1.ffn_up_exps.weight", 39, {256, 512, 4}, 256 * 512 * 4 / 32 * 17},
                {"blk.1.ffn_down_exps.weight", 39, {512, 256, 4}, 256 * 512 * 4 / 32 * 17},
                {"blk.2.ffn_up_exps.weight", 12, {256, 768, 4}, 256 * 768 * 4 / 256 * 144},
                {"blk.2.ffn_down_exps.weight", 12, {768, 256, 4}, 256 * 768 * 4 / 256 * 144}});
    NcEngineOpts o;
    o.model_dir = path;
    o.max_ctx = 1000;
    o.max_chunk = 64;
    std::string lines, err;
    const bool ok = nc_plan_lines(o, lines, err);
    if (!ok) std::printf("%s\n", err.c_str());
    constexpr uint64_t STATE = 7 * ((32 + 96 + 48) * 3 * 2 + 2 * 8 * 16 * 4);
    check(ok && has(lines, "layers=3") && has(lines, "experts=4"), "blocks and experts");
    check(has(lines, "slot_bytes=" + nc_plan_list({0, MXFP4_EXPERT, Q4_EXPERT})), "the size of one expert per block");
    check(has(lines, "layer_arena_bytes=" + nc_plan_list({0, 4 * MXFP4_EXPERT, 4 * Q4_EXPERT})), "the experts of a block in RAM");
    check(has(lines, "session_layer_bytes=" + nc_plan_list({512 * 144 + STATE, 256 * 128 * 2 + 1000 * (4 * 32 + 2 * 16), STATE})),
          "dense weights, K/V and state per block");
    check(has(lines, "row_bytes=3072") && has(lines, "prompt_row_bytes=3072") && has(lines, "drafter_rows=0"), "row sizes");
    const uint64_t card = (1024ull << 20) + nc_plan_scratch_bytes(cfg_of(path), o, Q4_EXPERT), page = 1ull << 20;
    check(node_charge(lines, 1) >= card && node_charge(lines, 1) < card + page, "one card: its reserve and work buffers");
    check(node_charge(lines, 2) >= 2 * card && node_charge(lines, 2) < 2 * (card + page), "two cards: both on each of them");
    check(number(lines, "vram_keep_main_mib") == number(lines, "vram_keep_node_mib") + 1, "the head on the main");
    o.vram_reserve_later_gib = 0.125;
    std::string later;
    check(nc_plan_lines(o, later, err) && number(later, "vram_keep_node_mib") + 256 == number(lines, "vram_keep_node_mib") &&
              number(later, "vram_keep_main_mib") == number(lines, "vram_keep_main_mib"),
          "--vram-reserve-later-mib is a node's reserve");
    o.vram_reserve_later_gib = -1.0;
    check(has(lines, "cache_token_bytes=0,160,0"), "the cache of one token per block");

    o.kv_type = NcKvType::Q8_0;
    check(nc_plan_lines(o, lines, err) && lines.find("," + std::to_string(256 * 128 * 2 + 1000 * (2 * 34 + 2 * 16)) + ",") != std::string::npos,
          "--kv q8_0 takes less");
    check(has(lines, "cache_token_bytes=0,100,0"), "one token with --kv q8_0");
    o.load_mtp = true;
    check(!nc_plan_lines(o, lines, err) && err.find("--mtp") == 0, "--mtp is refused");
    o.load_mtp = false;
    o.model_dir += ".none";
    check(!nc_plan_lines(o, lines, err) && err.find("does not exist") != std::string::npos, "a missing file is named");
}

/// The cache of one token in an attention block of the 95B model (NcConfig's defaults), in each --kv format.
void test_token_bytes() {
    NcConfig cfg;
    cfg.blocks.resize(2);
    cfg.blocks[1].mixer = MixerKind::DSA_MQA;
    NcEngineOpts o;
    check(nc_plan_token_bytes(cfg, o, 0) == 0 && nc_plan_token_bytes(cfg, o, 1) == 1280, "1,280 bytes in bf16");
    o.kv_type = NcKvType::Q8_0;
    check(nc_plan_token_bytes(cfg, o, 1) == 800, "800 bytes in q8_0");
    o.kv_type = NcKvType::Q4_0;
    check(nc_plan_token_bytes(cfg, o, 1) == 544, "544 bytes in q4_0");
}

/// The work buffers of the 95B model (NcConfig's defaults, MXFP4 experts) at a context of 65,536.
void test_work_buffers() {
    NcConfig cfg;
    NcEngineOpts o;
    o.max_ctx = 65536;
    o.max_chunk = 1024;
    const uint64_t mib = nc_plan_scratch_bytes(cfg, o, 3342336) >> 20;
    check(mib >= 600 && mib <= 630, "about 614 MiB at chunk 1024");
    o.max_chunk = 4096;
    check(nc_plan_scratch_bytes(cfg, o, 3342336) >> 20 > 2000, "more than 2,000 MiB at chunk 4096");
}

/// Where the experts of a prompt chunk that are not in VRAM are computed, with and without --cold-min-tokens.
void test_cold_experts() {
    const size_t tokens[] = {1, 6, 7, 300};
    const auto on_gpu = [&](bool gpu_way, int min_tokens) {
        std::string s;
        for (size_t n : tokens) s += nc_cold_to_gpu(gpu_way, n, min_tokens) ? 'G' : 'C';
        return s;
    };
    check(on_gpu(false, 1) == "CCCC" && on_gpu(true, 1) == "GGGG", "switch off: the whole chunk goes one way");
    check(on_gpu(true, 7) == "CCGG", "7 tokens: only experts with 7 or more go to the GPU");
    check(on_gpu(false, 7) == "CCCC", "a chunk too short for the GPU stays on the CPU");

    check(nc_cold_break_even(3342336, 26.2, 13) == 12, "break-even on a 26.2 GB/s link");
    check(nc_cold_break_even(3342336, 6.4, 13) == 23, "break-even on a 6.4 GB/s link");
    check(nc_cold_break_even(3342336, 26.2, 5) == 12, "fewer threads do not lower the break-even");
    check(nc_cold_break_even(3342336, 26.2, 26) == 24, "twice the threads double the break-even");

    check(nc_cold_copy_all_from(36.0, 32, 256, false) == 32 && nc_cold_copy_all_from(22.0, 12, 512, false) == 512,
          "a fast link: all are copied");
    check(nc_cold_copy_all_from(22.0, 13, 512, false) == 0 && nc_cold_copy_all_from(21.9, 12, 512, false) == 0 &&
          nc_cold_copy_all_from(22.0, 12, 511, false) == 0, "more threads, a slower link or a shorter chunk: none are");
    check(nc_cold_copy_all_from(33.1, 5, 1024, true) == 0 && nc_cold_copy_all_from(33.1, 4, 1024, true) == 512 &&
          nc_cold_copy_all_from(36.0, 5, 1024, true) == 32, "auto copies all with 4 threads or from 36 GB/s, else it chooses");

    int n = 5;
    check(NcEngineOpts().cold_min_tokens == kNcColdAuto, "auto by default");
    check(nc_read_cold_min_tokens("0", n) && n == 0, "0 is off");
    check(nc_read_cold_min_tokens("auto", n) && n == kNcColdAuto, "auto");
    check(nc_read_cold_min_tokens("16", n) && n == 16, "a number of tokens");
    for (const char* bad : {"", "-1", "8x", "on", "99999999999"}) check(!nc_read_cold_min_tokens(bad, n), bad);
}

}  // namespace

int main() {
    const std::string path =
        (std::filesystem::temp_directory_path() / ("nc_plan_test_" + std::to_string(std::random_device{}()) + ".gguf")).string();
    test_small_model(path);
    test_token_bytes();
    test_work_buffers();
    test_cold_experts();
    std::error_code ec;
    std::filesystem::remove(path, ec);
    if (g_fail == 0) std::printf("nc_plan_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
