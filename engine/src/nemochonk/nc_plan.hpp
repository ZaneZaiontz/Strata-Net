// engine/src/nemochonk/nc_plan.hpp - what the pool's planner asks the engine: --plan-sizes and --plan-split.  No CUDA,
// so they work on a PC whose cards are busy or absent: nc_plan_test.cpp.
#pragma once

#include "nc_config.hpp"
#include "nc_engine_opts.hpp"
#include "strata/net/stage_split_facts.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace strata::nemochonk {

/// The chunk --plan-sizes counts with when --chunk is 0: the engine then picks 256 to 4096 from the free VRAM.
constexpr int64_t kPlanAutoChunk = 1024;
/// VRAM used on each card on top of what --plan-sizes counts: the CUDA context, cuBLAS and rounding.  Set above
/// the 500 to 610 MiB that two loads of the 95B model needed for it on a 10 GiB card.
constexpr int64_t kPlanContextMib = 640;

/// "a,b,c" for the per-block lines.
inline std::string nc_plan_list(const std::vector<uint64_t>& v) {
    std::string s;
    for (uint64_t x : v) s += (s.empty() ? "" : ",") + std::to_string(x);
    return s;
}

/// The block a tensor name belongs to ("blk.7.attn_q.weight" gives 7), -1 for a tensor outside the blocks.
inline int nc_plan_block_of(const std::string& name) {
    return name.rfind("blk.", 0) == 0 ? std::atoi(name.c_str() + 4) : -1;
}

/// The VRAM of a dense tensor: its bytes in the file, or its BF16 size for MXFP4.  From 1 MiB on it is rounded up to
/// 2 MiB pages, as CUDA allocates them.  The small F32 norms and convolutions are counted as they are in the file, but
/// the engine keeps them as BF16.
inline uint64_t nc_plan_card_bytes(const GgufTensorInfo& t) {
    const uint64_t bytes = t.qtype == NcQuantType::MXFP4_BLK ? t.nbytes / 17 * 64 : t.nbytes;
    const uint64_t page = 2ull << 20;
    return bytes < page / 2 ? bytes : (bytes + page - 1) / page * page;
}

/// The bytes of one expert of block `b` as NcEngine lays it out in a cache slot, 0 for a block without experts.
/// False with `err` for expert types the engine does not load.
inline bool nc_plan_slot_bytes(const NcGgufDir& gguf, const NcConfig& cfg, int b, uint64_t& slot, std::string& err) {
    slot = 0;
    if (cfg.blocks[(size_t)b].ffn != FfnKind::MOE) return true;
    const std::string pre = "blk." + std::to_string(b);
    const GgufTensorInfo* up = gguf.find(pre + ".ffn_up_exps.weight");
    const GgufTensorInfo* down = gguf.find(pre + ".ffn_down_exps.weight");
    if (!up || !down) { err = "missing GGUF routed expert tensors for " + pre; return false; }
    const bool mxfp4 = up->qtype == NcQuantType::MXFP4_BLK && down->qtype == NcQuantType::MXFP4_BLK;
    if (!mxfp4 && !(nc_qtype_is_kquant(up->qtype) && nc_qtype_is_kquant(down->qtype))) {
        err = "unsupported GGUF expert types " + std::to_string(up->gguf_type) + " and " +
              std::to_string(down->gguf_type) + " in " + pre;
        return false;
    }
    const uint64_t pad = mxfp4 ? 0 : 15, n = (uint64_t)cfg.num_experts;
    slot = ((up->nbytes / n + pad) & ~pad) + ((down->nbytes / n + pad) & ~pad);
    return true;
}

/// The VRAM one token of context takes in block `b`: its K/V in the format of --kv and its indexer row, 0 for a block
/// without attention.
inline uint64_t nc_plan_token_bytes(const NcConfig& cfg, const NcEngineOpts& o, int b) {
    if (cfg.blocks[(size_t)b].mixer != MixerKind::DSA_MQA) return 0;
    return 2 * nc_kv_row_bytes(cfg.head_dim, o.kv_type) + (uint64_t)cfg.dsa_head_dim * 2;
}

/// The VRAM of a block's running state: the K/V and indexer cache of an attention block, else the convolution and
/// recurrence state with the six older copies a draft rollback needs.  The copies are always counted: a stage worker has
/// them even when nothing drafts, and --plan-sizes does not know which PC a block goes to.
inline uint64_t nc_plan_state_bytes(const NcConfig& cfg, const NcEngineOpts& o, int b) {
    if (cfg.blocks[(size_t)b].mixer == MixerKind::DSA_MQA)
        return (uint64_t)o.max_ctx * nc_plan_token_bytes(cfg, o, b);
    return 7 * ((uint64_t)cfg.gdp_conv_dim() * 3 * 2 +
                (uint64_t)cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim * 4);
}

/// The experts one buffer for copied cold experts holds, for experts of `slot_max` bytes.
inline uint64_t nc_plan_staged_experts(uint64_t slot_max) {
    return slot_max ? std::clamp<uint64_t>((32ull << 20) / slot_max, 4, 32) : 0;
}

/// The VRAM of the two buffers for copied cold experts, with the lists of `T` tokens that pick `K` experts each.
inline uint64_t nc_plan_stage_bytes(uint64_t slot_max, uint64_t T, uint64_t K) {
    return 2 * (nc_plan_staged_experts(slot_max) * slot_max + T * K * (sizeof(GpuExpertGroup) + 8));
}

/// An upper limit for the VRAM of the buffers NcEngine::load allocates on each card, whatever blocks it holds: the work
/// rows of a prompt chunk, the indexer's scores, and the room to unpack a dense weight and to stage experts.
/// Not for cards without BF16 tensor cores (before RTX 30), which need more room to unpack.
inline uint64_t nc_plan_scratch_bytes(const NcConfig& cfg, const NcEngineOpts& o, uint64_t slot_max) {
    const uint64_t T = o.max_chunk > 0 ? (uint64_t)o.max_chunk : (uint64_t)kPlanAutoChunk;
    const uint64_t H = cfg.dim, K = cfg.num_experts_per_tok, L = cfg.expert_latent_dim, I = cfg.expert_hidden_dim;
    const uint64_t heads = cfg.gdp_n_v_heads * (1 + cfg.gdp_num_householder), q = cfg.n_heads * cfg.head_dim;
    const uint64_t kv = 2 * cfg.head_dim, idx = cfg.dsa_head_dim, idx_heads = cfg.dsa_n_heads;
    const uint64_t conv = cfg.gdp_conv_dim(), gate = cfg.gdp_o_dim();
    const uint64_t gdp_fused = conv + gate + heads, dsa_fused = q + kv * cfg.n_kv_heads + idx + idx_heads;

    const uint64_t bf16 = 9 * H + gdp_fused + dsa_fused + 2 * conv + 3 * gate + heads + 2 * q + kv +
                          idx_heads * idx + 2 * idx + idx_heads + cfg.hidden_dim + I + 2 * L + K * I;
    const uint64_t words = cfg.num_residuals * H + cfg.dsa_topk + q + 2 * cfg.n_heads + cfg.num_experts + 3 * L + 4 * K;
    const uint64_t images = (1 + K) * nc_act_img_col_bytes((int)L) + K * nc_act_img_col_bytes((int)I);
    const uint64_t groups = K * (4 * sizeof(void*) + sizeof(GpuExpertGroup));
    const uint64_t rows = T * (2 * bf16 + 4 * words + images + groups);

    const uint64_t scores = 4 * (uint64_t)o.max_ctx * (std::min<uint64_t>(T, 32) + 1);
    const uint64_t widest = std::max<uint64_t>(gdp_fused, cfg.hidden_dim);
    const uint64_t unpack = 2 * std::max(widest * H, 2 * T * (widest + H));
    return rows + scores + unpack + nc_plan_stage_bytes(slot_max, T, K);
}

/// What the pool needs to know about the model, from the GGUF header alone, as `key=value` lines with
/// one value per block where a line has a list.  The lines and their meaning are those of `strata --plan-sizes` and of
/// the FACTS file of docs/REMOTE_STAGE.md, but for cache_token_bytes, which the pool page reads.  The work buffers are in
/// vram_keep_*_mib, which the reader takes off every card, and not in session_base_bytes, which it counts once per PC.
/// A node keeps --vram-reserve-later-mib free when given, as with `strata`.  The row sizes are fp32; the reader halves
/// those it sends as bf16.
inline bool nc_plan_lines(const NcEngineOpts& o, std::string& lines, std::string& err) {
    NcGgufDir gguf;
    NcConfig cfg;
    if (o.load_mtp) { err = "--mtp is not counted: leave it out"; return false; }
    if (o.max_chunk <= 0)
        std::fprintf(stderr, "strata-nemochonk: --plan-sizes: no --chunk, counted as %lld\n", (long long)kPlanAutoChunk);
    if (!gguf.open(o.model_dir, err) || !parse_nc_config_from_gguf(gguf, cfg, err)) return false;
    if (cfg.num_experts <= 0) { err = "nemochonk.expert_count must be more than 0"; return false; }

    const int n = cfg.num_blocks();
    std::vector<uint64_t> slots((size_t)n), arenas((size_t)n), session((size_t)n), token((size_t)n);
    for (int b = 0; b < n; ++b) {
        uint64_t& slot = slots[(size_t)b];
        if (!nc_plan_slot_bytes(gguf, cfg, b, slot, err)) return false;
        arenas[(size_t)b] = ((slot + 63) & ~uint64_t(63)) * (uint64_t)cfg.num_experts;
        session[(size_t)b] = nc_plan_state_bytes(cfg, o, b);
        token[(size_t)b] = nc_plan_token_bytes(cfg, o, b);
    }
    uint64_t head = 0;
    for (const auto& [name, t] : gguf.tensors()) {
        const int b = nc_plan_block_of(name);
        if (b >= n || name.find("_exps.") != std::string::npos) continue;
        if (t.qtype == NcQuantType::UNKNOWN) {
            err = "unsupported GGUF dtype " + std::to_string(t.gguf_type) + " for " + name;
            return false;
        }
        if (name == "token_embd.weight") continue;
        (b < 0 ? head : session[(size_t)b]) += nc_plan_card_bytes(t);
    }
    const uint64_t scratch = nc_plan_scratch_bytes(cfg, o, *std::max_element(slots.begin(), slots.end()));
    const auto mib = [](uint64_t bytes) { return (int64_t)((bytes + (1u << 20) - 1) >> 20); };
    const auto keep = [&](double reserve_gib) { return kPlanContextMib + mib(scratch) + (int64_t)std::ceil(reserve_gib * 1024.0); };
    const double node_reserve = o.vram_reserve_later_gib >= 0.0 ? o.vram_reserve_later_gib : o.vram_reserve_gib;
    const int row = cfg.num_residuals * cfg.dim * (int)sizeof(float);

    lines = "layers=" + std::to_string(n) + "\nexperts=" + std::to_string(cfg.num_experts) + "\nslot_bytes=" +
            nc_plan_list(slots) + "\nlayer_arena_bytes=" + nc_plan_list(arenas) + "\nsession_base_bytes=0\nsession_layer_bytes=" +
            nc_plan_list(session) + "\nkv_host_layer=0\nvram_keep_main_mib=" +
            std::to_string(keep(o.vram_reserve_gib) + mib(head)) + "\nvram_keep_node_mib=" + std::to_string(keep(node_reserve)) +
            "\nrow_bytes=" + std::to_string(row) + "\nprompt_row_bytes=" + std::to_string(row) + "\ndrafter_rows=0\ncache_token_bytes=" +
            nc_plan_list(token) + "\n";
    return true;
}

/// `--plan-sizes`: prints nc_plan_lines, or why there are none.  Returns the exit code.
inline int nc_plan_sizes(const NcEngineOpts& o) {
    std::string lines, err;
    if (!nc_plan_lines(o, lines, err)) {
        std::fprintf(stderr, "strata-nemochonk: --plan-sizes: %s\n", err.c_str());
        return 1;
    }
    std::fputs(lines.c_str(), stdout);
    return 0;
}

/// `--plan-split FACTS`: the planner's answer for the facts file at `path` as one line of JSON, with the exit codes of
/// `strata --plan-split`: 0 for a split, 2 for bad facts, 3 when nothing fits.  A profile is refused: the facts name
/// one in the format of the Flash Next engine, which this engine does not read.
inline int nc_plan_split(const std::string& path) {
    strata::pool::SplitFacts facts;
    std::string err;
    bool ok = strata::pool::read_split_facts(path, facts, err);
    if (ok && !facts.profile.empty()) {
        err = "this engine reads no profile: leave it out";
        ok = false;
    }
    if (!ok) {
        std::fprintf(stderr, "strata-nemochonk: --plan-split FACTS: %s\n", err.c_str());
        return 2;
    }
    const strata::pool::SplitPlan plan = strata::pool::plan_split_facts(facts);
    std::printf("%s\n", strata::pool::split_plan_json(facts, plan).c_str());
    return plan.ok ? 0 : 3;
}

}  // namespace strata::nemochonk
