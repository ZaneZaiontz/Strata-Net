// engine/src/nemochonk/nc_engine_opts.hpp - the engine's options and the sizes of its buffers' elements.  No CUDA includes:
// nc_plan.hpp works the VRAM out from these in a build without CUDA too.
#pragma once

#include "nc_gguf.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::nemochonk {

enum class NcKvType : uint8_t {
    BF16 = 0,
    Q8_0 = 1,
    Q4_0 = 2,
    FP8  = 3,
};

inline size_t nc_kv_row_bytes(int head_dim, NcKvType kv_type) {
    switch (kv_type) {
        case NcKvType::Q8_0: return (size_t)(head_dim / 32) * 34u;
        case NcKvType::Q4_0: return (size_t)(head_dim / 32) * 18u;
        case NcKvType::FP8:  return (size_t)head_dim;  // E4M3 codes (plus separate 4 B/row scale plane)
        case NcKvType::BF16:
        default:             return (size_t)head_dim * sizeof(uint16_t);
    }
}

inline const char* nc_kv_type_name(NcKvType kv_type) {
    switch (kv_type) {
        case NcKvType::Q8_0: return "q8_0";
        case NcKvType::Q4_0: return "q4_0";
        case NcKvType::FP8:  return "fp8";
        case NcKvType::BF16:
        default:             return "bf16";
    }
}

// Decode Q8_1 activation image geometry (16-byte aligned: int8 q[K], float d[K/32], float s[K/32])
inline size_t nc_act_img_dsz(int K) noexcept {
    return ((((size_t)(K >> 5)) * 4u) + 15u) & ~size_t(15);
}
inline size_t nc_act_img_col_bytes(int K) noexcept {
    return (size_t)K + 2u * nc_act_img_dsz(K);
}

struct GpuExpertGroup {
    const uint8_t* w1_packed;
    const uint8_t* w1_scale;
    const uint8_t* w2_packed;
    const uint8_t* w2_scale;
    int32_t tok_offset;
    int32_t count;        // 1..8 tokens in this group
};

struct NcEngineOpts {
    std::string model_dir;
    std::vector<int> gpu_ids = {0};     // e.g. {0} for 1x3090, {0, 1} for 2x3090
    int peer_device = -1;               // >=0: asymmetric Peer Experts GPU (all dense/KV on gpu_ids[0], cold MoE tier on peer_device)
    int peer_direct_signal = -1;        // -1 = read STRATA_PEER_DIRECT_SIGNAL env (default 0), 0 = off, 1 = hardware mapped-flag handoff
    int split_block = -1;               // -1 = auto balanced split across gpu_ids
    int block_begin = 0;                // --stage-begin: first block loaded; above 0 there are no embeddings and no head
    int block_end = -1;                 // --stage-end: one past the last block loaded (-1 = all)
    int max_ctx = 8192;                 // max KV context length
    int max_chunk = 0;                  // max prefill chunk size (0 = auto: 256..4096 based on VRAM headroom)
    double vram_reserve_gib = 0.375;    // safety VRAM headroom per GPU (384 MiB)
    double vram_reserve_later_gib = -1.0;
    double vram_experts_cap_gib = -1.0; // <0 = use all remaining VRAM after dense+KV+scratch
    int cpu_threads = 0;                // 0 = auto
    int promote_thresh = 3;             // dynamic LRU promote threshold during decode (0 = off/static)
    int cold_min_tokens = -1;           // --cold-min-tokens N|auto: prompt chunks copy a cold expert to the GPU from N tokens on (-1 = auto, 0 = off)
    std::string expert_profile = "auto"; // --expert-profile PATH|auto|off: hot-expert preloading profile
    bool shortcut_overlap = true;       // overlap CPU cold experts with GPU mixer + shared + hot experts
    bool load_mtp = false;              // load mtp_layers.0 + mtp_linear for speculative drafting
    std::string mtp_dir;                // optional Safetensors dir supplying MTP head for GGUF models
    int mtp_depth = 3;                  // 1..5 draft steps when load_mtp=true
    int cuda_graph = -1;                // --cuda-graph 0|1, -1 = read STRATA_NC_CUDA_GRAPH (default off): replay each GDP block's
                                        // decode / verify segment (T <= 6) as one CUDA graph instead of ~20 launches
    bool mtp_adaptive = true;           // --mtp-adaptive 0|1: dynamically adapt draft depth to acceptance EMA
    bool mtp_sample = true;             // also draft for temperature > 0 (exact speculative sampling, step_mtp_sample)
    int lookup_min_match = 0;           // --lookup N: suffix-lookup min match (0 = off, 3 = recommended)
    int lookup_max_t = 5;               // --lookup-max-t N: max suffix-lookup draft tokens (1..5)
    bool elastic = false;               // --elastic: CUDA VMM dynamic KV <-> experts borrowing
    int kv_init_tokens = 4096;          // --kv-init: initial mapped KV tokens when elastic=true
    NcKvType kv_type = NcKvType::BF16;  // --kv: DSA K/V cache format (bf16 | q8_0 | q4_0)
    std::string mmproj_path;            // --mmproj PATH: optional GGUF Pixtral vision projector
    std::string dump_taps_dir;          // optional directory to dump FP32 layer taps for parity checks
    std::string dump_rows_dir;          // --dump-rows: optional directory for the rows leaving the last loaded block
    std::vector<int> dump_rows_at;      // --dump-rows-at: blocks whose entering rows are saved there too
    bool quiet = false;
};

}  // namespace strata::nemochonk
