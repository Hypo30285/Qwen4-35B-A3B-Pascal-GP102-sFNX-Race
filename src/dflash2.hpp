// DFlash 2 block-diffusion speculative drafter for Qwen3.8-27B (FNX_MODEL=27b) & Qwen4-35B-A3B (FNX_MODEL=qwen4_35b).
// Runs the 5-layer DFlash2 draft model tensor-parallel across all NCARD GPUs (BAR1 P2P),
// sharing the target model's CPU token embeddings and sharded 6+2 LM head, while keeping
// selector_predecessor / selector_successor in mmap'd host memory (0 MiB VRAM).
#pragma once

#include <array>
#include <cstdint>
#include <cuda_fp16.h>
#include <string>
#include <utility>
#include <vector>

#include "gguf.hpp"
#include "model.hpp"

namespace fnx {

#if FNX_27B || FNX_Q4_35B

constexpr int DF_NL_MAX = 8;
constexpr int DF_NTAP_MAX = 8;
constexpr int DF_HD = 128;
constexpr int DF_NROT = 128;
constexpr int DF_KV_CAP = 2080;   // >= swa_window (2048) + MAXT (16) + alignment margin
constexpr int DF_CK = 2;
constexpr int DF_CG = 16;
constexpr int DF_NGROUPS = N / DF_CG;
constexpr int DF_CPROJ = 2 * DF_CK * DF_NGROUPS;
constexpr int DF_ASPLIT = 16;

constexpr int DF_NQH = FNX_Q4_35B ? 16 : 32;
constexpr int DF_NKVH = FNX_Q4_35B ? 2 : 8;
constexpr int DF_NQ = DF_NQH / NCARD;
constexpr int DF_NKV = DF_NKVH / NCARD;
constexpr int DF_QPK = DF_NQ / DF_NKV;
constexpr int DF_QKV = (DF_NQ + 2 * DF_NKV) * DF_HD;

constexpr int df_fd_lo(int n, int c) {
    return 32 * (c * (FFD / 32 / n) + (c < FFD / 32 % n ? c : FFD / 32 % n));
}

struct DFlash2Buf {
    float* taps[DF_NTAP_MAX] = {};
    float* inj_enc = nullptr;
    float* inj_tmp = nullptr;
    float* inj_kv = nullptr;
    void* inj_xq = nullptr;
    int8_t* inj_xtq = nullptr;
    float* inj_xtd = nullptr;
    int* inj_ctl = nullptr;
    float *R = nullptr, *norm = nullptr, *dyn = nullptr, *qkv = nullptr, *apart = nullptr, *gu = nullptr, *bo = nullptr;
    float* mask_emb = nullptr;        // pre-uploaded (B - 1) * N mask_token_id embeddings
    float* gate = nullptr;            // card 0 only: [MAXT * selector_rank]
    float* head_logits = nullptr;
    __half* blk_kv = nullptr;
    void *xq = nullptr, *aq = nullptr, *hq = nullptr, *head_xq = nullptr;
    int8_t *xtq = nullptr, *atq = nullptr, *htq = nullptr, *head_xtq = nullptr;
    float *xtd = nullptr, *atd = nullptr, *htd = nullptr, *head_xtd = nullptr;
    float* tk_v = nullptr;
    int* tk_i = nullptr;
    unsigned* tk_err = nullptr;
    int* ctl = nullptr;               // [2]: {pos0, ring_tag}
    int* zero_pen = nullptr;
    float* dummy_par = nullptr;
};

struct DFlash2LayerW {
    const float* attn_norm = nullptr;
    const float* ffn_norm = nullptr;
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;
    const float* attn_conv_base = nullptr;   // [2][DF_CK][N] F32
    const float* ffn_conv_base = nullptr;    // [2][DF_CK][N] F32
    DW attn_conv_proj;                       // [DF_CPROJ, N] Q8S (replicated)
    DW ffn_conv_proj;                        // [DF_CPROJ, N] Q8S (replicated)
    DW wqkv;                                 // [DF_QKV, N] Q8S (card's Q, K, V heads stacked)
    DW wkv;                                  // view into wqkv rows [DF_NQ * DF_HD .. DF_QKV) (0 extra VRAM)
    DW wo;                                   // [N, DF_NQ * DF_HD] Q8S (col-sliced by card Q heads)
    DW ffn_gu;                               // [2 * ffs, N] Q8S (row-sliced by [fd0, fd1))
    DW ffn_down;                             // [N, ffs] Q8S (col-sliced by [fd0, fd1))
};

struct DFlash2Card {
    int dev = 0;
    std::vector<DFlash2LayerW> L;
    std::vector<DW> fc_slices;               // [n_tap] column slices [N, N] Q8S (replicated)
    const float* enc_norm = nullptr;         // [N] F32
    const float* out_norm = nullptr;         // [N] F32
    DW selector_hidden;                      // [rank, N] Q8S (card 0 only)
    std::vector<void*> allocs;
};

struct DFlash2 {
    Gguf g;
    int n_layer = 0;
    int block_size = 0;
    int mask_token_id = 0;
    int swa_window = 0;
    int conv_kernel = 0;
    int conv_group = 0;
    int selector_rank = 0;
    int selector_top_k = 0;
    float eps = 1e-6f;
    float rope_base = 1e7f;
    float logit_scale = 0.0f;
    float softcap = 0.0f;
    float p_min = 0.0f;
    float p_cum_min = 0.0f;
    int min_drafts = 2;
    bool softcap_post = false;
    bool causal = false;
    std::vector<int> target_layers;
    int tap_slot[NL];

    const uint8_t* sel_prev_q8 = nullptr;    // mmap host pointer: [vocab, rank] Q8_0
    const uint8_t* sel_next_q8 = nullptr;    // mmap host pointer: [vocab, rank] Q8_0
    size_t sel_row_bytes = 0;
    int vocab = 0;

    std::vector<DFlash2Card> cards;

    DFlash2(const Model& m, const std::string& gguf_path);
    ~DFlash2();
    DFlash2(const DFlash2&) = delete;
    DFlash2& operator=(const DFlash2&) = delete;

    // CPU-side DFlash2 selector lattice walk over the top-K LM-head candidates per mask slot (rows 0..n_draft-1).
    // When temp > 0 and rng_state != nullptr, samples from softmax(scores / temp) and optionally emits
    // (token_id, q_prob) distributions into out_probs for exact speculative rejection sampling.
    void select_drafts(int anchor_id, int n_draft, const float* gate_host,
                       const std::vector<std::vector<std::pair<float, int>>>& topk_rows,
                       std::vector<int>& out_drafts,
                       std::vector<std::vector<std::pair<int, double>>>* out_probs = nullptr,
                       float temp = 0.0f, uint64_t* rng_state = nullptr) const;
};

#else

struct DFlash2 {
    DFlash2(const Model&, const std::string&) {}
};

#endif

}  // namespace fnx
