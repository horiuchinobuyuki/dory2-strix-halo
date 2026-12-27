#pragma once

#include <cstdint>

#if D2S_USE_HIP
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>

namespace d2s {

// Low-M Wave32 vectorized BF16 GEMV (128-bit loads, FP32 accumulation)
// Y[M, N] = alpha * X[M, K] @ W[N, K]^T + beta * Y[M, N] (+ bias[N])
void launch_bf16_gemv_wave32(const hip_bfloat16* x,
                             const hip_bfloat16* w,
                             hip_bfloat16* y,
                             const hip_bfloat16* bias,
                             int M, int N, int K,
                             float alpha, float beta,
                             hipStream_t stream);

// Low-M BF16->FP32 GEMV (used for lm_head decode logits)
void launch_bf16_to_f32_gemv_wave32(const hip_bfloat16* x,
                                    const hip_bfloat16* w,
                                    float* y_f32,
                                    int M, int N, int K,
                                    hipStream_t stream);

// Medium-batch (M = 2..64) Wave32 BF16 WMMA GEMM (64-element chunk, 8KB LDS, zero VGPR spill)
// Y[M, N] = alpha * X[M, K] @ W[N, K]^T + beta * Y[M, N] (+ bias[N])
void launch_bf16_wmma_wave32(const hip_bfloat16* x,
                             const hip_bfloat16* w,
                             hip_bfloat16* y,
                             const hip_bfloat16* bias,
                             int M, int N, int K,
                             float alpha, float beta,
                             hipStream_t stream);

void launch_bf16_to_f32_wmma_wave32(const hip_bfloat16* x,
                                    const hip_bfloat16* w,
                                    float* y_f32,
                                    int M, int N, int K,
                                    hipStream_t stream);

// GPU Argmax over [B, V] FP32 logits -> [B] int32 token IDs (avoids 512 KiB/seq D2H copy!)
// Optional nan_flags[B] records 1 if any non-finite (NaN/Inf) logit was detected in row b.
void launch_argmax_f32(const float* logits, int32_t* out_ids,
                       int B, int V, hipStream_t stream,
                       int32_t* nan_flags = nullptr);

// In-place repetition penalty on [B, V] FP32 logits using deduplicated recent token lists per seq.
void launch_apply_repetition_penalty_f32(float* logits,
                                         const int32_t* recent_tokens,
                                         const int32_t* recent_offsets,
                                         const float* penalties,
                                         int B, int V,
                                         hipStream_t stream);

// 1-pass / exact GPU Temperature + Top-k + Top-p sampling over [B, V] FP32 logits with built-in NaN/Inf guard.
// temperatures[b] <= 0 or top_ks[b] == 1 takes the exact greedy fast path.
void launch_sample_logits_f32(const float* logits,
                              int32_t* out_ids,
                              int32_t* nan_flags,
                              const float* temperatures,
                              const int32_t* top_ks,
                              const float* top_ps,
                              const uint64_t* seeds,
                              int B, int V,
                              hipStream_t stream);

// Add BF16 bias vector to each row of Y[M, N] in-place
void launch_add_bias_bf16(hip_bfloat16* y, const hip_bfloat16* bias,
                          int M, int N, hipStream_t stream);

// Token embedding gather: out[t, :] = embed[token_ids[t], :]
void launch_embed_lookup_bf16(const hip_bfloat16* embed,
                              const int32_t* token_ids,
                              hip_bfloat16* out,
                              int T, int hidden_size,
                              hipStream_t stream);

// Pure RMSNorm (FP32 variance + rsqrt)
void launch_rmsnorm_bf16(const hip_bfloat16* x,
                         const hip_bfloat16* weight,
                         hip_bfloat16* out,
                         int T, int hidden_size, float eps,
                         hipStream_t stream);

// Fused RMSNorm + FiLM modulation (for Recurrent & Output block layers):
// normed = RMSNorm(x, weight, eps)
// out[t, d] = scale[row[t], d] * normed[t, d] + shift[row[t], d]
// sublayer_table has row stride = 3*H + adapter_rank: [scale(H), shift(H), gate(H), adapter_gate(R)]
void launch_rmsnorm_film_bf16(const hip_bfloat16* x,
                              const hip_bfloat16* weight,
                              const float* sublayer_table,
                              const int32_t* token_rows,
                              hip_bfloat16* out,
                              int T, int hidden_size, int table_stride, float eps,
                              hipStream_t stream);

// Adapter gate elementwise multiply: h_low[t, r] *= adapter_gate[row[t], r]
void launch_adapter_gate_mul_bf16(hip_bfloat16* h_low,
                                  const float* sublayer_table,
                                  const int32_t* token_rows,
                                  int T, int hidden_size, int rank, int table_stride,
                                  hipStream_t stream);

// Residual add (optional per-token FiLM branch gate):
// If sublayer_table == nullptr: x[t, d] += mixer_out[t, d]
// Else: x[t, d] += mixer_out[t, d] * gate[row[t], d]
void launch_residual_add_bf16(hip_bfloat16* x,
                              const hip_bfloat16* mixer_out,
                              const float* sublayer_table,
                              const int32_t* token_rows,
                              int T, int hidden_size, int table_stride,
                              hipStream_t stream);

// Bit-identical fused Residual Add (prev layer) + Pre-Norm (+ optional FiLM of next layer):
//   x[t, d] = bf16(x[t, d] + mixer_out[t, d] * (prev_table ? prev_gate[row, d] : 1))
//   normed[t, d] = RMSNorm(x[t, :], next_norm_w, eps)  [with next_table FiLM if non-null]
void launch_residual_add_rmsnorm_bf16(hip_bfloat16* x,
                                      const hip_bfloat16* mixer_out,
                                      const float* prev_table,
                                      const hip_bfloat16* next_norm_w,
                                      const float* next_table,
                                      const int32_t* token_rows,
                                      hip_bfloat16* normed_out,
                                      int T, int hidden_size, int table_stride, float eps,
                                      hipStream_t stream);

// In-place ReLU^2 activation: x = max(x, 0)^2
void launch_relu2_inplace_bf16(hip_bfloat16* x, size_t n, hipStream_t stream);

// Loop entry seam:
// Always computes loop_input = state + input_h.
// If loop == 0: x = loop_input.
// If loop > 0:  x = entry_scale[row] * RMSNorm(loop_input, entry_norm_w) + entry_shift[row] + input_mix[row] * input_h.
// seam_table has row stride = 4*H: [entry_scale(H), entry_shift(H), exit_gate(H), input_mix(H)]
void launch_loop_entry_seam_bf16(const hip_bfloat16* state,
                                 const hip_bfloat16* input_h,
                                 const hip_bfloat16* entry_norm_w,
                                 const float* seam_table,
                                 const int32_t* token_rows,
                                 hip_bfloat16* loop_input_out,
                                 hip_bfloat16* x_out,
                                 int T, int hidden_size, float eps, int loop,
                                 hipStream_t stream);

// Fused State Update + Loop Exit Seam + Active Mask:
// If loop_counts[t] > loop:
//   beta = sigmoid(proj_logits[t, d]) * softplus(base_alpha_raw[d])
//   ns = state + beta * (x - state)
//   state = state + exit_gate[row[t], d] * (ns - state)
void launch_state_update_exit_bf16(hip_bfloat16* state,
                                   const hip_bfloat16* x,
                                   const hip_bfloat16* proj_logits,
                                   const hip_bfloat16* base_alpha_raw,
                                   const float* seam_table,
                                   const int32_t* token_rows,
                                   const int32_t* loop_counts,
                                   int T, int hidden_size, int loop,
                                   hipStream_t stream);

// Causal Conv1d (kernel=4, no bias) + SiLU for GDP mixed_qkv slice inside in_proj_out.
// in_proj_out: [T, in_proj_dim], mixed_qkv starts at col offset = value_dim (3072), width = conv_dim (11264).
// conv_state:  [num_slots, conv_dim, 3] (BF16)
// conv_out:    [T, conv_dim] (BF16)
// Optional step_conv_out: when non-null (single-seq speculative verify of M tokens), saves intermediate
// post-token conv states for step=0..M-2 into [M-1, conv_dim, 3].
void launch_gdp_causal_conv1d_silu(const hip_bfloat16* in_proj_out,
                                   int in_proj_stride,
                                   int conv_col_offset,
                                   const hip_bfloat16* conv_weight,
                                   hip_bfloat16* conv_state,
                                   hip_bfloat16* conv_out,
                                   const int32_t* seq_starts,
                                   const int32_t* state_slots,
                                   const uint8_t* has_initial_state,
                                   int num_seqs, int conv_dim,
                                   hipStream_t stream,
                                   hip_bfloat16* step_conv_out = nullptr,
                                   int max_q_len = 1);

// Wave32 1-pass Householder m=3 Gated DeltaProduct kernel (handles BOTH Decode & Prefill!).
// 1 Wave32 (32 lanes) per (seq, v_head=0..95); lane == v_dim (0..31), holds S[lane, 0..63] in registers!
// conv_out: [T, 11264] = [v0,v1,v2 (3*3072) | k0,k1,k2 (3*512) | q (512)]
// in_proj_out: [T, 14720] with b at col offset b_col_offset (width 3*96) and a at a_col_offset (width 96)
// ssm_state: [num_slots, 96, 32, 64] (FP32)
// out: [T, 3072] (BF16)
// Optional step_ssm_out: when non-null (single-seq speculative verify of M tokens), saves intermediate
// post-token FP32 SSM states for step=0..M-2 into [M-1, 96, 32, 64].
void launch_gdp_wave32_fused(const hip_bfloat16* conv_out,
                             const hip_bfloat16* in_proj_out,
                             int in_proj_stride,
                             int b_col_offset,
                             int a_col_offset,
                             const hip_bfloat16* A_log,
                             const hip_bfloat16* dt_bias,
                             float* ssm_state,
                             hip_bfloat16* out,
                             const int32_t* seq_starts,
                             const int32_t* state_slots,
                             const uint8_t* has_initial_state,
                             int num_seqs, int max_q_len, int total_tokens,
                             int num_v_heads, int num_k_heads,
                             int head_v_dim, int head_k_dim,
                             int num_householder,
                             float* kq_pack_ws,
                             float* ba_pack_ws,
                             hipStream_t stream,
                             float* step_ssm_out = nullptr);

// Single-launch vectorized uint4 batched D2D copy across `num_layers` buffers:
//   dst_bases[l] + dst_byte_off  <--  src_bases[l] + src_byte_off  (nbytes, all 16-byte aligned)
// Used for zero-overhead GDP state snapshot/restore/rollback in Self-Speculative Decoding (loop_draft).
void launch_memcpy_batch_u4(void* const* dst_bases, size_t dst_byte_off,
                            const void* const* src_bases, size_t src_byte_off,
                            size_t nbytes, int num_layers, hipStream_t stream);

// Gated Group RMSNorm (norm_before_gate=False):
// y = x * silu(z), out = (y * rsqrt(mean_group(y^2) + eps)) * weight
// z is read from in_proj_out[:, 0:3072] with stride in_proj_stride.
void launch_gdp_gated_group_rmsnorm(const hip_bfloat16* x,
                                    const hip_bfloat16* z_base,
                                    int z_stride,
                                    const hip_bfloat16* weight,
                                    hip_bfloat16* out,
                                    int T, int value_dim, int group_size, float eps,
                                    hipStream_t stream);

// Write K/V into contiguous per-sequence KV cache (BF16) with optional last_loop stash handling.
// qkv: [T, q_dim + 2*kv_dim]
// k_cache, v_cache: [num_slots, max_seq_len, kv_heads, head_dim]
// stash: [max_tokens, 2*kv_dim] (non-null ONLY for recurrent attention in last_loop mode)
void launch_kv_cache_write_bf16(const hip_bfloat16* qkv,
                                int qkv_stride,
                                int q_dim, int kv_dim,
                                hip_bfloat16* k_cache,
                                hip_bfloat16* v_cache,
                                hip_bfloat16* stash,
                                const int32_t* token_seq_ids,
                                const int32_t* token_positions,
                                const int32_t* state_slots,
                                const int32_t* loop_counts,
                                int T, int max_seq_len,
                                int num_kv_heads, int head_dim,
                                int loop,
                                hipStream_t stream);

// Pre-allocated workspace for Chunked WY GDP Prefill (macro-blocked up to 4096 tokens)
struct GdpChunkWorkspace {
    hip_bfloat16* k_virt = nullptr;   // [3*max_T, 8, 64]
    hip_bfloat16* q_virt = nullptr;   // [max_T, 8, 64]
    hip_bfloat16* W = nullptr;        // [max_chunks, 96, 64, 64]
    hip_bfloat16* U = nullptr;        // [max_chunks, 96, 64, 32]
    hip_bfloat16* H_chunks = nullptr; // [max_chunks, 96, 32, 64]
    hip_bfloat16* V_new = nullptr;    // [max_chunks, 96, 64, 32]
    float*        g_cum = nullptr;    // [max_chunks, 96, 64]
};

void launch_gdp_chunked_prefill_single_seq(const hip_bfloat16* conv_out,
                                           const hip_bfloat16* in_proj_out,
                                           int in_proj_stride,
                                           int b_col_offset,
                                           int a_col_offset,
                                           const hip_bfloat16* A_log,
                                           const hip_bfloat16* dt_bias,
                                           float* ssm_state_slot,
                                           uint8_t has_initial_state,
                                           hip_bfloat16* out,
                                           GdpChunkWorkspace& ws,
                                           int T,
                                           int num_v_heads, int num_k_heads,
                                           int head_v_dim, int head_k_dim,
                                           int num_householder,
                                           hipStream_t stream);

// Causal NoPE GQA Full Attention (24 Q / 8 KV, head_dim=128, scale=1/sqrt(128))
// Dispatches to:
//   - Split-K=16 FlashDecoding for small-T decode
//   - FlashAttention-2 3:1 GQA Tiled Prefill (BQ=8, BC=32, 24x KV reuse) for prefill sequences
void launch_nope_gqa_attention_bf16(const hip_bfloat16* qkv,
                                    int qkv_stride,
                                    const hip_bfloat16* k_cache,
                                    const hip_bfloat16* v_cache,
                                    hip_bfloat16* attn_out,
                                    float* splitk_workspace,
                                    int max_splits,
                                    const int32_t* token_seq_ids,
                                    const int32_t* token_positions,
                                    const int32_t* seq_starts,
                                    const int32_t* state_slots,
                                    int num_seqs, int max_q_len,
                                    int T, int max_seq_len,
                                    int num_q_heads, int num_kv_heads, int head_dim,
                                    hipStream_t stream);

// -----------------------------------------------------------------------------
// Q8_0 Weight (block=64, planar int8 + FP32 scale) & Q8 Attention KV Kernels
// -----------------------------------------------------------------------------

void launch_quantize_bf16_to_q8_64(const hip_bfloat16* src,
                                   int8_t* dst_q,
                                   float* dst_scales,
                                   int N, int K,
                                   hipStream_t stream);

void launch_dequant_q8_64_to_bf16(const int8_t* src_q,
                                  const float* src_scales,
                                  hip_bfloat16* dst_bf16,
                                  int N, int K,
                                  hipStream_t stream);

void launch_q8_gemv_wave32(const hip_bfloat16* x,
                           const int8_t* w_q,
                           const float* w_scales,
                           hip_bfloat16* y,
                           const hip_bfloat16* bias,
                           int N, int K,
                           float alpha, float beta,
                           hipStream_t stream);

// Fused Q8 GEMV + Loop Adapter Gate Multiply (M == 1): y[n] = (x . w[n]) * table[row[0], gate_off + n]
void launch_q8_gemv_gated_wave32(const hip_bfloat16* x,
                                 const int8_t* w_q,
                                 const float* w_scales,
                                 const float* cond_table,
                                 const int32_t* token_rows,
                                 int table_stride,
                                 int gate_offset,
                                 hip_bfloat16* y,
                                 int N, int K,
                                 hipStream_t stream);

void launch_q8_to_f32_gemv_wave32(const hip_bfloat16* x,
                                  const int8_t* w_q,
                                  const float* w_scales,
                                  float* y_f32,
                                  int N, int K,
                                  hipStream_t stream);

void launch_q8_wmma_wave32(const hip_bfloat16* x,
                           const int8_t* w_q,
                           const float* w_scales,
                           hip_bfloat16* y,
                           const hip_bfloat16* bias,
                           int M, int N, int K,
                           float alpha, float beta,
                           hipStream_t stream);

void launch_q8_to_f32_wmma_wave32(const hip_bfloat16* x,
                                  const int8_t* w_q,
                                  const float* w_scales,
                                  float* y_f32,
                                  int M, int N, int K,
                                  hipStream_t stream);

void launch_kv_cache_write_q8(const hip_bfloat16* qkv,
                              int qkv_stride,
                              int q_dim, int kv_dim,
                              int8_t* k_cache_q8,
                              int8_t* v_cache_q8,
                              uint16_t* k_scales_f16,
                              uint16_t* v_scales_f16,
                              hip_bfloat16* stash,
                              const int32_t* token_seq_ids,
                              const int32_t* token_positions,
                              const int32_t* state_slots,
                              const int32_t* loop_counts,
                              int T, int kv_stride,
                              int num_kv_heads, int head_dim,
                              int loop,
                              hipStream_t stream);

void launch_nope_gqa_attention_q8(const hip_bfloat16* qkv,
                                  int qkv_stride,
                                  const int8_t* k_cache_q8,
                                  const int8_t* v_cache_q8,
                                  const uint16_t* k_scales_f16,
                                  const uint16_t* v_scales_f16,
                                  hip_bfloat16* attn_out,
                                  float* splitk_workspace,
                                  int max_splits,
                                  const int32_t* token_seq_ids,
                                  const int32_t* token_positions,
                                  const int32_t* seq_starts,
                                  const int32_t* state_slots,
                                  int num_seqs, int max_q_len,
                                  int T, int kv_stride,
                                  int num_q_heads, int num_kv_heads, int head_dim,
                                  hipStream_t stream,
                                  int draft_kv_window = 0);

// NoPE Bidirectional WHT_128 Q4H 4-bit KV Cache (64 bytes/tok/head + FP16 scale = 1.91x smaller than Q8!)
void launch_kv_cache_write_q4h(const hip_bfloat16* qkv,
                               int qkv_stride,
                               int q_dim, int kv_dim,
                               uint8_t* k_cache_q4h,
                               uint8_t* v_cache_q4h,
                               uint16_t* k_scales_f16,
                               uint16_t* v_scales_f16,
                               hip_bfloat16* stash,
                               const int32_t* token_seq_ids,
                               const int32_t* token_positions,
                               const int32_t* state_slots,
                               const int32_t* loop_counts,
                               int T, int kv_stride,
                               int num_kv_heads, int head_dim,
                               int loop,
                               hipStream_t stream);

void launch_nope_gqa_attention_q4h(const hip_bfloat16* qkv,
                                   int qkv_stride,
                                   const uint8_t* k_cache_q4h,
                                   const uint8_t* v_cache_q4h,
                                   const uint16_t* k_scales_f16,
                                   const uint16_t* v_scales_f16,
                                   hip_bfloat16* attn_out,
                                   float* splitk_workspace,
                                   int max_splits,
                                   const int32_t* token_seq_ids,
                                   const int32_t* token_positions,
                                   const int32_t* seq_starts,
                                   const int32_t* state_slots,
                                   int num_seqs, int max_q_len,
                                   int T, int kv_stride,
                                   int num_q_heads, int num_kv_heads, int head_dim,
                                   hipStream_t stream,
                                   int draft_kv_window = 0);

// Opt-In NoPE Exact-Bound (k_min, k_max) Block-Sparse Q4H Decode (Sink 2 + Top-K + Recent 16)
void launch_kv_bbox_update_q4h(const uint8_t* k_cache_q4h,
                               const uint16_t* k_scales_f16,
                               uint16_t* k_bbox_f16,
                               const int32_t* token_positions,
                               const int32_t* seq_starts,
                               const int32_t* state_slots,
                               const int32_t* loop_counts,
                               int num_seqs, int max_q_len,
                               int kv_stride, int max_blocks,
                               int num_kv_heads, int loop,
                               hipStream_t stream);

void launch_nope_gqa_attention_q4h_sparse(const hip_bfloat16* qkv,
                                          int qkv_stride,
                                          const uint8_t* k_cache_q4h,
                                          const uint8_t* v_cache_q4h,
                                          const uint16_t* k_scales_f16,
                                          const uint16_t* v_scales_f16,
                                          const uint16_t* k_bbox_f16,
                                          float* scratch_scores,
                                          int32_t* sparse_blk_indices,
                                          int top_k_blocks,
                                          int max_blocks,
                                          hip_bfloat16* attn_out,
                                          float* splitk_workspace,
                                          int max_splits,
                                          const int32_t* token_seq_ids,
                                          const int32_t* token_positions,
                                          const int32_t* state_slots,
                                          int T, int kv_stride,
                                          int num_q_heads, int num_kv_heads,
                                          hipStream_t stream);

// -----------------------------------------------------------------------------
// Hadamard-128 Rotated Q5_0 (4-bit nibble + 1-bit high-plane + FP16 scale = 5.25 bpp)
// -----------------------------------------------------------------------------

void launch_quantize_bf16_to_q5h(const hip_bfloat16* src,
                                 uint8_t* dst_lo,
                                 uint32_t* dst_hi,
                                 uint16_t* dst_scales_f16,
                                 int N, int K,
                                 hipStream_t stream);

void launch_hadamard_rotate_128_bf16(const hip_bfloat16* src,
                                     hip_bfloat16* dst,
                                     int M, int K,
                                     hipStream_t stream);

void launch_dequant_q5h_to_bf16(const uint8_t* src_lo,
                                const uint32_t* src_hi,
                                const uint16_t* src_scales_f16,
                                hip_bfloat16* dst_bf16,
                                int N, int K,
                                hipStream_t stream);

void launch_q5h_gemv_wave32(const hip_bfloat16* x_rot,
                            const uint8_t* w_lo,
                            const uint32_t* w_hi,
                            const uint16_t* w_scales_f16,
                            hip_bfloat16* y,
                            const hip_bfloat16* bias,
                            int N, int K,
                            float alpha, float beta,
                            hipStream_t stream,
                            bool matryoshka_4b = false);

void launch_q5h_to_f32_gemv_wave32(const hip_bfloat16* x_rot,
                                   const uint8_t* w_lo,
                                   const uint32_t* w_hi,
                                   const uint16_t* w_scales_f16,
                                   float* y_f32,
                                   int N, int K,
                                   hipStream_t stream,
                                   bool matryoshka_4b = false);

void launch_q5h_wmma_wave32(const hip_bfloat16* x_rot,
                            const uint8_t* w_lo,
                            const uint32_t* w_hi,
                            const uint16_t* w_scales_f16,
                            hip_bfloat16* y,
                            const hip_bfloat16* bias,
                            int M, int N, int K,
                            float alpha, float beta,
                            hipStream_t stream);

void launch_q5h_to_f32_wmma_wave32(const hip_bfloat16* x_rot,
                                   const uint8_t* w_lo,
                                   const uint32_t* w_hi,
                                   const uint16_t* w_scales_f16,
                                   float* y_f32,
                                   int M, int N, int K,
                                   hipStream_t stream);

// INT8 WMMA Prefill helpers (for hipBLASLt HIP_R_8I x HIP_R_8I -> HIP_R_32I)
void launch_hadamard_rotate_128_to_i8_row(const hip_bfloat16* src,
                                          int8_t* dst_i8,
                                          float* dst_scales,
                                          int M, int K,
                                          hipStream_t stream);

void launch_quantize_bf16_to_i8_row(const hip_bfloat16* src,
                                    int8_t* dst_i8,
                                    float* dst_scales,
                                    int M, int K,
                                    hipStream_t stream);

void launch_dequant_q5h_to_i8_row(const uint8_t* src_lo,
                                  const uint32_t* src_hi,
                                  const uint16_t* src_scales_f16,
                                  int8_t* dst_i8,
                                  float* dst_row_scales,
                                  int N, int K,
                                  hipStream_t stream);

void launch_dequant_q8_to_i8_row(const int8_t* src_q,
                                 const float* src_scales,
                                 int8_t* dst_i8,
                                 float* dst_row_scales,
                                 int N, int K,
                                 hipStream_t stream);

void launch_i32_row_scale_to_bf16(const int32_t* c_i32,
                                  const float* x_scales,
                                  const float* w_scales,
                                  hip_bfloat16* y_bf16,
                                  const hip_bfloat16* bias,
                                  int M, int N,
                                  float alpha, float beta,
                                  hipStream_t stream);

void launch_fused_i8_wmma_prefill(const int8_t* x_i8,
                                  const int8_t* w_i8,
                                  const float* x_scales,
                                  const float* w_scales,
                                  hip_bfloat16* y_bf16,
                                  const hip_bfloat16* bias,
                                  int M, int N, int K,
                                  float alpha, float beta,
                                  hipStream_t stream);

// W4A4 INT4 WMMA Prefill helpers (gfx1151 110.45 TOPS v_wmma_i32_16x16x16_iu4_w32)
void launch_hadamard_rotate_128_to_i4_row(const hip_bfloat16* src,
                                          uint8_t* dst_i4,
                                          float* dst_scales,
                                          int M, int K,
                                          float clip_param,
                                          hipStream_t stream);

void launch_dequant_q5h_to_i4_row(const uint8_t* src_lo,
                                  const uint32_t* src_hi,
                                  const uint16_t* src_scales_f16,
                                  uint8_t* dst_i4,
                                  float* dst_row_scales,
                                  int N, int K,
                                  float clip_param,
                                  hipStream_t stream);

void launch_fused_i4_wmma_prefill(const uint8_t* x_i4,
                                  const uint8_t* w_i4,
                                  const float* x_scales,
                                  const float* w_scales,
                                  hip_bfloat16* y_bf16,
                                  const hip_bfloat16* bias,
                                  int M, int N, int K,
                                  float alpha, float beta,
                                  hipStream_t stream);

// Heterogeneous Multi-LoRA BGMV/SGMV (per-token dynamic adapter_id in 0..num_adapters-1, 0 = base):
//   y[t, :] += scale[aid] * (x[t, :] @ A_aid^T) @ B_T_aid
// where A_aid is [rank, K] BF16 and B_T_aid is transposed [rank, N] BF16 for coalesced uint4 loads.
void launch_multi_lora_bgmv_bf16(const hip_bfloat16* x,
                                 const hip_bfloat16* const* a_ptrs,
                                 const hip_bfloat16* const* bt_ptrs,
                                 const int32_t* adapter_ranks,
                                 const float* adapter_scales,
                                 const int32_t* token_adapter_ids,
                                 float* mid_f32,
                                 hip_bfloat16* y,
                                 int T, int N, int K, int max_rank, int num_adapters,
                                 hipStream_t stream);

// ReLU^2 Sparse Column-Major mlp_down_proj (tau=0.0, 86-91% exact zeros on Dory 2.0)
void launch_transpose_bf16_2d(const hip_bfloat16* src, hip_bfloat16* dst,
                              int R, int C, hipStream_t stream);

void launch_quantize_bf16_to_q5_col(const hip_bfloat16* src_kn,
                                    uint8_t* dst_lo,
                                    uint32_t* dst_hi,
                                    uint16_t* dst_scales_f16,
                                    int K, int N,
                                    hipStream_t stream);

void launch_quantize_bf16_to_q8_col(const hip_bfloat16* src_kn,
                                    int8_t* dst_q8,
                                    uint16_t* dst_scales_f16,
                                    int K, int N,
                                    hipStream_t stream);

void launch_relu2_compact_bf16(hip_bfloat16* src,
                               int32_t* out_k,
                               float* out_v,
                               int32_t* out_nnz,
                               int M, int K,
                               bool write_relu2_inplace,
                               hipStream_t stream);

void launch_gemv_mlp_down_sparse_q5_col(const int32_t* active_k,
                                        const float* active_v,
                                        const int32_t* d_nnz,
                                        const uint8_t* w_lo,
                                        const uint32_t* w_hi,
                                        const uint16_t* w_scales_f16,
                                        hip_bfloat16* C,
                                        int M, int N, int K,
                                        hipStream_t stream);

void launch_gemv_mlp_down_sparse_q8_col(const int32_t* active_k,
                                        const float* active_v,
                                        const int32_t* d_nnz,
                                        const int8_t* w_q8,
                                        const uint16_t* w_scales_f16,
                                        hip_bfloat16* C,
                                        int M, int N, int K,
                                        hipStream_t stream);

void launch_gemv_mlp_down_sparse_bf16_col(const int32_t* active_k,
                                          const float* active_v,
                                          const int32_t* d_nnz,
                                          const hip_bfloat16* w_bf16,
                                          hip_bfloat16* C,
                                          int M, int N, int K,
                                          hipStream_t stream);

} // namespace d2s

#endif // D2S_USE_HIP
