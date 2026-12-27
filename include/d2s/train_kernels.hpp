#pragma once

#include <cstddef>
#include <cstdint>

#if D2S_USE_HIP
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>

namespace d2s {

// =============================================================================
// 1. Chunked 131K LM-Head CE / KL / DPO Loss + Row Utilities + Fused AdamW
// =============================================================================

// Fused 2-pass uint4 Online Softmax + CE (+ optional KL) Backward on BF16 logits [C, V].
// In-place overwrites `logits_bf16` with dL/dx when write_grad == true.
// `tok_weights[t]` multiplies (p - one_hot(tgt)).
void launch_train_ce_kl_bwd_bf16(
    hip_bfloat16* logits_bf16,
    const hip_bfloat16* ref_logits_bf16, // nullptr if kl_weight == 0
    const int32_t* targets,              // [C], <0 => masked/ignored
    const float* tok_weights,            // [C], per-token loss weight
    float* out_logp,                     // [C], optional (nullptr ok)
    float* out_kl,                       // [C], optional (nullptr ok)
    int C, int V, float kl_weight, bool write_grad,
    hipStream_t stream);

void launch_train_gather_rows_bf16(const hip_bfloat16* src, hip_bfloat16* dst,
                                   const int32_t* idx, int N_valid, int D,
                                   hipStream_t stream);

void launch_train_scatter_rows_bf16(const hip_bfloat16* src, hip_bfloat16* dst,
                                    const int32_t* idx, int N_valid, int D,
                                    hipStream_t stream);

// In-place row scaling: x[t, d] *= scale[t] (exact 1-pass DPO gradient scaling)
void launch_train_scale_rows_bf16(hip_bfloat16* x, const float* row_scales,
                                  int M, int D, hipStream_t stream);

void launch_train_add_bf16_to_f32(float* dst_f32, const hip_bfloat16* src_bf16,
                                  size_t n, hipStream_t stream);

void launch_train_f32_to_bf16(const float* src_f32, hip_bfloat16* dst_bf16,
                              size_t n, hipStream_t stream);

void launch_train_add_bf16(hip_bfloat16* dst, const hip_bfloat16* src,
                           size_t n, float alpha, hipStream_t stream);

// Fused GPU FP32 AdamW: updates w_f32, writes shadow w_bf16, updates m/v, zeros grad_f32
void launch_train_adamw_step(
    float* w_f32, hip_bfloat16* w_bf16, float* grad_f32,
    float* m_buf, float* v_buf,
    size_t n, float lr, float beta1, float beta2, float eps, float wd,
    int step, float grad_scale, hipStream_t stream);

// Accumulates sum(grad_f32[i]^2) into d_out_sq (zeroed internally before reduction)
void launch_train_grad_norm_sq(const float* grad_f32, float* d_out_sq,
                               size_t n, hipStream_t stream);

// =============================================================================
// 2. Dory 2.0 Elementwise, Norm, Loop Seam & State Update Backward Kernels
// =============================================================================

// RMSNorm (+ optional Loop Conditioning FiLM scale) backward:
//   eff_w[d] = w[d] * (cond_table ? cond_table[row_idx * table_stride + d] : 1.0f)
//   If accum_dx == true, adds into dx; else overwrites dx.
void launch_train_rmsnorm_film_bwd_bf16(
    const hip_bfloat16* dy,          // [T, H]
    const hip_bfloat16* x,           // [T, H] pre-norm input
    const hip_bfloat16* w,           // [H]
    const float* cond_table,         // optional [14, table_stride] (scale at offset 0)
    int row_idx, int table_stride,
    hip_bfloat16* dx,                // [T, H]
    int T, int H, float eps, bool accum_dx,
    hipStream_t stream);

// Residual + optional branch gate backward:
//   d_mixer_out[t, d] = d_y[t, d] * (cond_table ? gate[d] : 1.0f)
void launch_train_branch_gate_bwd_bf16(
    const hip_bfloat16* dy,          // [T, H]
    const float* cond_table,         // optional (gate at offset 2*H)
    int row_idx, int table_stride,
    hip_bfloat16* d_mixer_out,       // [T, H]
    int T, int H, hipStream_t stream);

// Loop Adapter Gate forward/backward (uniform row_idx across batch):
//   x[t, r] *= cond_table[row_idx * table_stride + 3*H + r]
void launch_train_adapter_gate_mul_uniform_bf16(
    hip_bfloat16* h_low,             // [T, R] in-place
    const float* cond_table,
    int row_idx, int table_stride, int H,
    int T, int R, hipStream_t stream);

// ReLU^2 backward: d_z = (z > 0) ? (2 * z * d_a) : 0
void launch_train_relu2_bwd_bf16(
    const hip_bfloat16* d_a,         // [T, I]
    const hip_bfloat16* z_pre,       // [T, I] pre-activation
    hip_bfloat16* d_z,               // [T, I]
    size_t n, hipStream_t stream);

// Loop Entry Seam Forward (uniform row_idx):
//   loop == 0: loop_input = state + input_h, x_out = loop_input
//   loop >  0: loop_input = state + input_h,
//              x_out = entry_scale * RMSNorm(loop_input, entry_norm_w) + entry_shift + input_mix * input_h
void launch_train_loop_entry_seam_fwd_bf16(
    const hip_bfloat16* state,
    const hip_bfloat16* input_h,
    const hip_bfloat16* entry_norm_w,
    const float* seam_table,         // [14, 4*H]
    int row_idx,
    hip_bfloat16* loop_input_out,    // [T, H]
    hip_bfloat16* x_out,             // [T, H]
    int T, int H, float eps, int loop,
    hipStream_t stream);

// Loop Entry Seam Backward:
// Given d_x_in (from layer 14 bwd) and d_loop_input_from_proj (from state_proj bwd),
// writes d_state_in (accumulates += into d_state) and accumulates += into d_input_h!
void launch_train_loop_entry_seam_bwd_bf16(
    const hip_bfloat16* d_x_in,              // [T, H]
    const hip_bfloat16* d_loop_input_proj,   // [T, H]
    const hip_bfloat16* loop_input,          // [T, H] saved from fwd
    const hip_bfloat16* entry_norm_w,        // [H]
    const float* seam_table,                 // [14, 4*H]
    int row_idx,
    hip_bfloat16* d_state_accum,             // [T, H] accumulated (+=)
    hip_bfloat16* d_input_h_accum,           // [T, H] accumulated (+=)
    int T, int H, float eps, int loop,
    hipStream_t stream);

// State Update + Exit Seam Forward (uniform row_idx, all tokens active):
//   beta = sigmoid(proj_logits) * softplus(base_alpha_raw)
//   eff  = exit_gate * beta
//   state_out = state_in + eff * (x - state_in)
void launch_train_state_update_exit_fwd_bf16(
    const hip_bfloat16* state_in,
    const hip_bfloat16* x,
    const hip_bfloat16* proj_logits,
    const hip_bfloat16* base_alpha_raw,
    const float* seam_table,
    int row_idx,
    hip_bfloat16* state_out,
    int T, int H, hipStream_t stream);

// State Update + Exit Seam Backward:
//   d_x_out      = d_state_out * eff
//   d_state_in   = d_state_out * (1 - eff)
//   d_proj_logits = d_state_out * (x - state_in) * exit_gate * softplus(alpha) * sig(lg)*(1-sig(lg))
void launch_train_state_update_exit_bwd_bf16(
    const hip_bfloat16* d_state_out,
    const hip_bfloat16* state_in,
    const hip_bfloat16* x,
    const hip_bfloat16* proj_logits,
    const hip_bfloat16* base_alpha_raw,
    const float* seam_table,
    int row_idx,
    hip_bfloat16* d_x_out,
    hip_bfloat16* d_state_in_out,
    hip_bfloat16* d_proj_logits_out,
    int T, int H, hipStream_t stream);

// =============================================================================
// 3. NoPE 3:1 GQA Causal FlashAttention-2 Forward & Zero-Atomic Backward
//    Packed QKV layout: qkv[B*S, 5120] = [Q(24*128), K(8*128), V(8*128)]
//    Supports optional doc_ids[B*S] for Sequence Packing!
// =============================================================================

void launch_train_nope_gqa_fa2_fwd_bf16(
    const hip_bfloat16* qkv,         // [B*S, qkv_stride]
    int qkv_stride,
    hip_bfloat16* O,                 // [B*S, H_q * 128]
    float* LSE,                      // [B*S, H_q] FP32
    const int32_t* doc_ids,          // optional [B*S]
    int B, int S, int H_q, int H_kv,
    hipStream_t stream);

void launch_train_nope_gqa_fa2_bwd_bf16(
    const hip_bfloat16* qkv,         // [B*S, qkv_stride]
    int qkv_stride,
    const hip_bfloat16* O,           // [B*S, H_q * 128]
    const hip_bfloat16* dO,          // [B*S, H_q * 128]
    const float* LSE,                // [B*S, H_q] FP32
    float* D_vec_ws,                 // [B*S, H_q] FP32 scratch
    hip_bfloat16* d_qkv,             // [B*S, qkv_stride] output (dQ, dK, dV)
    const int32_t* doc_ids,          // optional [B*S]
    int B, int S, int H_q, int H_kv,
    hipStream_t stream);

// =============================================================================
// 4. Gated DeltaProduct (GDP, m=3) Training Forward & Exact Backward
// =============================================================================

// Causal Depthwise Conv1d (k=4, no bias) + SiLU Forward for training [B, S, conv_dim]
// Respects doc_ids boundaries if doc_ids != nullptr.
void launch_train_gdp_conv1d_silu_fwd_bf16(
    const hip_bfloat16* in_proj,     // [B*S, in_proj_stride]
    int in_proj_stride, int conv_col_off,
    const hip_bfloat16* conv_w,      // [conv_dim, 4]
    hip_bfloat16* conv_out,          // [B*S, conv_dim]
    const int32_t* doc_ids,          // optional [B*S]
    int B, int S, int conv_dim,
    hipStream_t stream);

// Causal Depthwise Conv1d (k=4, no bias) + SiLU Backward:
// Writes d_conv_in directly into d_in_proj[:, conv_col_off .. conv_col_off + conv_dim).
void launch_train_gdp_conv1d_silu_bwd_bf16(
    const hip_bfloat16* d_conv_out,  // [B*S, conv_dim]
    const hip_bfloat16* in_proj,     // [B*S, in_proj_stride]
    int in_proj_stride, int conv_col_off,
    const hip_bfloat16* conv_w,      // [conv_dim, 4]
    hip_bfloat16* d_in_proj,         // [B*S, in_proj_stride]
    const int32_t* doc_ids,          // optional [B*S]
    int B, int S, int conv_dim,
    hipStream_t stream);

// Gated Group RMSNorm (norm_before_gate=False, group_size=384) Backward:
//   y = x * silu(z); out = RMSNorm(y, w)
//   Outputs d_x [T, value_dim] and writes d_z directly into d_in_proj[:, 0..value_dim).
void launch_train_gdp_gated_group_rmsnorm_bwd_bf16(
    const hip_bfloat16* d_out,       // [T, value_dim]
    const hip_bfloat16* x,           // [T, value_dim]
    const hip_bfloat16* in_proj,     // [T, in_proj_stride] (z at offset 0)
    int in_proj_stride,
    const hip_bfloat16* w,           // [value_dim]
    hip_bfloat16* d_x,               // [T, value_dim]
    hip_bfloat16* d_in_proj,         // [T, in_proj_stride] (writes d_z at offset 0)
    int T, int value_dim, int group_size, float eps,
    hipStream_t stream);

// GDP Core (Householder m=3, HV=96, DV=32, HK=8, DK=64) Training Forward:
// Computes o[B*S, HV*32] and optionally saves FP32 state checkpoints S_ckpt every C_CKPT=16 tokens
// into `s_ckpt_out` of shape [B, num_chunks, HV, 32, 64] where num_chunks = (S + 15) / 16.
// Also writes pre-normalized K[B*S, 3, HK, 64] & Q[B*S, HK, 64] (FP32) if kq_norm_out != nullptr.
static constexpr int kGdpBwdChunk = 16;

void launch_train_gdp_core_fwd_bf16(
    const hip_bfloat16* conv_out,    // [B*S, conv_dim]
    const hip_bfloat16* in_proj,     // [B*S, in_proj_stride]
    int in_proj_stride, int b_col_off, int a_col_off,
    const hip_bfloat16* A_log,       // [HV]
    const hip_bfloat16* dt_bias,     // [HV]
    hip_bfloat16* core_out,          // [B*S, HV*32]
    float* s_ckpt_out,               // optional [B, (S+15)/16, HV, 32, 64] FP32
    const int32_t* doc_ids,          // optional [B*S]
    int B, int S, int HV, int HK, int M_hh,
    hipStream_t stream);

// GDP Core Exact Reverse-Time Backward (Zero-Atomic, Coalesced [lt, d, v] chunk layout):
// Uses S_ckpt saved from fwd + per-(b, hv) scratch `s_chunk_ws` of shape [B, HV, 16, 64, 32] FP32
// and `dkq_per_hv_ws` of shape [B*S, (M_hh + 1), HV, 64] BF16 (ZERO atomics, 100% deterministic!).
// Writes:
//   - d_v[0..2], d_k_raw[0..2], d_q_raw into `d_conv_out` [B*S, conv_dim]
//   - d_b_raw[0..2], d_a_raw directly into `d_in_proj` [B*S, in_proj_stride]
void launch_train_gdp_core_bwd_bf16(
    const hip_bfloat16* d_core_out,  // [B*S, HV*32]
    const hip_bfloat16* conv_out,    // [B*S, conv_dim]
    const hip_bfloat16* in_proj,     // [B*S, in_proj_stride]
    int in_proj_stride, int b_col_off, int a_col_off,
    const hip_bfloat16* A_log,       // [HV]
    const hip_bfloat16* dt_bias,     // [HV]
    const float* s_ckpt,             // [B, (S+15)/16, HV, 64, 32] FP32
    float* s_chunk_ws,               // [B, HV, 16, 64, 32] FP32 scratch (coalesced!)
    hip_bfloat16* dkq_per_hv_ws,     // [B*S, (M_hh + 1), HV, 64] BF16 scratch (zero-atomic!)
    hip_bfloat16* d_conv_out,        // [B*S, conv_dim] output
    hip_bfloat16* d_in_proj,         // [B*S, in_proj_stride] output (b & a cols)
    const int32_t* doc_ids,          // optional [B*S]
    int B, int S, int HV, int HK, int M_hh,
    hipStream_t stream);

} // namespace d2s

#endif // D2S_USE_HIP
