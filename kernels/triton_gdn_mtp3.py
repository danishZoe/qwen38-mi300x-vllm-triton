"""Pure-Triton fused Gated DeltaNet MTP=3 decode kernel (T=4)."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _vllm_causal_conv1d_mtp3_kernel(
    qkvz_ptr,
    w_ptr,
    conv_state_ptr,
    state_indices_ptr,
    nacc_ptr,
    out_ptr,
    num_slots: tl.constexpr,
    stride_qkvz_tok: tl.constexpr,
    stride_w_dim: tl.constexpr,
    stride_w_k: tl.constexpr,
    stride_cs_slot: tl.constexpr,
    stride_cs_dim: tl.constexpr,
    stride_cs_t: tl.constexpr,
    stride_idx_seq: tl.constexpr,
    stride_out_tok: tl.constexpr,
    DIM: tl.constexpr,
    T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_d = tl.program_id(1)
    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_offs < DIM

    slot = tl.load(state_indices_ptr + pid_n * stride_idx_seq).to(tl.int64)
    nacc = tl.load(nacc_ptr + pid_n).to(tl.int64)
    tok_off = nacc - 1

    if slot <= 0 or slot >= num_slots:
        tok_base = pid_n * T
        zero = tl.zeros((BLOCK_D,), dtype=tl.float32)
        tl.store(out_ptr + (tok_base + 0) * stride_out_tok + d_offs, zero.to(out_ptr.dtype.element_ty), mask=d_mask)
        tl.store(out_ptr + (tok_base + 1) * stride_out_tok + d_offs, zero.to(out_ptr.dtype.element_ty), mask=d_mask)
        tl.store(out_ptr + (tok_base + 2) * stride_out_tok + d_offs, zero.to(out_ptr.dtype.element_ty), mask=d_mask)
        tl.store(out_ptr + (tok_base + 3) * stride_out_tok + d_offs, zero.to(out_ptr.dtype.element_ty), mask=d_mask)
        return

    cs_base = conv_state_ptr + slot * stride_cs_slot + d_offs * stride_cs_dim
    c0 = tl.load(cs_base + (tok_off + 0) * stride_cs_t, mask=d_mask, other=0.0).to(tl.float32)
    c1 = tl.load(cs_base + (tok_off + 1) * stride_cs_t, mask=d_mask, other=0.0).to(tl.float32)
    c2 = tl.load(cs_base + (tok_off + 2) * stride_cs_t, mask=d_mask, other=0.0).to(tl.float32)

    w_base = w_ptr + d_offs * stride_w_dim
    w0 = tl.load(w_base + 0 * stride_w_k, mask=d_mask, other=0.0).to(tl.float32)
    w1 = tl.load(w_base + 1 * stride_w_k, mask=d_mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_base + 2 * stride_w_k, mask=d_mask, other=0.0).to(tl.float32)
    w3 = tl.load(w_base + 3 * stride_w_k, mask=d_mask, other=0.0).to(tl.float32)

    tok_base = pid_n * T
    x0 = tl.load(qkvz_ptr + (tok_base + 0) * stride_qkvz_tok + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    x1 = tl.load(qkvz_ptr + (tok_base + 1) * stride_qkvz_tok + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    x2 = tl.load(qkvz_ptr + (tok_base + 2) * stride_qkvz_tok + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    x3 = tl.load(qkvz_ptr + (tok_base + 3) * stride_qkvz_tok + d_offs, mask=d_mask, other=0.0).to(tl.float32)

    tl.store(cs_base + 0 * stride_cs_t, c1.to(conv_state_ptr.dtype.element_ty), mask=d_mask)
    tl.store(cs_base + 1 * stride_cs_t, c2.to(conv_state_ptr.dtype.element_ty), mask=d_mask)
    tl.store(cs_base + 2 * stride_cs_t, x0.to(conv_state_ptr.dtype.element_ty), mask=d_mask)
    tl.store(cs_base + 3 * stride_cs_t, x1.to(conv_state_ptr.dtype.element_ty), mask=d_mask)
    tl.store(cs_base + 4 * stride_cs_t, x2.to(conv_state_ptr.dtype.element_ty), mask=d_mask)
    tl.store(cs_base + 5 * stride_cs_t, x3.to(conv_state_ptr.dtype.element_ty), mask=d_mask)

    y0 = c0 * w0 + c1 * w1 + c2 * w2 + x0 * w3
    y1 = c1 * w0 + c2 * w1 + x0 * w2 + x1 * w3
    y2 = c2 * w0 + x0 * w1 + x1 * w2 + x2 * w3
    y3 = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3

    y0 = y0 * tl.sigmoid(y0)
    y1 = y1 * tl.sigmoid(y1)
    y2 = y2 * tl.sigmoid(y2)
    y3 = y3 * tl.sigmoid(y3)

    tl.store(out_ptr + (tok_base + 0) * stride_out_tok + d_offs, y0.to(out_ptr.dtype.element_ty), mask=d_mask)
    tl.store(out_ptr + (tok_base + 1) * stride_out_tok + d_offs, y1.to(out_ptr.dtype.element_ty), mask=d_mask)
    tl.store(out_ptr + (tok_base + 2) * stride_out_tok + d_offs, y2.to(out_ptr.dtype.element_ty), mask=d_mask)
    tl.store(out_ptr + (tok_base + 3) * stride_out_tok + d_offs, y3.to(out_ptr.dtype.element_ty), mask=d_mask)


@triton.jit
def _gdn_mtp3_fused_norm_kernel(
    A_log_ptr, ba_ptr, dt_bias_ptr, qkv_ptr, qkvz_ptr, norm_w_ptr, out_ptr, state_ptr,
    state_indices_ptr, nacc_ptr, scale, norm_eps,
    stride_ba_tok: tl.constexpr, stride_qkv_tok: tl.constexpr, stride_qkvz_tok: tl.constexpr,
    stride_out_tok: tl.constexpr, stride_state_slot: tl.constexpr, stride_idx_seq: tl.constexpr,
    H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr, T: tl.constexpr, CONV_DIM: tl.constexpr,
):
    i_nh = tl.program_id(0)
    i_n = i_nh // HV
    i_hv = i_nh % HV
    i_h = i_hv // (HV // H)

    nacc = tl.load(nacc_ptr + i_n).to(tl.int64)
    init_slot = tl.load(state_indices_ptr + i_n * stride_idx_seq + (nacc - 1)).to(tl.int64)
    if init_slot <= 0:
        bos = i_n * T
        o_v0 = tl.arange(0, 64)
        o_v1 = 64 + tl.arange(0, 64)
        p_o_base = out_ptr + bos * stride_out_tok + i_hv * V
        zero = tl.zeros((64,), dtype=tl.float32)
        for i_t in tl.static_range(0, T):
            tl.store(p_o_base + i_t * stride_out_tok + o_v0, zero.to(out_ptr.dtype.element_ty))
            tl.store(p_o_base + i_t * stride_out_tok + o_v1, zero.to(out_ptr.dtype.element_ty))
        return

    slot0 = tl.load(state_indices_ptr + i_n * stride_idx_seq + 0).to(tl.int64)
    slot1 = tl.load(state_indices_ptr + i_n * stride_idx_seq + 1).to(tl.int64)
    slot2 = tl.load(state_indices_ptr + i_n * stride_idx_seq + 2).to(tl.int64)
    slot3 = tl.load(state_indices_ptr + i_n * stride_idx_seq + 3).to(tl.int64)

    bos = i_n * T
    o_k = tl.arange(0, K)
    exp_A = tl.exp(tl.load(A_log_ptr + i_hv).to(tl.float32))
    dt_b = tl.load(dt_bias_ptr + i_hv).to(tl.float32)

    q0 = tl.load(qkv_ptr + (bos + 0) * stride_qkv_tok + i_h * K + o_k).to(tl.float32)
    k0 = tl.load(qkv_ptr + (bos + 0) * stride_qkv_tok + H * K + i_h * K + o_k).to(tl.float32)
    q0 = q0 * tl.rsqrt(tl.sum(q0 * q0) + 1e-6) * scale
    k0 = k0 * tl.rsqrt(tl.sum(k0 * k0) + 1e-6)

    q1 = tl.load(qkv_ptr + (bos + 1) * stride_qkv_tok + i_h * K + o_k).to(tl.float32)
    k1 = tl.load(qkv_ptr + (bos + 1) * stride_qkv_tok + H * K + i_h * K + o_k).to(tl.float32)
    q1 = q1 * tl.rsqrt(tl.sum(q1 * q1) + 1e-6) * scale
    k1 = k1 * tl.rsqrt(tl.sum(k1 * k1) + 1e-6)

    q2 = tl.load(qkv_ptr + (bos + 2) * stride_qkv_tok + i_h * K + o_k).to(tl.float32)
    k2 = tl.load(qkv_ptr + (bos + 2) * stride_qkv_tok + H * K + i_h * K + o_k).to(tl.float32)
    q2 = q2 * tl.rsqrt(tl.sum(q2 * q2) + 1e-6) * scale
    k2 = k2 * tl.rsqrt(tl.sum(k2 * k2) + 1e-6)

    q3 = tl.load(qkv_ptr + (bos + 3) * stride_qkv_tok + i_h * K + o_k).to(tl.float32)
    k3 = tl.load(qkv_ptr + (bos + 3) * stride_qkv_tok + H * K + i_h * K + o_k).to(tl.float32)
    q3 = q3 * tl.rsqrt(tl.sum(q3 * q3) + 1e-6) * scale
    k3 = k3 * tl.rsqrt(tl.sum(k3 * k3) + 1e-6)

    b0 = tl.sigmoid(tl.load(ba_ptr + (bos + 0) * stride_ba_tok + i_hv).to(tl.float32))
    a0 = tl.load(ba_ptr + (bos + 0) * stride_ba_tok + HV + i_hv).to(tl.float32) + dt_b
    g0 = tl.exp(-exp_A * tl.where(a0 <= 20.0, tl.log(1.0 + tl.exp(a0)), a0))

    b1 = tl.sigmoid(tl.load(ba_ptr + (bos + 1) * stride_ba_tok + i_hv).to(tl.float32))
    a1 = tl.load(ba_ptr + (bos + 1) * stride_ba_tok + HV + i_hv).to(tl.float32) + dt_b
    g1 = tl.exp(-exp_A * tl.where(a1 <= 20.0, tl.log(1.0 + tl.exp(a1)), a1))

    b2 = tl.sigmoid(tl.load(ba_ptr + (bos + 2) * stride_ba_tok + i_hv).to(tl.float32))
    a2 = tl.load(ba_ptr + (bos + 2) * stride_ba_tok + HV + i_hv).to(tl.float32) + dt_b
    g2 = tl.exp(-exp_A * tl.where(a2 <= 20.0, tl.log(1.0 + tl.exp(a2)), a2))

    b3 = tl.sigmoid(tl.load(ba_ptr + (bos + 3) * stride_ba_tok + i_hv).to(tl.float32))
    a3 = tl.load(ba_ptr + (bos + 3) * stride_ba_tok + HV + i_hv).to(tl.float32) + dt_b
    g3 = tl.exp(-exp_A * tl.where(a3 <= 20.0, tl.log(1.0 + tl.exp(a3)), a3))

    o_v0 = tl.arange(0, 64)
    o_v1 = 64 + tl.arange(0, 64)
    h_base = state_ptr + i_hv * V * K

    b_h = tl.load(h_base + init_slot * stride_state_slot + o_v0[:, None] * K + o_k[None, :]).to(tl.float32)
    b_h = b_h * g0
    b_h = b_h + ((tl.load(qkv_ptr + (bos + 0) * stride_qkv_tok + 2 * H * K + i_hv * V + o_v0).to(tl.float32) - tl.sum(b_h * k0[None, :], 1)) * b0)[:, None] * k0[None, :]
    out0_c0 = tl.sum(b_h * q0[None, :], 1)
    if slot0 > 0:
        tl.store(h_base + slot0 * stride_state_slot + o_v0[:, None] * K + o_k[None, :], b_h.to(state_ptr.dtype.element_ty))

    b_h = b_h * g1
    b_h = b_h + ((tl.load(qkv_ptr + (bos + 1) * stride_qkv_tok + 2 * H * K + i_hv * V + o_v0).to(tl.float32) - tl.sum(b_h * k1[None, :], 1)) * b1)[:, None] * k1[None, :]
    out1_c0 = tl.sum(b_h * q1[None, :], 1)
    if slot1 > 0:
        tl.store(h_base + slot1 * stride_state_slot + o_v0[:, None] * K + o_k[None, :], b_h.to(state_ptr.dtype.element_ty))

    b_h = b_h * g2
    b_h = b_h + ((tl.load(qkv_ptr + (bos + 2) * stride_qkv_tok + 2 * H * K + i_hv * V + o_v0).to(tl.float32) - tl.sum(b_h * k2[None, :], 1)) * b2)[:, None] * k2[None, :]
    out2_c0 = tl.sum(b_h * q2[None, :], 1)
    if slot2 > 0:
        tl.store(h_base + slot2 * stride_state_slot + o_v0[:, None] * K + o_k[None, :], b_h.to(state_ptr.dtype.element_ty))

    b_h = b_h * g3
    b_h = b_h + ((tl.load(qkv_ptr + (bos + 3) * stride_qkv_tok + 2 * H * K + i_hv * V + o_v0).to(tl.float32) - tl.sum(b_h * k3[None, :], 1)) * b3)[:, None] * k3[None, :]
    out3_c0 = tl.sum(b_h * q3[None, :], 1)
    if slot3 > 0:
        tl.store(h_base + slot3 * stride_state_slot + o_v0[:, None] * K + o_k[None, :], b_h.to(state_ptr.dtype.element_ty))

    b_h = tl.load(h_base + init_slot * stride_state_slot + o_v1[:, None] * K + o_k[None, :]).to(tl.float32)
    b_h = b_h * g0
    b_h = b_h + ((tl.load(qkv_ptr + (bos + 0) * stride_qkv_tok + 2 * H * K + i_hv * V + o_v1).to(tl.float32) - tl.sum(b_h * k0[None, :], 1)) * b0)[:, None] * k0[None, :]
    out0_c1 = tl.sum(b_h * q0[None, :], 1)
    if slot0 > 0:
        tl.store(h_base + slot0 * stride_state_slot + o_v1[:, None] * K + o_k[None, :], b_h.to(state_ptr.dtype.element_ty))

    b_h = b_h * g1
    b_h = b_h + ((tl.load(qkv_ptr + (bos + 1) * stride_qkv_tok + 2 * H * K + i_hv * V + o_v1).to(tl.float32) - tl.sum(b_h * k1[None, :], 1)) * b1)[:, None] * k1[None, :]
    out1_c1 = tl.sum(b_h * q1[None, :], 1)
    if slot1 > 0:
        tl.store(h_base + slot1 * stride_state_slot + o_v1[:, None] * K + o_k[None, :], b_h.to(state_ptr.dtype.element_ty))

    b_h = b_h * g2
    b_h = b_h + ((tl.load(qkv_ptr + (bos + 2) * stride_qkv_tok + 2 * H * K + i_hv * V + o_v1).to(tl.float32) - tl.sum(b_h * k2[None, :], 1)) * b2)[:, None] * k2[None, :]
    out2_c1 = tl.sum(b_h * q2[None, :], 1)
    if slot2 > 0:
        tl.store(h_base + slot2 * stride_state_slot + o_v1[:, None] * K + o_k[None, :], b_h.to(state_ptr.dtype.element_ty))

    b_h = b_h * g3
    b_h = b_h + ((tl.load(qkv_ptr + (bos + 3) * stride_qkv_tok + 2 * H * K + i_hv * V + o_v1).to(tl.float32) - tl.sum(b_h * k3[None, :], 1)) * b3)[:, None] * k3[None, :]
    out3_c1 = tl.sum(b_h * q3[None, :], 1)
    if slot3 > 0:
        tl.store(h_base + slot3 * stride_state_slot + o_v1[:, None] * K + o_k[None, :], b_h.to(state_ptr.dtype.element_ty))

    nw0 = tl.load(norm_w_ptr + o_v0).to(tl.float32)
    nw1 = tl.load(norm_w_ptr + o_v1).to(tl.float32)
    z_off = CONV_DIM + i_hv * V

    r0 = tl.rsqrt((tl.sum(out0_c0 * out0_c0) + tl.sum(out0_c1 * out0_c1)) / V + norm_eps)
    z0_0 = tl.load(qkvz_ptr + (bos + 0) * stride_qkvz_tok + z_off + o_v0).to(tl.float32)
    z0_1 = tl.load(qkvz_ptr + (bos + 0) * stride_qkvz_tok + z_off + o_v1).to(tl.float32)
    tl.store(out_ptr + (bos + 0) * stride_out_tok + i_hv * V + o_v0, (out0_c0 * r0 * nw0 * (z0_0 * tl.sigmoid(z0_0))).to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (bos + 0) * stride_out_tok + i_hv * V + o_v1, (out0_c1 * r0 * nw1 * (z0_1 * tl.sigmoid(z0_1))).to(out_ptr.dtype.element_ty))

    r1 = tl.rsqrt((tl.sum(out1_c0 * out1_c0) + tl.sum(out1_c1 * out1_c1)) / V + norm_eps)
    z1_0 = tl.load(qkvz_ptr + (bos + 1) * stride_qkvz_tok + z_off + o_v0).to(tl.float32)
    z1_1 = tl.load(qkvz_ptr + (bos + 1) * stride_qkvz_tok + z_off + o_v1).to(tl.float32)
    tl.store(out_ptr + (bos + 1) * stride_out_tok + i_hv * V + o_v0, (out1_c0 * r1 * nw0 * (z1_0 * tl.sigmoid(z1_0))).to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (bos + 1) * stride_out_tok + i_hv * V + o_v1, (out1_c1 * r1 * nw1 * (z1_1 * tl.sigmoid(z1_1))).to(out_ptr.dtype.element_ty))

    r2 = tl.rsqrt((tl.sum(out2_c0 * out2_c0) + tl.sum(out2_c1 * out2_c1)) / V + norm_eps)
    z2_0 = tl.load(qkvz_ptr + (bos + 2) * stride_qkvz_tok + z_off + o_v0).to(tl.float32)
    z2_1 = tl.load(qkvz_ptr + (bos + 2) * stride_qkvz_tok + z_off + o_v1).to(tl.float32)
    tl.store(out_ptr + (bos + 2) * stride_out_tok + i_hv * V + o_v0, (out2_c0 * r2 * nw0 * (z2_0 * tl.sigmoid(z2_0))).to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (bos + 2) * stride_out_tok + i_hv * V + o_v1, (out2_c1 * r2 * nw1 * (z2_1 * tl.sigmoid(z2_1))).to(out_ptr.dtype.element_ty))

    r3 = tl.rsqrt((tl.sum(out3_c0 * out3_c0) + tl.sum(out3_c1 * out3_c1)) / V + norm_eps)
    z3_0 = tl.load(qkvz_ptr + (bos + 3) * stride_qkvz_tok + z_off + o_v0).to(tl.float32)
    z3_1 = tl.load(qkvz_ptr + (bos + 3) * stride_qkvz_tok + z_off + o_v1).to(tl.float32)
    tl.store(out_ptr + (bos + 3) * stride_out_tok + i_hv * V + o_v0, (out3_c0 * r3 * nw0 * (z3_0 * tl.sigmoid(z3_0))).to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + (bos + 3) * stride_out_tok + i_hv * V + o_v1, (out3_c1 * r3 * nw1 * (z3_1 * tl.sigmoid(z3_1))).to(out_ptr.dtype.element_ty))


def run_triton_gdn_mtp3(
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    conv_w: torch.Tensor,
    norm_w: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    state_idx: torch.Tensor,
    nacc: torch.Tensor,
    scale: float,
    eps: float,
    H: int = 16,
    HV: int = 48,
    K: int = 128,
    V: int = 128,
    T_MTP: int = 4,
    CONV_DIM: int = 10240,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Race-free 2-stage GDN MTP=3 kernel (causal_conv1d + SiLU -> fused delta rule + RMSNormGated)."""
    N = state_idx.shape[0]
    nt = N * T_MTP
    mixed_qkv_conv = torch.empty((nt, CONV_DIM), dtype=qkvz.dtype, device=qkvz.device)

    _vllm_causal_conv1d_mtp3_kernel[(N, triton.cdiv(CONV_DIM, 256))](
        qkvz, conv_w, conv_state, state_idx, nacc, mixed_qkv_conv,
        num_slots=conv_state.shape[0],
        stride_qkvz_tok=qkvz.stride(0),
        stride_w_dim=conv_w.stride(0),
        stride_w_k=conv_w.stride(1),
        stride_cs_slot=conv_state.stride(0),
        stride_cs_dim=conv_state.stride(1),
        stride_cs_t=conv_state.stride(2),
        stride_idx_seq=state_idx.stride(0),
        stride_out_tok=mixed_qkv_conv.stride(0),
        DIM=CONV_DIM, T=T_MTP, BLOCK_D=256, num_warps=4,
    )

    if out is None:
        out = torch.empty((nt, HV, V), dtype=qkvz.dtype, device=qkvz.device)

    _gdn_mtp3_fused_norm_kernel[(N * HV,)](
        A_log, ba, dt_bias, mixed_qkv_conv, qkvz, norm_w, out, ssm_state,
        state_idx, nacc, scale, eps,
        stride_ba_tok=ba.stride(0),
        stride_qkv_tok=mixed_qkv_conv.stride(0),
        stride_qkvz_tok=qkvz.stride(0),
        stride_out_tok=out.stride(0),
        stride_state_slot=ssm_state.stride(0),
        stride_idx_seq=state_idx.stride(0),
        H=H, HV=HV, K=K, V=V, T=T_MTP, CONV_DIM=CONV_DIM,
        num_warps=8, num_stages=2,
    )
    return out
