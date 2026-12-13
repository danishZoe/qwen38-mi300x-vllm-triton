"""Pure-Triton 3D Split-KV PagedAttention kernel for MTP decode (T<=4, GQA)."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _cdiv_fn(x, y):
    return (x + y - 1) // y


@triton.jit
def _find_seq_idx(query_start_len_ptr, target_idx, num_seqs, BLOCK_Q: tl.constexpr):
    left: tl.int32 = 0
    right = num_seqs
    while left < right:
        mid = (left + right) // 2
        val = tl.load(query_start_len_ptr + mid)
        mid_val = val // BLOCK_Q + mid
        if mid_val <= target_idx:
            left = mid + 1
        else:
            right = mid
    return left - 1


@triton.jit
def _attn_fwd_split(
    query_ptr,
    key_cache_ptr,
    value_cache_ptr,
    block_tables_ptr,
    seq_lens_ptr,
    scale,
    num_query_heads: tl.constexpr,
    num_queries_per_kv: tl.constexpr,
    block_table_stride: tl.int64,
    query_stride_0: tl.int64,
    query_stride_1: tl.int64,
    BLOCK_SIZE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    stride_k_cache_0: tl.int64,
    stride_k_cache_1: tl.int64,
    stride_k_cache_2: tl.int64,
    stride_k_cache_3: tl.constexpr,
    stride_v_cache_0: tl.int64,
    stride_v_cache_1: tl.int64,
    stride_v_cache_2: tl.int64,
    stride_v_cache_3: tl.constexpr,
    query_start_len_ptr,
    BLOCK_Q: tl.constexpr,
    num_seqs: tl.int32,
    BLOCK_M: tl.constexpr,
    segm_out_ptr,
    segm_stats_ptr,
    num_segments: tl.constexpr,
    seg_stride_q: tl.int64,
    seg_stride_h: tl.int64,
    seg_stride_s: tl.int64,
):
    q_block_global_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)
    seg_idx = tl.program_id(2)

    seq_idx = _find_seq_idx(query_start_len_ptr, q_block_global_idx, num_seqs, BLOCK_Q)
    q_block_start_idx = tl.load(query_start_len_ptr + seq_idx) // BLOCK_Q + seq_idx
    q_block_local_idx = q_block_global_idx - q_block_start_idx
    cur_start = tl.load(query_start_len_ptr + seq_idx)
    cur_stop = tl.load(query_start_len_ptr + seq_idx + 1)
    cur_batch_query_len = cur_stop - cur_start

    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_SIZE)
    offs_t = tl.arange(0, TILE_SIZE)

    seg_base_stats = (
        q_block_global_idx * seg_stride_q * 2
        + kv_head_idx * seg_stride_h * 2
        + seg_idx * seg_stride_s * 2
    )
    seg_base_out = (
        q_block_global_idx * seg_stride_q * HEAD_SIZE
        + kv_head_idx * seg_stride_h * HEAD_SIZE
        + seg_idx * seg_stride_s * HEAD_SIZE
    )

    offs_m_2d = offs_m[:, None]
    offs_d_2d = offs_d[None, :]

    if q_block_local_idx * BLOCK_Q >= cur_batch_query_len:
        tl.store(segm_stats_ptr + seg_base_stats + offs_m, tl.full([BLOCK_M], float("-inf"), dtype=tl.float32))
        tl.store(segm_stats_ptr + seg_base_stats + BLOCK_M + offs_m, tl.zeros([BLOCK_M], dtype=tl.float32))
        tl.store(segm_out_ptr + seg_base_out + offs_m_2d * HEAD_SIZE + offs_d_2d, tl.zeros([BLOCK_M, HEAD_SIZE], dtype=tl.float32))
        return

    seq_len = tl.load(seq_lens_ptr + seq_idx)
    context_len = seq_len - cur_batch_query_len

    total_tiles = _cdiv_fn(seq_len, TILE_SIZE)
    tiles_per_seg = _cdiv_fn(total_tiles, num_segments)
    start_tile = seg_idx * tiles_per_seg
    end_tile = tl.minimum(start_tile + tiles_per_seg, total_tiles)

    if start_tile >= end_tile:
        tl.store(segm_stats_ptr + seg_base_stats + offs_m, tl.full([BLOCK_M], float("-inf"), dtype=tl.float32))
        tl.store(segm_stats_ptr + seg_base_stats + BLOCK_M + offs_m, tl.zeros([BLOCK_M], dtype=tl.float32))
        tl.store(segm_out_ptr + seg_base_out + offs_m_2d * HEAD_SIZE + offs_d_2d, tl.zeros([BLOCK_M, HEAD_SIZE], dtype=tl.float32))
        return

    query_pos = q_block_local_idx * BLOCK_Q + offs_m // num_queries_per_kv
    head_offset = offs_m % num_queries_per_kv

    query_offset_0 = cur_start + query_pos
    query_offset_1 = kv_head_idx * num_queries_per_kv + head_offset

    query_mask_0 = query_pos < cur_batch_query_len
    query_mask_1 = head_offset < num_queries_per_kv
    query_mask = query_mask_0[:, None] & query_mask_1[:, None]

    query_offset = (
        query_offset_0[:, None] * query_stride_0
        + query_offset_1[:, None] * query_stride_1
        + offs_d[None, :]
    )
    Q = tl.load(query_ptr + query_offset, mask=query_mask, other=0.0)

    block_table_offset = seq_idx * block_table_stride
    M = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    L = tl.full([BLOCK_M], 0.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_SIZE], dtype=tl.float32)
    query_abs_pos = context_len + query_pos[:, None]

    for j in range(start_tile, end_tile):
        seq_offset = j * TILE_SIZE + offs_t
        tile_mask = seq_offset < seq_len

        block_indices = seq_offset // BLOCK_SIZE
        physical_block_idx = tl.load(
            block_tables_ptr + block_table_offset + block_indices,
            mask=tile_mask,
            other=0,
        ).to(tl.int64)
        block_offsets = seq_offset % BLOCK_SIZE

        k_offset = (
            physical_block_idx[None, :] * stride_k_cache_0
            + kv_head_idx * stride_k_cache_2
            + offs_d[:, None] * stride_k_cache_3
            + block_offsets[None, :] * stride_k_cache_1
        )
        v_offset = (
            physical_block_idx[:, None] * stride_v_cache_0
            + kv_head_idx * stride_v_cache_2
            + offs_d[None, :] * stride_v_cache_3
            + block_offsets[:, None] * stride_v_cache_1
        )

        K = tl.load(key_cache_ptr + k_offset, mask=tile_mask[None, :], other=0.0).to(Q.dtype)
        V = tl.load(value_cache_ptr + v_offset, mask=tile_mask[:, None], other=0.0).to(Q.dtype)

        seq_mask = seq_offset[None, :] <= query_abs_pos
        valid_mask = seq_offset[None, :] < seq_len

        S = scale * tl.dot(Q, K)
        S = tl.where(query_mask & seq_mask & valid_mask, S, float("-inf"))

        m_j = tl.maximum(M, tl.max(S, axis=1))
        m_j_safe = tl.where(m_j > float("-inf"), m_j, 0.0)

        P = tl.exp(S - m_j_safe[:, None])
        alpha = tl.exp(M - m_j_safe)

        L = L * alpha + tl.sum(P, axis=1)
        M = m_j_safe

        acc = acc * alpha[:, None]
        acc += tl.dot(P.to(V.dtype), V)

    tl.store(segm_stats_ptr + seg_base_stats + offs_m, M)
    tl.store(segm_stats_ptr + seg_base_stats + BLOCK_M + offs_m, L)
    tl.store(segm_out_ptr + seg_base_out + offs_m_2d * HEAD_SIZE + offs_d_2d, acc)


@triton.jit
def _attn_reduce_kernel(
    output_ptr,
    segm_out_ptr,
    segm_stats_ptr,
    query_start_len_ptr,
    num_query_heads: tl.constexpr,
    num_queries_per_kv: tl.constexpr,
    output_stride_0: tl.int64,
    output_stride_1: tl.int64,
    HEAD_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    num_segments: tl.constexpr,
    num_seqs: tl.int32,
    BLOCK_Q: tl.constexpr,
    seg_stride_q: tl.int64,
    seg_stride_h: tl.int64,
    seg_stride_s: tl.int64,
):
    q_block_global_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)

    seq_idx = _find_seq_idx(query_start_len_ptr, q_block_global_idx, num_seqs, BLOCK_Q)
    q_block_start_idx = tl.load(query_start_len_ptr + seq_idx) // BLOCK_Q + seq_idx
    q_block_local_idx = q_block_global_idx - q_block_start_idx
    cur_start = tl.load(query_start_len_ptr + seq_idx)
    cur_stop = tl.load(query_start_len_ptr + seq_idx + 1)
    cur_batch_query_len = cur_stop - cur_start

    if q_block_local_idx * BLOCK_Q >= cur_batch_query_len:
        return

    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_SIZE)

    seg_base_stats = q_block_global_idx * seg_stride_q * 2 + kv_head_idx * seg_stride_h * 2
    seg_base_out = q_block_global_idx * seg_stride_q * HEAD_SIZE + kv_head_idx * seg_stride_h * HEAD_SIZE
    offs_m_2d = offs_m[:, None]
    offs_d_2d = offs_d[None, :]

    M_global = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    for s in range(num_segments):
        m_s = tl.load(segm_stats_ptr + seg_base_stats + s * seg_stride_s * 2 + offs_m)
        M_global = tl.maximum(M_global, m_s)

    M_global_safe = tl.where(M_global > float("-inf"), M_global, 0.0)

    L_total = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc_total = tl.zeros([BLOCK_M, HEAD_SIZE], dtype=tl.float32)
    for s in range(num_segments):
        m_s = tl.load(segm_stats_ptr + seg_base_stats + s * seg_stride_s * 2 + offs_m)
        l_s = tl.load(segm_stats_ptr + seg_base_stats + s * seg_stride_s * 2 + BLOCK_M + offs_m)
        weight = tl.exp(m_s - M_global_safe)
        L_total += weight * l_s
        acc_s = tl.load(segm_out_ptr + seg_base_out + s * seg_stride_s * HEAD_SIZE + offs_m_2d * HEAD_SIZE + offs_d_2d)
        acc_total += weight[:, None] * acc_s

    L_total = tl.where(L_total > 0, L_total, 1.0)
    acc_total = acc_total / L_total[:, None]

    query_pos = q_block_local_idx * BLOCK_Q + offs_m // num_queries_per_kv
    head_offset = offs_m % num_queries_per_kv

    query_offset_0 = cur_start + query_pos
    query_offset_1 = kv_head_idx * num_queries_per_kv + head_offset

    query_mask_0 = query_pos < cur_batch_query_len
    query_mask_1 = head_offset < num_queries_per_kv
    query_mask = query_mask_0[:, None] & query_mask_1[:, None]

    output_offset = (
        query_offset_0[:, None] * output_stride_0
        + query_offset_1[:, None] * output_stride_1
        + offs_d[None, :]
    )
    tl.store(output_ptr + output_offset, acc_total.to(output_ptr.dtype.element_ty), mask=query_mask)


def run_triton_attn(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seqused_k: torch.Tensor,
    softmax_scale: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Adaptive 6-tier 3D Split-KV MFMA PagedAttention for Qwen3.8-27B GQA-256 MTP=3."""
    if out is None:
        out = torch.empty_like(q)
    num_seqs = seqused_k.shape[0]
    num_query_heads = q.shape[1]
    num_kv_heads = k_cache.shape[2]
    num_queries_per_kv = num_query_heads // num_kv_heads
    head_dim = k_cache.shape[3]

    BLOCK_M = 32
    BLOCK_Q = (BLOCK_M + num_queries_per_kv - 1) // num_queries_per_kv
    TILE_SIZE = 16

    total_num_q_blocks = q.shape[0] // BLOCK_Q + num_seqs
    num_blocks = total_num_q_blocks * num_kv_heads

    if num_blocks < 16:
        num_segments = 64
    elif num_blocks < 32:
        num_segments = 32
    elif num_blocks < 64:
        num_segments = 16
    elif num_blocks < 128:
        num_segments = 8
    elif num_blocks < 256:
        num_segments = 4
    else:
        num_segments = 2

    seg_stride_q = num_kv_heads * num_segments * BLOCK_M
    seg_stride_h = num_segments * BLOCK_M
    seg_stride_s = BLOCK_M

    segm_out = torch.empty(
        (total_num_q_blocks, num_kv_heads, num_segments, BLOCK_M, head_dim),
        dtype=torch.float32,
        device=q.device,
    )
    segm_stats = torch.empty(
        (total_num_q_blocks, num_kv_heads, num_segments, 2 * BLOCK_M),
        dtype=torch.float32,
        device=q.device,
    )

    _attn_fwd_split[(total_num_q_blocks, num_kv_heads, num_segments)](
        query_ptr=q,
        key_cache_ptr=k_cache,
        value_cache_ptr=v_cache,
        block_tables_ptr=block_table,
        seq_lens_ptr=seqused_k,
        scale=softmax_scale,
        num_query_heads=num_query_heads,
        num_queries_per_kv=num_queries_per_kv,
        block_table_stride=block_table.stride(0),
        query_stride_0=q.stride(0),
        query_stride_1=q.stride(1),
        BLOCK_SIZE=k_cache.shape[1],
        TILE_SIZE=TILE_SIZE,
        HEAD_SIZE=head_dim,
        stride_k_cache_0=k_cache.stride(0),
        stride_k_cache_1=k_cache.stride(1),
        stride_k_cache_2=k_cache.stride(2),
        stride_k_cache_3=k_cache.stride(3),
        stride_v_cache_0=v_cache.stride(0),
        stride_v_cache_1=v_cache.stride(1),
        stride_v_cache_2=v_cache.stride(2),
        stride_v_cache_3=v_cache.stride(3),
        query_start_len_ptr=cu_seqlens_q,
        BLOCK_Q=BLOCK_Q,
        num_seqs=num_seqs,
        BLOCK_M=BLOCK_M,
        segm_out_ptr=segm_out,
        segm_stats_ptr=segm_stats,
        num_segments=num_segments,
        seg_stride_q=seg_stride_q,
        seg_stride_h=seg_stride_h,
        seg_stride_s=seg_stride_s,
        num_warps=4,
        num_stages=3,
    )

    _attn_reduce_kernel[(total_num_q_blocks, num_kv_heads)](
        output_ptr=out,
        segm_out_ptr=segm_out,
        segm_stats_ptr=segm_stats,
        query_start_len_ptr=cu_seqlens_q,
        num_query_heads=num_query_heads,
        num_queries_per_kv=num_queries_per_kv,
        output_stride_0=out.stride(0),
        output_stride_1=out.stride(1),
        HEAD_SIZE=head_dim,
        BLOCK_M=BLOCK_M,
        num_segments=num_segments,
        num_seqs=num_seqs,
        BLOCK_Q=BLOCK_Q,
        seg_stride_q=seg_stride_q,
        seg_stride_h=seg_stride_h,
        seg_stride_s=seg_stride_s,
        num_warps=4,
        num_stages=1,
    )
    return out
