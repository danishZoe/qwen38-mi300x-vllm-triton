"""AMD ROCm/aiter + vLLM strict correctness & multi-concurrency unit test suite."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from aiter.test_common import checkAllclose

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kernels.triton_attn_3d_mtp import run_triton_attn
from kernels.triton_gdn_mtp3 import run_triton_gdn_mtp3


def _check_tensor(
    name: str,
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    aiter_atol: float = 1.5e-2,
    aiter_rtol: float = 1e-2,
    aiter_err_ratio: float = 0.01,
    vllm_atol: float = 2e-2,
    vllm_rtol: float = 2e-2,
) -> None:
    assert actual.shape == expected.shape, f"{name}: shape mismatch {actual.shape} vs {expected.shape}"
    assert not torch.isnan(actual).any() and not torch.isinf(actual).any(), f"{name}: NaN/Inf detected"
    diff = (actual.float() - expected.float()).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    err_ratio = float(
        checkAllclose(
            actual.to(torch.bfloat16),
            expected.to(torch.bfloat16),
            atol=aiter_atol,
            rtol=aiter_rtol,
            tol_err_ratio=aiter_err_ratio,
            printLog=False,
        )
    )
    assert err_ratio <= aiter_err_ratio, f"{name}: aiter checkAllclose err_ratio={err_ratio*100:.3f}% max_abs={max_abs:.5f}"
    torch.testing.assert_close(actual.to(expected.dtype), expected, atol=vllm_atol, rtol=vllm_rtol)
    print(f"  [PASS] {name:30s} | max_abs={max_abs:.5f} | aiter_err={err_ratio*100:.3f}%", flush=True)


def _ref_paged_attn_fp32(query, key_cache, value_cache, query_lens, kv_lens, block_tables, scale):
    num_seqs = len(query_lens)
    _, block_size, num_kv_heads, head_size = key_cache.shape
    num_q_heads = query.shape[1]
    gqa = num_q_heads // num_kv_heads
    outputs = []
    start_idx = 0
    for i in range(num_seqs):
        q_len = query_lens[i]
        kv_len = kv_lens[i]
        num_kv_blocks = (kv_len + block_size - 1) // block_size
        blk_idx = block_tables[i, :num_kv_blocks].long()
        k = key_cache[blk_idx].reshape(-1, num_kv_heads, head_size)[:kv_len].float()
        v = value_cache[blk_idx].reshape(-1, num_kv_heads, head_size)[:kv_len].float()
        if gqa != 1:
            k = k.repeat_interleave(gqa, dim=1)
            v = v.repeat_interleave(gqa, dim=1)
        q = query[start_idx : start_idx + q_len].float().transpose(0, 1).unsqueeze(0)
        q_pos = torch.arange(kv_len - q_len, kv_len, device=query.device).unsqueeze(1)
        k_pos = torch.arange(kv_len, device=query.device).unsqueeze(0)
        out = F.scaled_dot_product_attention(q, k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0), attn_mask=(k_pos <= q_pos), scale=scale)
        outputs.append(out.squeeze(0).transpose(0, 1).to(query.dtype))
        start_idx += q_len
    return torch.cat(outputs, dim=0)


def _ref_gdn_mtp3_fp32(qkvz, ba, conv_w, norm_w, A_log, dt_bias, conv_state, ssm_state, state_idx, nacc, scale, eps):
    N, T = state_idx.shape
    H, HV, K, V = 16, 48, 128, 128
    CONV_DIM = 2 * H * K + HV * V
    gqa = HV // H
    num_slots = min(conv_state.shape[0], ssm_state.shape[0])

    conv_slots = state_idx[:, 0].long()
    init_slots = state_idx[torch.arange(N, device=qkvz.device), (nacc - 1).long()].long()
    valid_mask = (conv_slots > 0) & (conv_slots < num_slots) & (init_slots > 0) & (init_slots < num_slots)

    qkv_x = qkvz[:, :CONV_DIM].view(N, T, CONV_DIM).float()
    z_all = qkvz[:, CONV_DIM:].view(N, T, HV, V).float()
    w = conv_w.float()

    conv_out = torch.zeros((N, T, CONV_DIM), dtype=torch.float32, device=qkvz.device)
    for i_n in range(N):
        if not bool(valid_mask[i_n].item()):
            continue
        csl = int(conv_slots[i_n].item())
        off = int(nacc[i_n].item()) - 1
        hist = conv_state[csl, :, off : off + 3].float()
        cat_in = torch.cat([hist, qkv_x[i_n].transpose(0, 1)], dim=1)
        conv_state[csl, :, 0:6] = cat_in[:, 1:7].to(conv_state.dtype)
        for t in range(T):
            conv_out[i_n, t] = F.silu((cat_in[:, t : t + 4] * w).sum(dim=1))

    q_exp = conv_out[:, :, : H * K].view(N, T, H, K).repeat_interleave(gqa, dim=2)
    k_exp = conv_out[:, :, H * K : 2 * H * K].view(N, T, H, K).repeat_interleave(gqa, dim=2)
    v_all = conv_out[:, :, 2 * H * K :].view(N, T, HV, V)
    q_exp = q_exp * torch.rsqrt((q_exp * q_exp).sum(dim=-1, keepdim=True) + 1e-6) * scale
    k_exp = k_exp * torch.rsqrt((k_exp * k_exp).sum(dim=-1, keepdim=True) + 1e-6)

    ba_v = ba.view(N, T, 2 * HV).float()
    exp_A = torch.exp(A_log.float()).view(1, HV)
    dt_b = dt_bias.float().view(1, HV)
    nw = norm_w.float().view(1, 1, V)

    safe_init = torch.where(valid_mask, init_slots, torch.zeros_like(init_slots))
    h = ssm_state[safe_init].float().clone()
    outs = torch.zeros((N, T, HV, V), dtype=torch.bfloat16, device=qkvz.device)
    for t in range(T):
        sp = F.softplus(ba_v[:, t, HV:] + dt_b, beta=1.0, threshold=20.0)
        g = torch.exp(-exp_A * sp).view(N, HV, 1, 1)
        beta = torch.sigmoid(ba_v[:, t, :HV]).view(N, HV, 1)
        h = h * g
        proj = torch.einsum("nhvk,nhk->nhv", h, k_exp[:, t])
        h = h + ((v_all[:, t] - proj) * beta).unsqueeze(-1) * k_exp[:, t].unsqueeze(-2)
        ot = torch.einsum("nhvk,nhk->nhv", h, q_exp[:, t])
        r = torch.rsqrt((ot * ot).mean(dim=-1, keepdim=True) + eps)
        normed = (ot * r * nw * F.silu(z_all[:, t])).to(torch.bfloat16)
        outs[:, t] = torch.where(valid_mask.view(N, 1, 1), normed, torch.zeros_like(normed))

        f_slots = state_idx[:, t].long()
        store_mask = valid_mask & (f_slots > 0) & (f_slots < num_slots)
        if bool(store_mask.any().item()):
            ssm_state[f_slots[store_mask]] = h[store_mask]

    return outs.reshape(N * T, HV, V)


def test_attn_3d_mtp(device: str = "cuda") -> None:
    print("=== ATTN 3D MTP (triton_attn_3d_mtp) AMD ROCm/aiter + vLLM Acceptance Suite ===", flush=True)
    torch.manual_seed(42)
    HEAD_DIM, NUM_Q, NUM_KV = 256, 24, 4
    scale = HEAD_DIM ** -0.5

    # block_size = 16 suite
    bs16 = 16
    nb16 = 9 * (16384 // bs16)
    k16 = torch.randn((nb16, bs16, NUM_KV, HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.4
    v16 = torch.randn((nb16, bs16, NUM_KV, HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.4
    perm16 = (torch.arange(nb16, dtype=torch.int32, device=device) * 37 + 13) % nb16

    for label, q_lens, kv_lens, poison in [
        ("A1_C1_16384_bs16", [4], [16384], False),
        ("A2_C8_16384_bs16", [4] * 8, [16384] * 8, False),
        ("A3_q1_k1_poison", [1], [1], True),
        ("A3_q4_k17_poison", [4], [17], True),
        ("A3_q4_k64_poison", [4], [64], True),
        ("A3_q4_k513_poison", [4], [513], True),
        ("A4_mixed_hetero_poison", [4] * 8, [37, 1023, 64, 4097, 513, 16, 8192, 128], True),
        ("A5_var_qlen_1234", [1, 2, 3, 4], [2048, 2048, 2048, 2048], False),
    ]:
        num_seqs = len(q_lens)
        q = torch.randn((sum(q_lens), NUM_Q, HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.4
        bt = torch.zeros((num_seqs, (max(kv_lens) + bs16 - 1) // bs16), dtype=torch.int32, device=device)
        off = 0
        for i, kl in enumerate(kv_lens):
            nb = (kl + bs16 - 1) // bs16
            bt[i, :nb] = perm16[off : off + nb]
            off += nb
        cu_q = torch.zeros(num_seqs + 1, dtype=torch.int32, device=device)
        cu_q[1:] = torch.cumsum(torch.tensor(q_lens, dtype=torch.int32, device=device), dim=0)
        seq_k = torch.tensor(kv_lens, dtype=torch.int32, device=device)
        if poison:
            p = torch.full((max(sum(q_lens), 32), NUM_Q, 64, HEAD_DIM), float("nan"), dtype=torch.bfloat16, device=device)
            del p
        ref = _ref_paged_attn_fp32(q, k16, v16, q_lens, kv_lens, bt, scale)
        out = run_triton_attn(q, k16, v16, bt, cu_q, seq_k, scale)
        torch.cuda.synchronize()
        _check_tensor(label, out, ref)

    del k16, v16, perm16
    torch.cuda.empty_cache()

    # block_size = 800 high-concurrency suite (vLLM hybrid block size)
    bs800 = 800
    nb800_16k = (16384 + bs800 - 1) // bs800
    k800 = torch.randn((32 * nb800_16k, bs800, NUM_KV, HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.4
    v800 = torch.randn((32 * nb800_16k, bs800, NUM_KV, HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.4
    perm800 = (torch.arange(32 * nb800_16k, dtype=torch.int32, device=device) * 37 + 13) % (32 * nb800_16k)

    for label, C, kl in [("A6_bs800_C8_4096", 8, 4096), ("A6_bs800_C32_16384", 32, 16384)]:
        nb = (kl + bs800 - 1) // bs800
        q = torch.randn((C * 4, NUM_Q, HEAD_DIM), dtype=torch.bfloat16, device=device) * 0.4
        bt = perm800[: C * nb].view(C, nb).contiguous()
        cu_q = torch.arange(0, C * 4 + 1, 4, dtype=torch.int32, device=device)
        seq_k = torch.full((C,), kl, dtype=torch.int32, device=device)
        ref = torch.cat([
            _ref_paged_attn_fp32(q[i * 4 : (i + 4) * 4], k800, v800, [4] * 4, [kl] * 4, bt[i : i + 4], scale)
            for i in range(0, C, 4)
        ], dim=0)
        out = run_triton_attn(q, k800, v800, bt, cu_q, seq_k, scale)
        torch.cuda.synchronize()
        _check_tensor(label, out, ref)


def test_gdn_mtp3(device: str = "cuda") -> None:
    print("\n=== GDN MTP=3 (triton_gdn_mtp3) AMD ROCm/aiter + vLLM Acceptance Suite ===", flush=True)
    torch.manual_seed(123)
    H, HV, K, V, T = 16, 48, 128, 128, 4
    CONV_DIM = 2 * H * K + HV * V
    QKVZ_DIM = CONV_DIM + HV * V
    BA_DIM = 2 * HV
    scale, eps = K ** -0.5, 1e-6

    conv_w = (torch.randn((CONV_DIM, 4), dtype=torch.bfloat16, device=device) * 0.2).contiguous()
    norm_w = (torch.ones((V,), dtype=torch.bfloat16, device=device) + torch.randn((V,), dtype=torch.bfloat16, device=device) * 0.05).contiguous()
    A_log = (torch.randn((HV,), dtype=torch.float32, device=device) * 0.25 - 1.0).contiguous()
    dt_bias = (torch.randn((HV,), dtype=torch.float32, device=device) * 0.25).contiguous()

    def run_case(label: str, N: int, state_idx_cpu: torch.Tensor, nacc_cpu: torch.Tensor, steps: int = 1, repeats: int = 1):
        num_slots = max(int(state_idx_cpu.max().item()) + 8, 64)
        for rep in range(repeats):
            cs_ref = (torch.randn((num_slots, CONV_DIM, 6), dtype=torch.bfloat16, device=device) * 0.1).contiguous()
            ss_ref = (torch.randn((num_slots, HV, V, K), dtype=torch.float32, device=device) * 0.05).contiguous()
            cs_dut, ss_dut = cs_ref.clone(), ss_ref.clone()
            state_idx = state_idx_cpu.to(device=device, dtype=torch.int32).contiguous()
            nacc = nacc_cpu.to(device=device, dtype=torch.int32).contiguous()
            for st in range(steps):
                qkvz = (torch.randn((N * T, QKVZ_DIM), dtype=torch.bfloat16, device=device) * 0.2).contiguous()
                ba = (torch.randn((N * T, BA_DIM), dtype=torch.bfloat16, device=device) * 0.2).contiguous()
                out_ref = _ref_gdn_mtp3_fp32(qkvz, ba, conv_w, norm_w, A_log, dt_bias, cs_ref, ss_ref, state_idx, nacc, scale, eps)
                out_dut = run_triton_gdn_mtp3(qkvz, ba, conv_w, norm_w, A_log, dt_bias, cs_dut, ss_dut, state_idx, nacc, scale, eps)
                torch.cuda.synchronize()
                if rep == repeats - 1 and st == steps - 1:
                    _check_tensor(f"{label}_out", out_dut, out_ref, vllm_atol=5e-2, vllm_rtol=3e-2)
                    _check_tensor(f"{label}_ssm", ss_dut, ss_ref, vllm_atol=5e-2, vllm_rtol=3e-2)
                else:
                    assert float((out_dut.float() - out_ref.float()).abs().max().item()) < 5e-2
                cs_diff = float((cs_dut.float() - cs_ref.float()).abs().max().item())
                assert cs_diff == 0.0, f"{label} conv mismatch max_abs={cs_diff}"

    run_case("G1_N1_nacc1", 1, torch.tensor([[1, 2, 3, 4]]), torch.tensor([1]))
    run_case("G2_N8_mixed_nacc", 8, torch.arange(1, 1 + 8 * T).view(8, T), torch.tensor([1, 2, 3, 4, 1, 2, 3, 4]))
    sidx_pad = torch.arange(1, 1 + 8 * T).view(8, T)
    sidx_pad[2, 2:] = 0
    sidx_pad[5, :] = 0
    run_case("G3_N8_pad_slot0", 8, sidx_pad, torch.tensor([1, 2, 2, 4, 2, 1, 4, 3]))
    for N, lbl in [(32, "G4_N32_race_2x"), (64, "G5_N64_race_2x")]:
        run_case(lbl, N, torch.arange(1, 1 + N * T).view(N, T), torch.tensor([(i % 4) + 1 for i in range(N)]), repeats=2)
    run_case("G6_N4_multistep5", 4, torch.arange(1, 1 + 4 * T).view(4, T), torch.tensor([1, 2, 3, 4]), steps=5)


if __name__ == "__main__":
    test_attn_3d_mtp()
    test_gdn_mtp3()
    print("\nALL AMD ROCM / VLLM ACCEPTANCE TESTS PASSED", flush=True)
