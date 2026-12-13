"""Runtime pure-Triton MTP=3 plugin hook for vLLM ROCm (Qwen3.8-27B-FP8 on MI300X).

Activated automatically when this directory is placed first on PYTHONPATH.

Environment switches:
  VLLM_ATTN_3D_MTP_TRITON=1  -> Enable 3D Split-KV PagedAttention MTP=3 hook (2 <= max_seqlen_q <= 4, 1 <= num_seqs <= 64)
  VLLM_GDN_MTP_TRITON_FUSE=1 -> Enable GDN MTP=3 fused norm hook
"""
from __future__ import annotations

import importlib.abc
import os
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

_ATTN_MODE = os.environ.get("VLLM_ATTN_3D_MTP_TRITON", "1")
_GDN_MODE = os.environ.get("VLLM_GDN_MTP_TRITON_FUSE", "1")

_GDN_MOD = "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"
_UA_OPS_MOD = "vllm.v1.attention.ops.triton_unified_attention"
_UA_BACKEND_MOD = "vllm.v1.attention.backends.triton_attn"

_GDN_HOOK_INSTALLED = False
_ATTN_HOOK_INSTALLED = False
_GDN_HIT_LOGGED = False
_ATTN_HIT_LOGGED = 0


def _activate_gdn_mtp_hook() -> None:
    global _GDN_HOOK_INSTALLED
    if _GDN_HOOK_INSTALLED or _GDN_MODE == "0":
        return
    _GDN_HOOK_INSTALLED = True

    import torch
    from kernels.triton_gdn_mtp3 import run_triton_gdn_mtp3
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as qgla
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
    from vllm.utils.torch_utils import _encode_layer_name

    def _patched_forward_hip(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            self.activation == "silu"
            and self.conv_kernel_size == 4
            and self.conv1d.bias is None
            and self.norm.group_size is None
            and self.norm.norm_before_gate
            and self.norm.activation == "silu"
        ):
            num_tokens = hidden_states.size(0)
            projected_states_qkvz, _ = self.in_proj_qkvz(hidden_states)
            projected_states_ba, _ = self.in_proj_ba(hidden_states)
            projected_states_qkvz = projected_states_qkvz.view(num_tokens, -1)
            projected_states_ba = projected_states_ba.view(num_tokens, -1)
            core_attn_out = torch.zeros(
                (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            torch.ops.vllm.qwen_gdn_attention_core_fused_norm_packed(
                projected_states_qkvz,
                projected_states_ba,
                core_attn_out,
                layer_name=_encode_layer_name(self.prefix),
            )
            output, _ = self.out_proj(core_attn_out.flatten(-2))
            return output
        return self._orig_forward_hip(hidden_states)

    def _patched_forward_core_fused_norm_packed(
        self, mixed_qkvz: torch.Tensor, ba: torch.Tensor, core_attn_out: torch.Tensor
    ) -> None:
        global _GDN_HIT_LOGGED
        forward_context = get_forward_context()
        attn_metadata_raw = forward_context.attn_metadata
        qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
        attn_metadata = attn_metadata_raw.get(self.prefix) if isinstance(attn_metadata_raw, dict) else None
        if attn_metadata is None:
            self._warmup_prefill_kernels(mixed_qkvz[:, :qkv_size], 0)
            return

        if (
            attn_metadata.spec_sequence_masks is not None
            and attn_metadata.num_prefills == 0
            and attn_metadata.num_decodes == 0
            and attn_metadata.num_spec_decodes > 0
            and attn_metadata.uniform_spec_sequence_length == 4
            and attn_metadata.spec_state_indices_tensor is not None
            and attn_metadata.spec_state_indices_tensor.size(1) == 4
            and attn_metadata.num_actual_tokens == attn_metadata.num_spec_decodes * 4
        ):
            N = attn_metadata.num_spec_decodes
            nt = N * 4
            H = self.num_k_heads // self.tp_size
            HV = self.num_v_heads // self.tp_size
            K = self.head_k_dim
            V = self.head_v_dim
            conv_dim = qkv_size

            conv_state = self.kv_cache[0] if is_conv_state_dim_first() else self.kv_cache[0].transpose(-1, -2)
            ssm_state = self.kv_cache[1]
            conv_w = self.conv1d.weight.view(self.conv1d.weight.size(0), self.conv1d.weight.size(2))
            qkvz_act = mixed_qkvz[:nt]
            ba_act = ba[:nt]
            state_idx = attn_metadata.spec_state_indices_tensor[:N]
            nacc = attn_metadata.num_accepted_tokens[:N]
            scale = K ** -0.5

            if (
                K == 128
                and V == 128
                and HV % H == 0
                and qkvz_act.stride(1) == 1
                and core_attn_out.stride(1) == V
                and core_attn_out.stride(2) == 1
                and self.norm.weight.stride(0) == 1
            ):
                if not _GDN_HIT_LOGGED:
                    _GDN_HIT_LOGGED = True
                    print(f"[vllm_patch_hook] HIT GDN MTP=3: N={N} H={H} HV={HV} cs={tuple(conv_state.shape)}", flush=True)
                run_triton_gdn_mtp3(
                    qkvz_act, ba_act, conv_w, self.norm.weight, self.A_log, self.dt_bias,
                    conv_state, ssm_state, state_idx, nacc, scale, self.layer_norm_epsilon,
                    H=H, HV=HV, K=K, V=V, T_MTP=4, CONV_DIM=conv_dim, out=core_attn_out[:nt],
                )
                return

        self._orig_forward_core_fused_norm_packed(mixed_qkvz, ba, core_attn_out)

    if not hasattr(qgla.QwenGatedDeltaNetAttention, "_orig_forward_hip"):
        qgla.QwenGatedDeltaNetAttention._orig_forward_hip = qgla.QwenGatedDeltaNetAttention.forward_hip
        qgla.QwenGatedDeltaNetAttention._orig_forward_core_fused_norm_packed = (
            qgla.QwenGatedDeltaNetAttention._forward_core_fused_norm_packed
        )
        qgla.QwenGatedDeltaNetAttention.forward_hip = _patched_forward_hip
        qgla.QwenGatedDeltaNetAttention._forward_core_fused_norm_packed = _patched_forward_core_fused_norm_packed
        print("[vllm_patch_hook] Active: Qwen GDN MTP=3 Pure-Triton", flush=True)


def _activate_attn_3d_mtp_hook() -> None:
    global _ATTN_HOOK_INSTALLED
    if _ATTN_HOOK_INSTALLED or _ATTN_MODE == "0":
        return

    import torch
    from kernels.triton_attn_3d_mtp import run_triton_attn
    from vllm.v1.attention.ops import triton_unified_attention as tua
    from vllm.v1.kv_cache_interface import KVQuantMode

    _orig_ua = tua.unified_attention

    def _patched_unified_attention(
        q, k, v, out, cu_seqlens_q, max_seqlen_q, seqused_k, max_seqlen_k,
        softmax_scale, causal, window_size, block_table, softcap,
        q_descale, k_descale, v_descale,
        seq_threshold_3D=None, num_par_softmax_segments=None,
        softmax_segm_output=None, softmax_segm_max=None, softmax_segm_expsum=None,
        alibi_slopes=None, output_scale=None, qq_bias=None, sinks=None,
        mm_prefix_range=None, rswa_prefix_lens=None, rswa_window=None,
        use_alibi_sqrt=False, kv_quant_mode=KVQuantMode.NONE,
        k_scale_cache=None, v_scale_cache=None, chunk_lookback=-1,
        use_td=False, mm_prefix_clamp_sliding_window=False,
    ):
        global _ATTN_HIT_LOGGED
        num_seqs = seqused_k.shape[0]
        num_q_heads = q.shape[1]
        num_kv_heads = k.shape[2]
        num_queries_per_kv = num_q_heads // num_kv_heads if num_kv_heads > 0 else 0

        if (
            causal is True
            and isinstance(max_seqlen_q, int)
            and 2 <= max_seqlen_q <= 4
            and 1 <= num_seqs <= 64
            and q.dtype == torch.bfloat16
            and k.dtype == torch.bfloat16
            and v.dtype == torch.bfloat16
            and out.dtype == torch.bfloat16
            and kv_quant_mode == KVQuantMode.NONE
            and output_scale is None
            and sinks is None
            and alibi_slopes is None
            and qq_bias is None
            and mm_prefix_range is None
            and rswa_prefix_lens is None
            and rswa_window is None
            and window_size[0] < 0
            and window_size[1] < 0
            and (softcap is None or softcap == 0)
            and k.shape[1] >= 16
            and k.shape[1] == v.shape[1]
            and k.shape[1] % 16 == 0
            and k.shape[3] == 256
            and v.shape[3] == 256
            and num_q_heads % num_kv_heads == 0
            and num_queries_per_kv * 4 <= 32
            and q.stride(2) == 1
            and out.stride(2) == 1
            and k.stride(3) == 1
            and v.stride(3) == 1
        ):
            if _ATTN_HIT_LOGGED < 4:
                _ATTN_HIT_LOGGED += 1
                print(
                    f"[vllm_patch_hook] HIT ATTN 3D MTP=3: num_seqs={num_seqs} max_q={max_seqlen_q} bs={k.shape[1]} q={tuple(q.shape)}",
                    flush=True,
                )
            run_triton_attn(q, k, v, block_table, cu_seqlens_q, seqused_k, softmax_scale, out=out)
            return

        return _orig_ua(
            q=q, k=k, v=v, out=out, cu_seqlens_q=cu_seqlens_q, max_seqlen_q=max_seqlen_q,
            seqused_k=seqused_k, max_seqlen_k=max_seqlen_k, softmax_scale=softmax_scale,
            causal=causal, window_size=window_size, block_table=block_table, softcap=softcap,
            q_descale=q_descale, k_descale=k_descale, v_descale=v_descale,
            seq_threshold_3D=seq_threshold_3D, num_par_softmax_segments=num_par_softmax_segments,
            softmax_segm_output=softmax_segm_output, softmax_segm_max=softmax_segm_max,
            softmax_segm_expsum=softmax_segm_expsum, alibi_slopes=alibi_slopes,
            output_scale=output_scale, qq_bias=qq_bias, sinks=sinks, mm_prefix_range=mm_prefix_range,
            rswa_prefix_lens=rswa_prefix_lens, rswa_window=rswa_window, use_alibi_sqrt=use_alibi_sqrt,
            kv_quant_mode=kv_quant_mode, k_scale_cache=k_scale_cache, v_scale_cache=v_scale_cache,
            chunk_lookback=chunk_lookback, use_td=use_td,
            mm_prefix_clamp_sliding_window=mm_prefix_clamp_sliding_window,
        )

    tua._orig_unified_attention_vllm = _orig_ua
    tua.unified_attention = _patched_unified_attention
    if _UA_BACKEND_MOD in sys.modules:
        sys.modules[_UA_BACKEND_MOD].unified_attention = _patched_unified_attention
    _ATTN_HOOK_INSTALLED = True
    print("[vllm_patch_hook] Active: TRITON_ATTN 3D Split-KV MTP=3", flush=True)


def _sync_triton_attn_binding() -> None:
    if _ATTN_MODE != "0" and _UA_OPS_MOD in sys.modules and _UA_BACKEND_MOD in sys.modules:
        _activate_attn_3d_mtp_hook()
        sys.modules[_UA_BACKEND_MOD].unified_attention = sys.modules[_UA_OPS_MOD].unified_attention


_TARGETS = set()
if _GDN_MODE != "0":
    if _GDN_MOD in sys.modules:
        _activate_gdn_mtp_hook()
    else:
        _TARGETS.add(_GDN_MOD)
if _ATTN_MODE != "0":
    if _UA_OPS_MOD in sys.modules:
        _activate_attn_3d_mtp_hook()
    else:
        _TARGETS.add(_UA_OPS_MOD)
    if _UA_BACKEND_MOD in sys.modules:
        _sync_triton_attn_binding()
    else:
        _TARGETS.add(_UA_BACKEND_MOD)

if _TARGETS:
    class _VllmMtpPostImportFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname not in _TARGETS:
                return None
            idx = sys.meta_path.index(self) if self in sys.meta_path else -1
            if idx >= 0:
                sys.meta_path.pop(idx)
            spec = None
            try:
                for finder in list(sys.meta_path):
                    spec = finder.find_spec(fullname, path, target)
                    if spec is not None:
                        break
            finally:
                if len(_TARGETS) > 0:
                    sys.meta_path.insert(0, self)
            if spec is not None and spec.loader is not None and hasattr(spec.loader, "exec_module"):
                orig_exec = spec.loader.exec_module

                def _wrapped_exec(module):
                    orig_exec(module)
                    _TARGETS.discard(fullname)
                    if not _TARGETS and self in sys.meta_path:
                        sys.meta_path.remove(self)
                    if fullname == _GDN_MOD:
                        _activate_gdn_mtp_hook()
                    elif fullname == _UA_OPS_MOD:
                        _activate_attn_3d_mtp_hook()
                    elif fullname == _UA_BACKEND_MOD:
                        _sync_triton_attn_binding()

                spec.loader.exec_module = _wrapped_exec
            return spec

    sys.meta_path.insert(0, _VllmMtpPostImportFinder())
