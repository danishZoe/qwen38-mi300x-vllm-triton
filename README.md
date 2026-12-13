# Qwen3.8-27B-FP8 on MI300X + vLLM v0.32.0（纯 Triton L1 算子优化 & L2 算子融合）

> 本仓库面向 AMD Instinct MI300X (`gfx942`) 上 `vLLM v0.32.0` 部署 `Qwen3.8-27B-FP8`（`TRITON_ATTN + aiter_flydsl + MTP=3`），主要提供两项纯 Triton (`@triton.jit`) 解码优化实现：**L1 算子优化**（3D Split-KV PagedAttention `MTP=3`）与 **L2 算子融合**（Gated DeltaNet `MTP=3` 融合解码），并配套运行期无侵入 Hook、算子单元测试、一键启动/压测/精度脚本，以及 `16K` 长上下文 `C=1 / C=8 / C=32` 端到端实测基准数据。

---

## 1. 简介

本仓库通过运行期 `PYTHONPATH` 无侵入注入 [hook/sitecustomize.py](hook/sitecustomize.py)，为 `Qwen3.8-27B-FP8` 在 `MTP=3`（`T=4`）解码阶段加入以下两项纯 Triton 实现，开箱即用：

* **L1 算子优化**（[kernels/triton_attn_3d_mtp.py](kernels/triton_attn_3d_mtp.py)）：Full Attention `TRITON_ATTN` 3D Split-KV `MTP=3` 纯 Triton PagedAttention 解码优化内核。
* **L2 算子融合**（[kernels/triton_gdn_mtp3.py](kernels/triton_gdn_mtp3.py)）：`Qwen` Gated DeltaNet `MTP=3` 纯 Triton 融合解码内核。

| 仓库目录 | 说明 |
| --- | --- |
| [hook/sitecustomize.py](hook/sitecustomize.py) | `vLLM` 无侵入运行时注入入口（默认同时开启 L1 与 L2，支持环境变量独立开关与自动回退） |
| [kernels/triton_attn_3d_mtp.py](kernels/triton_attn_3d_mtp.py) | **L1 算子优化**：`TRITON_ATTN` 3D Split-KV `MTP=3` 纯 Triton PagedAttention 内核 |
| [kernels/triton_gdn_mtp3.py](kernels/triton_gdn_mtp3.py) | **L2 算子融合**：`Qwen` Gated DeltaNet `MTP=3` 纯 Triton 融合解码内核 |
| [tests/verify_amd_accept.py](tests/verify_amd_accept.py) | AMD `ROCm/aiter` `checkAllclose` + `vLLM` Pure-PyTorch FP32 算子单元测试套件 |
| [bench/](bench/) | 实测 `16384/512` `C=1 / C=8 / C=32` 原始 `vllm bench serve` JSON 与对照汇总 |
| [accuracy/](accuracy/) | `GSM8K` 与 `GPQA-Diamond` 整机生成精度对照汇总 |

---

## 2. 验证环境

| 项目 | 已测环境 |
| --- | --- |
| GPU 硬件 | AMD Instinct MI300X VF (`gfx942`, 192 GB HBM3) × 1 |
| 容器镜像 | `vllm/vllm-openai-rocm:v0.32.0` |
| 模型 | `Qwen3.8-27B-FP8`（混合 GDN + FullAttn 24:4 GQA, `head_dim=256`, 页大小 `block_size=800`） |
| 服务配置 | `TRITON_ATTN` + `{"gdn_prefill_backend":"aiter_flydsl"}` + `MTP=3`、`--no-enable-prefix-caching`、`--gpu-memory-utilization 0.88`、`--max-model-len 32768` |

---

## 3. 适用范围与运行开关

* **环境变量开关**（默认全部开启，`0` 为关闭并回退原生路径）：
  * `VLLM_ATTN_3D_MTP_TRITON=1`：开启 **L1 算子优化**（`TRITON_ATTN` 3D Split-KV `MTP=3`）
  * `VLLM_GDN_MTP_TRITON_FUSE=1`：开启 **L2 算子融合**（GDN `MTP=3` 融合内核）
* **激活条件**：
  * L1 算子优化：因果注意力、`HEAD_DIM=256`、`block_size` 为 `16` 的倍数（覆盖 `16` / `800`）、`2 <= max_seqlen_q <= 4`、`1 <= num_seqs <= 64`、`bfloat16` 无额外量化/滑窗/softcap。
  * L2 算子融合：`T=4`、`K=V=128`、`conv_kernel_size=4`、`silu` 激活及 `num_spec_decodes > 0` 的纯解码步。
  * Mixed Prefill 步或超出上述边界时，[hook/sitecustomize.py](hook/sitecustomize.py) 会自动无缝回退至 `vLLM` 原生实现。

---

## 4. 服务启动脚本

设置本地模型路径与输出目录后即可一键启动：

```bash
export MODEL_PATH=/your/path/to/Qwen3.8-27B-FP8
export WORK_DIR=./outputs

bash run.sh     # 启动带纯 Triton Hook 的 vLLM 服务（默认端口 18210）
bash stop.sh    # 停止并移除容器
```

启动成功日志会打印以下激活回执，并在请求命中时输出 `[vllm_patch_hook] HIT ...`：

```text
[vllm_patch_hook] Active: Qwen GDN MTP=3 Pure-Triton
[vllm_patch_hook] Active: TRITON_ATTN 3D Split-KV MTP=3
```

---

## 5. Smoke 与算子单元测试

```bash
bash smoke.sh
```

1. **算子级验收**（[tests/verify_amd_accept.py](tests/verify_amd_accept.py)）：在容器内对照 **Pure-PyTorch FP32 参考实现** 与 **AMD `ROCm/aiter` `checkAllclose` (`1.5e-2 / 1e-2`, `tol_err_ratio=1%`) + `vLLM assert_close`**，覆盖：
   * Full Attention：`block_size=16 / 800`、`seq_len=1..16384`、异长混批、变长 `q_len=[1..4]`、`C=1..32`；
   * GDN `MTP=3`：`N=1, 8, 32, 64`、混合 `nacc=[1..4]`、`slot <= 0` Padding 保护、`5` 步连续滚动及 `conv_state` 零误差校验。
2. **服务冒烟**：若 `run.sh` 已就绪，同时校验 `/v1/chat/completions` 在线响应。

---

## 6. 精度测评

使用 `evalscope`（`enable_thinking=false`, `temperature=0.0`, `batch=64`）对端到端服务实测对比：

```bash
bash eval.sh gpqa_diamond gsm8k
```

| 数据集 | 基线对照 | 本仓库版本 | 结论 |
| --- | ---: | ---: | --- |
| **`GSM8K`** | `0.9712` (`231.91s`) | **`0.9704`** (`225.54s`) | 持平（`-0.08%`）✅ |
| **`GPQA-Diamond`** | `0.6010` (`172.75s`) | **`0.5909`** (`168.46s`) | 正常边界波动 ✅ |

汇总记录见 [accuracy/summary_opt_vs_base.json](accuracy/summary_opt_vs_base.json)。

---

## 7. 性能参考（`16384 / 512`，`Qwen3.8-27B-FP8` on MI300X）

### 7.1 一键复现

```bash
bash bench.sh            # 测试本仓库优化版在 C=1 / C=8 / C=32 下的端到端性能
bash bench_baseline.sh   # 自动切换关闭 Hook 跑原生路径对照
```

### 7.2 实测对比结果（已归档原始 `vllm bench serve` JSON）

> 测试口径：`dataset=random, input_len=16384, output_len=512, ignore_eos, temperature=0, --no-enable-prefix-caching`。

| 并发档位 | 指标 | 基线对照 | 本仓库版本 | 相对变化 | 原始证据 |
| --- | --- | ---: | ---: | --- | --- |
| **`16K / C=1`** (`N=4`) | **`Median ITL`** | `29.84 ms` | **`15.31 ms`** | **`1.95×` (`-48.7%`)** | [base](bench/base_c1_16384_512.json) · [opt](bench/opt_c1_16384_512.json) |
| | **`Mean TPOT`** | `8.87 ms` | **`4.75 ms`** | **`1.87×` (`-46.4%`)** | |
| | **`Median TPOT`** | `8.64 ms` | **`4.42 ms`** | **`1.95×` (`-48.8%`)** | |
| | **输出吞吐** | `71.14 tok/s` | **`100.31 tok/s`** | **`+41.0%`** | |
| | **`Mean E2EL`** | `7196.54 ms` | **`5103.84 ms`** | **`-29.1%`** | |
| **`16K / C=8`** (`N=8`) | **`Median ITL`** | `35.74 ms` | **`22.55 ms`** | **`1.59×` (`-36.9%`)** | [base](bench/base_c8_16384_512.json) · [opt](bench/opt_c8_16384_512.json) |
| | **`Mean TPOT`** | `23.61 ms` | **`19.74 ms`** | **`1.20×` (`-16.4%`)** | |
| | **输出吞吐** | `147.48 tok/s` | **`165.24 tok/s`** | **`+12.0%`** | |
| **`16K / C=32`** (`N=32`) | **`Median ITL`** | `64.01 ms` | **`48.71 ms`** | **`1.31×` (`-23.9%`)** | [base](bench/base_c32_16384_512.json) · [opt](bench/opt_c32_16384_512.json) |
| | **`Mean TPOT`** | `89.86 ms` | **`85.66 ms`** | **`-4.7%`** | |
| | **输出吞吐** | `175.95 tok/s` | **`186.44 tok/s`** | **`+6.0%`** | |

---

## 8. 注意事项

* **Shape 与配置范围**：当前核针对 `Qwen3.8-27B-FP8`（`HEAD_DIM=256`, `GQA 24:4`, GDN `H=16, HV=48, K=V=128`, `MTP=3`）与 `MI300X (gfx942)` 验证；若调整并发、页大小或模型切分，请先执行 `bash smoke.sh` 校验。
* **Hook 生效方式**：`run.sh` 默认将 `hook/` 放在容器 `PYTHONPATH` 最前；务必配置有效的本地 `MODEL_PATH`。
