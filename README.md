# Qwen3.8-27B-FP8 on MI300X + vLLM v0.32.0（纯 Triton L1 算子优化 & L2 算子融合）

> 本仓库面向 AMD Instinct MI300X (`gfx942`) 上 `vLLM v0.32.0` 部署 `Qwen3.8-27B-FP8`（`TRITON_ATTN + aiter_flydsl + MTP=3`），主要提供两项纯 Triton (`@triton.jit`) 解码优化实现：**L1 算子优化**（3D Split-KV PagedAttention `MTP=3`）与 **L2 算子融合**（Gated DeltaNet `MTP=3` 融合解码），并配套运行期无侵入 Hook、算子单元测试、一键启动/压测/精度脚本，以及 `4K/1K` 与 `16K/1K`（`C=1 / 8 / 32 / 64`）稳态实测基准数据。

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
| [bench/](bench/) | 实测 `4096/1024` 与 `16384/1024`（`C=1 / 8 / 32 / 64`）原始 `vllm bench serve` JSON 与汇总 |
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

## 7. 性能参考（`4K/1K` 与 `16K/1K` 稳态，`Qwen3.8-27B-FP8` on MI300X）

### 7.1 一键复现

```bash
bash bench.sh            # 测试开启 L1 + L2 后的 4K/1K 与 16K/1K (C=1 / 8 / 32 / 64)
bash bench_baseline.sh   # 自动切换关闭 Hook 跑原生 vLLM 基线对照
```

### 7.2 实测对比结果（已归档原始 `vllm bench serve` JSON）

> 测试口径：`dataset=random, random_range_ratio=0.0, ignore_eos, temperature=0, --no-enable-prefix-caching`。基线组完全关闭 Hook（`VLLM_ATTN_3D_MTP_TRITON=0`, `VLLM_GDN_MTP_TRITON_FUSE=0`，纯原生 `vLLM v0.32.0`）。

#### 场景 A：`4096 / 1024`（稳态连续批处理）

| 并发 (`N`) | 指标 | 基线（原生 vLLM） | 本仓库（`L1 + L2`） | 相对变化 | 原始证据 |
| --- | --- | ---: | ---: | --- | --- |
| **`C=1`** (`N=4`) | **输出吞吐** | `172.55 tok/s` | **`198.19 tok/s`** | **`+14.9%`** | [base](bench/base_4096_1024_c1.json) · [opt](bench/opt_4096_1024_c1.json) |
| | **`Median TPOT`** | `5.19 ms` | **`4.51 ms`** | **`1.15×` (`-13.1%`)** | |
| | **`Median ITL`** | `19.13 ms` | **`14.76 ms`** | **`1.30×` (`-22.9%`)** | |
| **`C=8`** (`N=32`) | **输出吞吐** | `668.37 tok/s` | **`817.73 tok/s`** | **`+22.3%`** | [base](bench/base_4096_1024_c8.json) · [opt](bench/opt_4096_1024_c8.json) |
| | **`Median TPOT`** | `10.07 ms` | **`8.34 ms`** | **`1.21×` (`-17.1%`)** | |
| | **`Median ITL`** | `24.92 ms` | **`19.79 ms`** | **`1.26×` (`-20.6%`)** | |
| **`C=32`** (`N=96`) | **输出吞吐** | `1140.46 tok/s` | **`1210.64 tok/s`** | **`+6.2%`** | [base](bench/base_4096_1024_c32.json) · [opt](bench/opt_4096_1024_c32.json) |
| | **`Median TPOT`** | `22.85 ms` | **`21.39 ms`** | **`1.07×` (`-6.4%`)** | |
| | **`Median ITL`** | `43.41 ms` | **`37.79 ms`** | **`1.15×` (`-12.9%`)** | |
| **`C=64`** (`N=128`) | **输出吞吐** | `1322.59 tok/s` | **`1354.40 tok/s`** | **`+2.4%`** | [base](bench/base_4096_1024_c64.json) · [opt](bench/opt_4096_1024_c64.json) |
| | **`Median TPOT`** | `37.71 ms` | **`35.88 ms`** | **`1.05×` (`-4.9%`)** | |
| | **`Median ITL`** | `66.00 ms` | **`61.82 ms`** | **`1.07×` (`-6.3%`)** | |

#### 场景 B：`16384 / 1024`（长上下文稳态）

| 并发 (`N`) | 指标 | 基线（原生 vLLM） | 本仓库（`L1 + L2`） | 相对变化 | 原始证据 |
| --- | --- | ---: | ---: | --- | --- |
| **`C=1`** (`N=4`) | **输出吞吐** | `87.60 tok/s` | **`142.18 tok/s`** | **`+62.3%`** | [base](bench/base_16384_1024_c1.json) · [opt](bench/opt_16384_1024_c1.json) |
| | **`Median TPOT`** | `8.74 ms` | **`4.30 ms`** | **`2.03×` (`-50.8%`)** | |
| | **`Median ITL`** | `31.02 ms` | **`15.23 ms`** | **`2.04×` (`-50.9%`)** | |
| **`C=8`** (`N=16`) | **输出吞吐** | `239.61 tok/s` | **`290.88 tok/s`** | **`+21.4%`** | [base](bench/base_16384_1024_c8.json) · [opt](bench/opt_16384_1024_c8.json) |
| | **`Median TPOT`** | `21.46 ms` | **`17.18 ms`** | **`1.25×` (`-19.9%`)** | |
| | **`Median ITL`** | `37.09 ms` | **`22.56 ms`** | **`1.64×` (`-39.2%`)** | |
| **`C=32`** (`N=64`) | **输出吞吐** | `322.40 tok/s` | **`340.52 tok/s`** | **`+5.6%`** | [base](bench/base_16384_1024_c32.json) · [opt](bench/opt_16384_1024_c32.json) |
| | **`Median TPOT`** | `68.66 ms` | **`64.36 ms`** | **`1.07×` (`-6.3%`)** | |
| | **`Median ITL`** | `66.18 ms` | **`49.16 ms`** | **`1.35×` (`-25.7%`)** | |
| **`C=64`** (`N=128`) | **输出吞吐** | `342.42 tok/s` | **`352.25 tok/s`** | **`+2.9%`** | [base](bench/base_16384_1024_c64.json) · [opt](bench/opt_16384_1024_c64.json) |
| | **`Mean TPOT`** | `139.58 ms` | **`135.66 ms`** | **`-2.8%`** | |
| | **`Median ITL`** | `100.74 ms` | **`84.82 ms`** | **`1.19×` (`-15.8%`)** | |

---

## 8. 注意事项

* **Shape 与配置范围**：当前核针对 `Qwen3.8-27B-FP8`（`HEAD_DIM=256`, `GQA 24:4`, GDN `H=16, HV=48, K=V=128`, `MTP=3`）与 `MI300X (gfx942)` 验证；若调整并发、页大小或模型切分，请先执行 `bash smoke.sh` 校验。
* **Hook 生效方式**：`run.sh` 默认将 `hook/` 放在容器 `PYTHONPATH` 最前；务必配置有效的本地 `MODEL_PATH`。
