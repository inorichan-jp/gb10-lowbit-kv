# Beyond the Roofline: Diagnosing Low-Bit KV-Cache Decoding Stalls on NVIDIA GB10 Unified Memory

**Paper:** [PDF (`paper/main.pdf`)](paper/main.pdf)  
**Author:** Zhou Shen (Graduate School of Information Science and Electrical Engineering, Kyushu University)  
**Contact:** `shen.zhou.964@s.kyushu-u.ac.jp`

## Summary

On NVIDIA GB10 unified memory (DGX Spark, `sm_121`, 48 SMs, 273.1 GB/s LPDDR5X, 119.7 GiB unified RAM), low memory bandwidth expands the nominal thread-instruction budget ($R_{\mathrm{peak}}/BW$) by **5.4--11.6x** over H100/H200/B200 (54.4 inst/B nominal / 58.7 inst/B vs. 253.1 GB/s measured `cudaMalloc` streaming at sustained 2.418 GHz). Yet a wider nominal budget does not guarantee bandwidth saturation.

### Key Findings

- **Microarchitectural Stalls Below the Nominal Budget (RQ1):**
  - Four fused low-bit CUDA-core kernels below 58.7 inst/B attain only **35.6--67.3%** of the 253.1 GB/s streaming-bandwidth roofline upper bound.
  - Across all 10 fused CUDA-core kernels (no selection filter), treating the bound as a naive predictor incurs **82.7%** MAPE (**17.4%** under coarse leave-one-family-out calibration; **70.5% -> 21.4%** after wave-aligning `v3`).
  - Zero-spill stepwise and same-pass occupancy (`smsp__warps_active/12`) ablations isolate coalesced 4-token `LDG.128` + affine folding (**+40.1%** at matched $I_f$ and occupancy), Tensor-Core MMA (**+11.1%**), occupancy gains (**+6.3% to +45.4%**, while showing 4-CTA `smem-Q` remains 19.3% slower than 2-CTA `reg-Q`), and 1.33-wave quantization in `v3` (**+32--33%** aligned).
- **End-to-End 8B--70B vLLM Serving, Accuracy, and Upstream Fixes (RQ2):**
  - Driver `cudaMalloc` streaming reaches **253.1 GB/s** vs. **164.4 GB/s** on `cudaMallocManaged`.
  - In vLLM 0.36.0 (`FLASHINFER` backend), NVFP4 reaches **1.98x** (8B) and **1.49x** (70B) at 127K $B=1$, **2.56x** highest-tested throughput at 8B 64K $B=8$, **2.40x** max-concurrency throughput at 8B $B=16$, and at least **2.40x** on 70B 64K ($B=4$ vs. BF16 $B=2$).
  - Exact paired McNemar tests with Holm--Bonferroni correction show model-dependent reasoning sensitivity on GSM8K-1319 (**-3.56 pp**, Holm $p=0.0057$ on Llama-3.1-8B vs. **-0.68 pp**, $p=0.298$ n.s. on Qwen3-8B) and **-3.31 pp** ($p=0.100$ n.s.) on expanded 32K RULER-VT ($N=260$).
  - Upstream pull requests motivated by our CUPTI and `ncu` diagnostics:
    - [flashinfer-ai/flashinfer#11581](https://github.com/flashinfer-ai/flashinfer/pull/11581) (eliminates XQA 64-byte local-memory spill for 4-bit KV caches)
    - [vllm-project/vllm#79050](https://github.com/vllm-project/vllm/pull/79050) (routes standard single-token SM121 NVFP4 decode to FlashInfer FA2 while retaining XQA for speculative decoding)
- **Exploratory Sub-4-Bit `sm_121` Tensor-Core Case Study (RQ3):**
  - Native `sm_121` `INT2_tc` (2.5-bit) and `K4V2_tc` (3.5-bit) reach **6.39x** and **4.55x** isolated 128K $B=4$ kernel speedups, with **+4.5--4.9%** inner-loop WHT overhead.

## Code & Artifacts

Custom `sm_121` CUDA/Tensor-Core kernels, profiling scripts, raw `ncu`/vLLM measurements, and figure-generation code will be released in this repository upon arXiv publication.

## Citation

```bibtex
@misc{shen2026beyondroofline,
  title={Beyond the Roofline: Diagnosing Low-Bit KV-Cache Decoding Stalls on NVIDIA GB10 Unified Memory},
  author={Shen, Zhou},
  year={2026},
  howpublished={\url{https://github.com/inorichan-jp/gb10-lowbit-kv}}
}
```
