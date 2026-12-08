# Qwen4-35B-A3B speed study — Phase 0/1 baseline

Historical baseline: valid CUDA timings and loader metadata. Later rounds add placement, KV and backend experiments; see the root README.

## Frozen setup

- Engine: llama.cpp b13041, commit `56354d960`, CUDA 12.8 runtime, `--ngl 99 --fa on --fit off --n-cpu-moe 0 --parallel 1 --ctk f16 --ctv f16`.
- Model: Unsloth Qwen4-35B-A3B UD-IQ4_XS, the two GGUF shards listed in `MANIFEST.md`.
- Machine: 8 GiB NVIDIA CUDA GPU, 24,610,680 kB WSL-visible RAM, AMD Ryzen 7 3700X host CPU. Driver `610.88`.
- Prompt set: `PROMPTS.jsonl`, SHA-256 `f6adc4af85b5c248c0992e087fbbc704d0409e91eede869d01374e6b7541d560`.
- Every request used seed 42, temperature 0, top-k 1, stream false, and a 256-token output cap. Each valid cell has 3 runs for each of 4 frozen prompts (12 measured requests). A warmup request was not included in the table.
- MTP-on is exactly the earlier-run path: `--spec-type draft-mtp --spec-draft-n-max 2`.

## Baseline results

Prefill is the average tok/s of the first uncached request for each prompt in the cell. Decode is the median over all 12 requests. VRAM/RSS are peak sampled values from `monitor.csv`; server logs are authoritative for allocation details.

| Context | MTP | Prefill tok/s | Decode tok/s | Draft acceptance | Peak VRAM MiB | Peak server RSS KiB | Result |
|---:|:---:|---:|---:|---:|---:|---:|:---|
| 64K | off | 114.453 | 9.722 | — | 7,803 | 20,430,356 | measured |
| 64K | on, n-max 2 | 105.181 | 12.632 | 67.38% | 7,893 | 20,430,500 | measured |
| 128K | off | 109.623 | 8.920 | — | 7,817 | 20,430,364 | measured |
| 128K | on, n-max 2 | — | — | — | 7,843 | 20,430,400 | OOM before health; no timing |

The 128K/MTP-on failure is explicit: `cudaMalloc failed: out of memory` while allocating a 256 MiB CUDA buffer for the MTP KV cache; `failed to initialize the context: failed to allocate buffer for kv cache`. No smaller context was substituted.

Per-prompt median decode tok/s for the valid cells:

| Prompt | 64K off | 64K MTP-on | 128K off |
|:---|---:|---:|---:|
| coding-1 | 9.76 | 11.99 | 8.93 |
| coding-2 | 9.71 | 11.30 | 8.94 |
| hermes-tool-1 | 9.68 | 13.25 | 8.93 |
| hermes-tool-2 | 9.73 | 14.48 | 8.85 |

The earlier single-prompt artifact is not silently merged into this table: it used a different prompt and 32K context. The frozen prompt-set baseline is therefore the comparison point for later changes.

## Real tensor placement

The valid CUDA logs report `layer 0` through `layer 41` assigned to `CUDA0`, then `offloaded 42/42 layers to GPU`. This is the actual logical layer split for all three loaded cells; there is no CPU layer range in the frozen configuration. The logs also show non-layer tensors/buffers on host memory.

Representative allocation lines from the raw logs:

| Cell | CUDA0 model buffer | CPU-mapped model buffers | KV / recurrent buffers | Compute buffers |
|:---|---:|---:|---:|---:|
| 64K off | 18,655.56 MiB | 333.44 + 10,986.57 MiB | 1,280 + 320 + 63.09 MiB CUDA0 | 177.02 MiB CUDA0 + 37.07 MiB host |
| 64K MTP-on | 19,221.94 MiB | 333.44 + 10,986.57 MiB | target 1,280 + 320 + 63.09 MiB; draft 128 + 32 MiB CUDA0 | 177.02 / 173.57 MiB CUDA0 + ~37 MiB host |
| 128K off | 18,655.56 MiB | 333.44 + 10,986.57 MiB | 2,560 + 640 + 63.09 MiB CUDA0 | 299.20 MiB CUDA0 + 54.00 MiB host |

The apparent `CUDA0 model buffer` size is not the same as resident VRAM: the GGUF uses mapped/lazy/repacked storage. The sampler measured 7.8–7.9 GiB resident GPU memory, and the raw logs retain both views. This is why placement is reported from the loader and not inferred from `nvidia-smi` alone.

## Phase 1 routing profile

Frozen-loader metadata establishes 256 experts per MoE layer and 8 selected experts (`qwen4exp.expert_count=256`, `qwen4exp.expert_used_count=8`) across 40 repeating layers. The stock b13041 verbose log records tensor placement, graph construction, and expert tensor names, but does not emit the selected expert IDs per layer per token. Therefore the requested empirical values are intentionally marked unavailable rather than guessed:

| Metric | Status |
|:---|:---|
| Per-layer selected expert IDs per token | Not emitted by frozen b13041 |
| Top-4 / 8 / 16 / 32 hit coverage | Not computable from saved logs |
| Token-to-token selected-expert overlap | Not computable from saved logs |
| Hot-set VRAM at N = 4 / 8 / 16 / 32 | Not estimable without observed routing and tensor byte sizes by layer |
| Expected hot-set hit rate | Not available |

An attempt to obtain the exact `56354d960` source for diagnostic instrumentation was not used: the public remote did not expose that future commit, so no substitute-source or custom diagnostic binary was introduced into the baseline. The unsuccessful source lookup is recorded in this baseline report; source checkouts are excluded from this distribution.

## Raw evidence and credits

Each cell directory under `results/baseline/` contains the exact command, verbose server log, request responses/timings, monitor CSV, and summary. The first 64K attempt without the CUDA runtime path is preserved as `ctx65536-mtp0/`; it is a CPU-fallback failure and is excluded from the baseline table. Valid runs use `*-cuda/`.

Upstream credit: llama.cpp (b13041) for the inference engine and speculative-decoding path; Unsloth for the Qwen4-35B-A3B UD-IQ4_XS GGUF and grafted MTP metadata/head used by the earlier run.
