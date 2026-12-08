# Round 02 — spillover, routing-trace check, and explicit expert placement

> Prepublication correction: this historical report is superseded by the recomputed headline statistics in `analysis/headline.json` and the root `CORRECTIONS.md`. In particular, tuned llama.cpp medians are 30.41 tok/s at 64K and 29.61 at 128K; Atomic verification pools are 31.30 and 29.35. Historical tables and rankings below have not been silently rewritten.

Date: 2026-12-07/08

Hardware is identified by specifications only: 8 GiB Ampere CUDA GPU, AMD Ryzen 7 3700X (8C/16T), 32 GB host RAM with WSL currently capped at 24 GB. The study used llama.cpp b13041 (`56354d960`) and the Unsloth Qwen4-35B-A3B UD-IQ4_XS GGUF. Upstream credit: llama.cpp and Unsloth.

## Executive result

The spillover hypothesis is confirmed. The 64K MTP-off diagnostic run reached 7.68 GiB dedicated adapter usage, 13.00 GiB shared adapter usage, and 20.81 GiB total committed Windows GPU adapter memory while `nvidia-smi` reported 7,833 MiB FB usage. The model therefore exceeded physical VRAM and was using Windows shared system memory.

Explicit expert placement materially improved decode speed without the `--fit` placement. Best default-thread sweep results were 21.578 tok/s at 64K MTP-off, 27.418 tok/s at 64K MTP-on, 19.432 tok/s at 128K MTP-off, and 25.614 tok/s at 128K MTP-on. The matching frozen-baseline decode values were 9.722, 12.632, 8.920, and OOM respectively.

The best explicit thread-count checks used 8 threads. They measured 21.816 tok/s at 64K MTP-off, 20.079 tok/s at 128K MTP-off, and 27.008 tok/s at 128K MTP-on. Sixteen threads were consistently slower. For 64K MTP-on, the default-thread sweep result remained the fastest measured value at 27.418 tok/s.

## Frozen comparison point

- Prompt file: [`PROMPTS.jsonl`](../../PROMPTS.jsonl)
- Prompt SHA-256: `f6adc4af85b5c248c0992e087fbbc704d0409e91eede869d01374e6b7541d560`
- Seed 42, temperature 0, top-k 1, 256-token cap, 4 prompts × 3 runs, warmup excluded
- f16 KV; contexts 64K and 128K only
- Matching baseline decode: 64K MTP-off 9.722 tok/s; 64K MTP n-max 2 12.632 tok/s with 67.38% acceptance; 128K MTP-off 8.920 tok/s; 128K MTP-on OOM
- Baseline files under `results/baseline/` were not modified.

## Step 1 — spillover diagnostic

The NVIDIA Control Panel was not installed or discoverable in this environment. Consequently, the exact “CUDA - Sysmem Fallback Policy” setting could not be read and was not guessed or changed. The full environment-discovery inventory is excluded from this distribution. No diagnostic policy change or reboot was attempted.

The raw Windows adapter-memory samples are in [`windows-gpu-memory.jsonl`](cells/spillover-64k-mtp0/windows-gpu-memory.jsonl). Across 76 samples for the physical adapter counter:

| Quantity | Maximum |
|---|---:|
| Dedicated usage | 8,244,928,512 bytes = 7.68 GiB |
| Shared usage | 13,954,322,432 bytes = 13.00 GiB |
| Total committed | 22,348,910,592 bytes = 20.81 GiB |
| `nvidia-smi` FB usage | 7,833 MiB |
| Server peak RSS | 20,430,124 KiB |

Historical PCIe negotiation record (full system inventory excluded): current Gen 4, current width 16x; maximum Gen 4 / 16x.

The baseline loader log reports a 18,655.56 MiB CUDA0 model buffer and 42/42 layers nominally offloaded. That allocation description is not equivalent to physical residency: the Windows counters show the overflow in shared system memory. The spillover finding is therefore **confirmed**.

## Step 2 — routing trace

Unavailable this round. The exact b13041 source tree was not found. The binary was located, but searches of the WSL home tree, `/workspace`, `/workspace`, workspace metadata, and build/log references did not locate commit `56354d960`. A separate current public llama.cpp checkout was kept only for inspection; fetching `origin 56354d960` failed with “couldn't find remote ref 56354d960”. No substitute commit was used and no routing trace was synthesized.

The full source-search transcript is excluded from this distribution. Therefore there is no valid per-layer expert-ID dump, top-N coverage table, overlap table, or GGUF-sized hot-set estimate in this report.

## Step 3 — lever 1: explicit `-ot` expert placement

`k` is the number of final repeating layers whose routed expert tensors were placed on CUDA0. All other routed expert tensors, including `blk.40`, were placed on CPU. Attention, shared/dense tensors, norms, router, output, and KV remained on the GPU through the existing `-ngl 99` placement. Each row is a separate 4-prompt × 3-run cell. Prefill is the mean over the 12 measured requests; decode is the median over the 12 measured requests. “Shared GPU memory” was sampled for the dedicated spillover diagnostic only; the placement sweep has `n/s` in that column and retains its raw `nvidia-smi`/RSS samples.

| Context | MTP | GPU expert layers (`k`) | Prefill tok/s | Decode median tok/s | Acceptance | Peak VRAM MiB | Peak RSS KiB | Shared GPU memory | Δ decode vs baseline |
|---:|:---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| 64K | off | 0 | 22.877 | 17.297 | — | 4,397 | 21,871,456 | n/s | +7.575 |
| 64K | off | 4 | 48.204 | 19.581 | — | 6,061 | 21,872,680 | n/s | +9.859 |
| 64K | off | 8 | 53.906 | 21.578 | — | 7,725 | 21,873,372 | n/s | +11.856 |
| 64K | off | 12 | 31.752 | 19.059 | — | 7,877 | 21,873,748 | n/s | +9.337 |
| 64K | off | 16 | 30.947 | 17.458 | — | 7,877 | 21,875,916 | n/s | +7.736 |
| 64K | on | 0 | 33.009 | 22.084 | 72.96% | 4,933 | 22,110,096 | n/s | +9.452 |
| 64K | on | 4 | 46.647 | 26.532 | 75.46% | 6,599 | 22,109,984 | n/s | +13.900 |
| 64K | on | 8 | 46.479 | 27.418 | 71.60% | 7,889 | 22,111,712 | n/s | +14.786 |
| 64K | on | 12 | 29.801 | 22.058 | 68.07% | 7,913 | 22,112,780 | n/s | +9.426 |
| 64K | on | 16 | 29.343 | 20.505 | 70.98% | 7,915 | 22,108,988 | n/s | +7.873 |
| 128K | off | 0 | 43.718 | 17.702 | — | 6,111 | 21,896,776 | n/s | +8.782 |
| 128K | off | 4 | 48.313 | 19.432 | — | 7,775 | 21,899,596 | n/s | +10.512 |
| 128K | off | 8 | 29.328 | 17.811 | — | 7,877 | 21,900,080 | n/s | +8.891 |
| 128K | off | 12 | 30.092 | 19.017 | — | 7,877 | 21,900,656 | n/s | +10.097 |
| 128K | off | 16 | 30.853 | 17.026 | — | 7,877 | 21,902,480 | n/s | +8.106 |
| 128K | on | 0 | 35.346 | 19.939 | 72.96% | 6,857 | 22,160,676 | n/s | baseline OOM |
| 128K | on | 4 | 43.415 | 25.614 | 75.46% | 7,947 | 22,159,024 | n/s | baseline OOM |
| 128K | on | 8 | 26.222 | 21.382 | 71.60% | 7,951 | 22,159,276 | n/s | baseline OOM |
| 128K | on | 12 | 29.137 | 21.935 | 68.07% | 7,951 | 22,158,460 | n/s | baseline OOM |
| 128K | on | 16 | 26.337 | 19.513 | 70.98% | 7,923 | 22,118,380 | n/s | baseline OOM |

No new OOM occurred in the explicit-placement sweep. The best sweep split is `k=8` at 64K and `k=4` at 128K. The final sweep raw log is [`sweep.log`](sweep.log); each cell retains `command.json`, `server.log`, `monitor.csv`, `requests.jsonl`, and `summary.json`.

### Explicit thread checks

These use the per-context best split: `k=8` at 64K and `k=4` at 128K.

| Cell | Prefill tok/s | Decode median tok/s | Acceptance | Peak VRAM MiB | Peak RSS KiB |
|---|---:|---:|---:|---:|---:|
| 64K off, 8 threads | 51.137 | 21.816 | — | 7,725 | 21,869,700 |
| 64K off, 16 threads | 49.127 | 16.631 | — | 7,725 | 21,872,684 |
| 64K MTP, 8 threads | 46.894 | 27.033 | 71.60% | 7,889 | 22,109,556 |
| 64K MTP, 16 threads | 46.203 | 22.434 | 71.60% | 7,889 | 22,114,308 |
| 128K off, 8 threads | 51.714 | 20.079 | — | 7,775 | 21,898,544 |
| 128K off, 16 threads | 47.601 | 15.121 | — | 7,775 | 21,900,972 |
| 128K MTP, 8 threads | 43.301 | 27.008 | 75.46% | 7,947 | 22,159,544 |
| 128K MTP, 16 threads | 38.581 | 21.057 | 75.46% | 7,947 | 22,164,976 |

Eight threads are preferred. Sixteen threads reduced decode throughput in every tested cell.

## Best command lines

The exact commands are preserved in the corresponding `command.json` files. The placement pattern is:

- 64K best: `-ot 'blk.0.ffn_.*_exps=CPU,...,blk.31.ffn_.*_exps=CPU,blk.40.ffn_.*_exps=CPU,blk.32.ffn_.*_exps=CUDA0,...,blk.39.ffn_.*_exps=CUDA0'`
- 128K best: `-ot 'blk.0.ffn_.*_exps=CPU,...,blk.35.ffn_.*_exps=CPU,blk.40.ffn_.*_exps=CPU,blk.36.ffn_.*_exps=CUDA0,...,blk.39.ffn_.*_exps=CUDA0'`
- MTP repeats the same placement through `-otd`.
- Keep `--fit off --n-cpu-moe 0`, f16 KV, and the remaining frozen harness flags unchanged.

Representative 64K MTP command shape:

```text
llama-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -ngl 99 -fa on -c 65536 -ctk f16 -ctv f16 --parallel 1 --fit off --n-cpu-moe 0 -t 8 -tb 8 -ot <64K-pattern> --spec-type draft-mtp --spec-draft-n-max 2 -otd <64K-pattern>
```

## Step 4 — WSL memory cap

Current `%USERPROFILE%\\.wslconfig` is:

```ini
[wsl2]
memory=24GB
dnsProxy=true
```

Proposed change, not applied:

```diff
 [wsl2]
-memory=24GB
+memory=28GB
 dnsProxy=true
```

No WSL restart was performed in round 02. Round 03 applies and measures the 28 GB cap.

