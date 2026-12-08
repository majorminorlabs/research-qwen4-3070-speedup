# Round 03 — WSL memory, fine placement, q8_0 KV, prefill, and routing trace

> Prepublication correction: this historical report is superseded by the recomputed headline statistics in `analysis/headline.json` and the root `CORRECTIONS.md`. In particular, tuned llama.cpp medians are 30.41 tok/s at 64K and 29.61 at 128K; Atomic verification pools are 31.30 and 29.35. Historical tables and rankings below have not been silently rewritten.

Date: 2026-12-07/08

Hardware: 8 GiB Ampere CUDA GPU, AMD Ryzen 7 3700X (8C/16T), 32 GB host RAM. Upstream credit: llama.cpp and Unsloth.

## Result summary

The WSL memory change was applied. WSL now reports 28,739,448 kB (`27 GiB`) visible RAM.

Best measured decode was 30.30 tok/s with q8_0 KV, 64K context, MTP n-max 2, k=10 expert layers on GPU, `-b 2048 -ub 2048`, and 8 threads. This is 2.86x the earlier 10.6 tok/s reference. The requested ~3x / ~32 tok/s target was not reached.

The best fine f16-KV placement result was 28.47 tok/s at 64K MTP, k=7. The best q8_0 result was 29.73 tok/s before the prefill batch sweep.

No cell exceeded the round-02 k=0 shared-memory threshold of 13.00 GiB. The largest round-03 shared usage was 2.10 GiB, so no round-03 cell is flagged as spilled by the stated rule.

## Frozen comparison

- llama.cpp b13041, commit `56354d960`
- Unsloth Qwen4-35B-A3B UD-IQ4_XS GGUF
- Prompt SHA-256: `f6adc4af85b5c248c0992e087fbbc704d0409e91eede869d01374e6b7541d560`
- Seed 42, temperature 0, top-k 1, 256-token cap, 4 prompts × 3 runs, warmup excluded
- f16 KV unless explicitly marked q8_0
- Contexts 64K and 128K only
- Baseline decode: 64K off 9.722, 64K MTP 12.632, 128K off 8.920, 128K MTP OOM
- Round-02 best decode: 64K off 21.816, 64K MTP 27.418, 128K off 20.079, 128K MTP 27.008

All round-03 cells contain the same harness outputs and retain `command.json`, `server.log`, `monitor.csv`, `windows-gpu-memory.jsonl`, `requests.jsonl`, and `summary.json`. `results/baseline/` and `results/round-02/` were not modified.

## Step 0 — WSL memory

The original file was copied to `diagnostics/wslconfig.original` before editing. The change was applied:

```diff
 [wsl2]
-memory=24GB
+memory=28GB
 dnsProxy=true
```

`wsl.exe --shutdown` was executed. After restart:

```text
MemTotal: 28739448 kB
free -h: total 27Gi, available 26Gi
```

Reference reruns with the round-02 best placements:

| Context | MTP | k | Prefill | Decode | Acceptance | Peak VRAM MiB | Shared GiB | Peak RSS KiB | Δ vs round-02 best |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64K | on | 8 | 44.82 | 26.639 | 71.60% | 7,889 | 0.26 | 22,107,944 | -0.779 |
| 128K | on | 4 | 37.67 | 25.286 | 75.46% | 7,947 | 0.86 | 22,157,124 | -1.722 |

Raw reference log: `reference.log`.

## Step 1 — fine k sweep

`k` is the number of final repeating layers with routed experts on CUDA0. All other routed expert tensors, including `blk.40`, are on CPU. Shared/dense tensors, attention, norms, router, output, and KV use the existing GPU placement. Shared-memory spill threshold: 13.00 GiB.

Prefill is the mean of the 12 requests; decode is the median of the 12 requests. Deltas are decode tok/s relative to the frozen baseline and round-02 best for the same context/MTP cell.

| Context | MTP | k | Prefill | Decode | Acc. | VRAM MiB | Shared GiB | RSS KiB | Δ base | Δ R2 | Spill |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 64K | off | 5 | 48.51 | 19.87 | — | 6477 | 0.15 | 21872828 | +10.15 | -1.95 | no |
| 64K | off | 6 | 46.96 | 20.29 | — | 6893 | 0.15 | 21873104 | +10.57 | -1.53 | no |
| 64K | off | 7 | 44.87 | 20.85 | — | 7309 | 0.15 | 21874788 | +11.13 | -0.97 | no |
| 64K | off | 8 | 52.12 | 21.49 | — | 7725 | 0.15 | 21874024 | +11.77 | -0.33 | no |
| 64K | off | 9 | 37.51 | 22.97 | — | 7845 | 0.44 | 21876016 | +13.25 | +1.15 | no |
| 64K | off | 10 | 29.96 | 18.48 | — | 7877 | 0.81 | 21875116 | +8.76 | -3.34 | no |
| 64K | on | 5 | 41.01 | 26.27 | 73.25% | 7015 | 0.25 | 22109880 | +13.64 | -1.15 | no |
| 64K | on | 6 | 43.30 | 26.52 | 71.99% | 7431 | 0.25 | 22112172 | +13.89 | -0.90 | no |
| 64K | on | 7 | 47.08 | 28.47 | 73.75% | 7847 | 0.25 | 22111604 | +15.84 | +1.05 | no |
| 64K | on | 8 | 43.21 | 28.46 | 71.60% | 7889 | 0.62 | 22111820 | +15.83 | +1.04 | no |
| 64K | on | 9 | 28.22 | 23.45 | 67.81% | 7925 | 0.99 | 22113092 | +10.82 | -3.97 | no |
| 64K | on | 10 | 28.52 | 22.33 | 67.62% | 7913 | 1.41 | 22116636 | +9.70 | -5.09 | no |
| 128K | off | 2 | 45.33 | 18.38 | — | 6943 | 0.17 | 21901652 | +9.46 | -1.70 | no |
| 128K | off | 3 | 43.82 | 18.84 | — | 7359 | 0.17 | 21902840 | +9.92 | -1.24 | no |
| 128K | off | 4 | 43.13 | 19.35 | — | 7775 | 0.17 | 21902900 | +10.43 | -0.73 | no |
| 128K | off | 5 | 36.82 | 19.68 | — | 7875 | 0.47 | 21903136 | +10.76 | -0.40 | no |
| 128K | off | 6 | 29.71 | 20.35 | — | 7877 | 0.88 | 21904244 | +11.43 | +0.27 | no |
| 128K | off | 7 | 30.10 | 17.92 | — | 7875 | 1.29 | 21902872 | +9.00 | -2.16 | no |
| 128K | on | 2 | 40.41 | 25.18 | 73.25% | 7691 | 0.29 | 22162032 | baseline OOM | -1.83 | no |
| 128K | on | 3 | 38.07 | 25.54 | 73.45% | 7915 | 0.47 | 22162308 | baseline OOM | -1.47 | no |
| 128K | on | 4 | 39.70 | 26.57 | 75.46% | 7947 | 0.85 | 22162524 | baseline OOM | -0.44 | no |
| 128K | on | 5 | 32.33 | 26.22 | 73.25% | 7919 | 1.28 | 22161468 | baseline OOM | -0.79 | no |
| 128K | on | 6 | 28.01 | 22.15 | 71.99% | 7951 | 1.66 | 22165272 | baseline OOM | -4.86 | no |
| 128K | on | 7 | 26.20 | 21.78 | 73.75% | 7919 | 2.10 | 22164912 | baseline OOM | -5.23 | no |

Fine-sweep winners: 64K off k=9; 64K MTP k=7; 128K off k=6; 128K MTP k=4.

### Thread checks on fine winners

| Cell | Threads | Prefill | Decode | Acc. | VRAM MiB | Shared GiB | RSS KiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 64K off, k=9 | 6 | 39.60 | 23.56 | — | 7845 | 0.45 | 21873208 |
| 64K off, k=9 | 7 | 39.07 | 22.78 | — | 7845 | 0.45 | 21871460 |
| 64K MTP, k=7 | 6 | 42.77 | 27.16 | 73.75% | 7847 | 0.26 | 22112060 |
| 64K MTP, k=7 | 7 | 39.24 | 27.13 | 73.75% | 7847 | 0.26 | 22110404 |
| 128K off, k=6 | 6 | 28.45 | 21.16 | — | 7877 | 0.89 | 21900388 |
| 128K off, k=6 | 7 | 29.17 | 20.18 | — | 7877 | 0.89 | 21898320 |
| 128K MTP, k=4 | 6 | 39.01 | 26.33 | 75.46% | 7947 | 0.86 | 22159972 |
| 128K MTP, k=4 | 7 | 39.55 | 26.03 | 75.46% | 7947 | 0.86 | 22158296 |

Six threads were best for both MTP-off cells, but 8 threads remained best or tied for the MTP cells.

## Step 2 — q8_0 KV

Main KV used `-ctk q8_0 --ctv q8_0`. MTP also used `-ctkd q8_0 --ctvd q8_0`. The sweep was run upward from each fine winner.

| Context | MTP | k | Prefill | Decode | Acc. | VRAM MiB | Shared GiB | RSS KiB | Δ base | Δ R2 | Spill |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 64K | off | 9 | 49.20 | 22.09 | — | 7505 | 0.16 | 21855628 | +12.37 | +0.27 | no |
| 64K | off | 10 | 51.70 | 22.55 | — | 7861 | 0.21 | 21858652 | +12.83 | +0.73 | no |
| 64K | off | 11 | 30.22 | 21.72 | — | 7849 | 0.63 | 21859680 | +12.00 | -0.10 | no |
| 64K | on | 7 | 43.20 | 28.44 | 78.07% | 7199 | 0.26 | 22093112 | +15.81 | +1.02 | no |
| 64K | on | 8 | 44.05 | 29.37 | 78.23% | 7617 | 0.26 | 22093852 | +16.74 | +1.95 | no |
| 64K | on | 9 | 41.87 | 29.32 | 78.07% | 7903 | 0.39 | 22093416 | +16.69 | +1.90 | no |
| 64K | on | 10 | 44.19 | 29.73 | 75.30% | 7885 | 0.81 | 22094372 | +17.10 | +2.31 | no |
| 64K | on | 11 | 29.69 | 23.94 | 74.50% | 7875 | 1.23 | 22095324 | +11.31 | -3.48 | no |
| 128K | off | 6 | 46.99 | 20.22 | — | 7381 | 0.17 | 21884924 | +11.30 | +0.14 | no |
| 128K | off | 7 | 50.61 | 20.93 | — | 7797 | 0.17 | 21884944 | +12.01 | +0.85 | no |
| 128K | off | 8 | 48.03 | 21.36 | — | 7923 | 0.46 | 21887816 | +12.44 | +1.28 | no |
| 128K | off | 9 | 29.00 | 21.04 | — | 7891 | 0.89 | 21885580 | +12.12 | +0.96 | no |
| 128K | on | 4 | 37.61 | 27.07 | 79.13% | 7411 | 0.29 | 22144784 | baseline OOM | +0.06 | no |
| 128K | on | 5 | 40.82 | 27.08 | 78.07% | 7827 | 0.29 | 22145228 | baseline OOM | +0.07 | no |
| 128K | on | 6 | 41.70 | 27.48 | 79.13% | 7923 | 0.61 | 22145304 | baseline OOM | +0.47 | no |
| 128K | on | 7 | 41.65 | 28.88 | 78.07% | 7959 | 0.98 | 22145528 | baseline OOM | +1.87 | no |
| 128K | on | 8 | 44.51 | 29.09 | 78.23% | 7935 | 1.41 | 22145872 | baseline OOM | +2.08 | no |

The q8_0 best cells are 64K off k=10, 64K MTP k=10, 128K off k=8, and 128K MTP k=8. No q8_0 cell crossed the 13.00 GiB spill threshold.

### q8_0 quality guard

Paired f16/q8 cells used the same prompts, seed, placement, context, MTP setting, and 12 requests per cell:

| Pair | User-visible semantic exact match |
|---|---:|
| 64K off, k=9 | 12/12 = 100% |
| 64K MTP, k=7 | 12/12 = 100% |
| 128K off, k=6 | 12/12 = 100% |
| 128K MTP, k=4 | 12/12 = 100% |

The comparison ignores nondeterministic tool-call IDs and compares assistant content plus tool name/arguments. Raw full-message JSON equality was 0/12 in each pair because reasoning text and tool-call IDs varied; this was not visible answer/tool behavior. No visible breakage was observed, so q8_0 passes the quality guard for this frozen set.

## Step 3 — prefill recovery

The overall best decode configuration was q8_0, 64K, MTP, k=10, 8 threads. The batch sweep used `-b N -ub N`. Operation offload was left enabled by default; `--no-op-offload` was not passed. The log confirms 42/42 layers offloaded.

| `-b` | `-ub` | Prefill | Decode | Acc. | VRAM MiB | Shared GiB | RSS KiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 512 | 44.96 | 29.46 | 75.30% | 7901 | 0.71 | 22042544 |
| 1024 | 1024 | 47.57 | 30.12 | 75.30% | 7949 | 1.11 | 22133116 |
| 2048 | 2048 | 47.53 | 30.30 | 75.30% | 7895 | 2.08 | 22313404 |

`-b 2048 -ub 2048` is the best measured prefill/decode setting. It did not force fewer expert layers and remained below the spill threshold.

## Best command lines

Exact argv arrays are in each winning cell’s `command.json`. The common command shape is:

```text
llama-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -ngl 99 -fa on -c CONTEXT -ctk KV_K -ctv KV_V --parallel 1 --fit off --n-cpu-moe 0 -t THREADS -tb THREADS -ot EXPERT_SPLIT [--spec-type draft-mtp --spec-draft-n-max 2 -otd EXPERT_SPLIT -ctkd q8_0 -ctvd q8_0] [-b B -ub UB]
```

Best placement per f16 cell: 64K off k=9, 64K MTP k=7, 128K off k=6, 128K MTP k=4.

Best q8_0 cell commands: 64K off k=10, 64K MTP k=10, 128K off k=8, 128K MTP k=8. Overall best command adds `-ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 -b 2048 -ub 2048` to the 64K MTP k=10 command.

## Step 4 — routing trace

nearby public trace source: `diagnostic-src-r3`, commit `aa16847d7c49c1094d076dc8e1cdd2413b485a98`.

This checkout contains `examples/eval-callback/eval-callback.cpp`, but the separate build could not be produced because the WSL environment has no Linux `cmake` executable. The available `cmake.exe` is Windows-hosted and was not substituted for a Linux/CUDA build.

Result: no trace binary, generated-token validity check, expert-ID dump, per-layer top-N coverage, overlap table, hot-set byte estimate, or cache-vs-layer conclusion is valid this round. No approximate routing trace was synthesized.

Evidence: `diagnostics/routing-trace-status.txt`.

## Recommendation

Keep q8_0 KV: the frozen quality guard passed at 100% semantic visible match, it removed the 128K MTP baseline OOM, and it improved the best decode to 30.30 tok/s with batch 2048. Keep the explicit expert split and 8 threads for MTP; use 6 threads for the measured MTP-off winners if that mode matters.

No custom hot-expert cache was built in this round because the empirical routing trace remained unavailable. Round 04 evaluates an existing upstream backend with its own expert placement.
