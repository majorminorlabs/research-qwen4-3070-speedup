# Round 05 — Atomic round-04 verification

> Prepublication correction: this historical report is superseded by the recomputed headline statistics in `analysis/headline.json` and the root `CORRECTIONS.md`. In particular, tuned llama.cpp medians are 30.41 tok/s at 64K and 29.61 at 128K; Atomic verification pools are 31.30 and 29.35. Historical tables and rankings below have not been silently rewritten.

Date: 2026-12-08

Hardware: 8 GiB Ampere CUDA GPU, AMD Ryzen 7 3700X (8C/16T), 32 GB host RAM, WSL2 with the 28 GB cap. Earlier result folders were not modified.

## Result first

Atomic remains the fastest measured backend on this card, but the original 128K headline does not survive a controlled alternating rerun. The stable verification result is:

- 64K, hot experts, embedded MTP window 2: pooled alternating median **31.30 tok/s**, versus round-03’s best 30.30 tok/s (**+1.00 tok/s, +3.3%**).
- 128K, hot experts, embedded MTP window 2: pooled alternating median **29.35 tok/s**, versus round-03’s best 29.09 tok/s (**+0.26 tok/s, +0.9%**).
- The original round-04 one-off medians, 32.85 at 64K and 34.65 at 128K, remain recorded, but the 128K value is not a reliable context advantage.

The recommended writeup line is the original Atomic hot-expert setup at 64K:

```text
strata-poly --serve --model /opt/qwen4/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --max-context 65536 --kv fp16 --lookup 0 --ple-io mmap --conversation-cache-mib 0 --window 2 --threads 8 --vram-reserve-mib 512 --qwen4-mtp
```

This is still a meaningful result, but it should be described as a modest, repeatable gain over the tuned llama.cpp arm, not as a guaranteed 3x gain over that arm or as proof that 128K is faster than 64K.

## Frozen comparison and provenance

- Prompt file: `PROMPTS.jsonl`
- Prompt SHA-256: `f6adc4af85b5c248c0992e087fbbc704d0409e91eede869d01374e6b7541d560`
- Seed 42, temperature 0, top-k 1, 256-token cap, four prompts × three measured runs, warmup excluded
- Contexts: 64K and 128K only
- Weights: exact Unsloth Qwen4-35B-A3B `UD-IQ4_XS` GGUF used in round 04
- Atomic KV: `fp16`; Atomic 0.1.66 rejects `q8_0` for this `qwen4exp` model family
- WSL visible-memory setting: 28 GB, carried forward from round 03
- Frozen llama.cpp b13041 commit: `56354d960`
- Frozen decode references: 64K OFF 9.722, 64K MTP 12.632, 128K OFF 8.920, 128K MTP OOM
- Round-03 best decode references: 64K MTP q8_0 30.30, 128K MTP q8_0 29.09

Atomic provenance is unchanged from round 04: `atomic-engine` tag `atomic-v0.1.66-r2`, commit `d4e2ec90f87d777a64dcc22fd2f2c6f2330edfb8`, MIT license, package SHA-256 `6A339C398A09332236AD0F78819C1D4D267306173EBFBC0FDDAC795AAB629ACA`, and `strata-poly` binary SHA-256 `A123D21AFAC8288DA93C607C09BBA648287982B7C4AEF7332BF66A17E82D5ED7`. The local Python server supplied the OpenAI-compatible endpoint. 

## Q1 — Why did round 04 show 128K faster than 64K?

### What round 04 did and did not answer

Round 04 did not isolate context. Its headline cells used different MTP windows: `hot-mtp2-64k-f16` at 64K and `hot-mtp3-128k-f16` at 128K. The raw logs also show different resident hot-set sizes after the pressure guard: 2,281 experts / 3.62 GiB at 64K versus 2,359 experts / 3.75 GiB at 128K. Both cells used reserve 512 MiB, eight CPU threads, the same weights, prompt hash, seed, warmup, and prompt order, but the MTP window and exact cache population were not identical. Therefore the old 32.85 versus 34.65 comparison was confounded.

Evidence: `results/round-04-atomic/cells/hot-mtp2-64k-f16/command.json`, `engine.log`, `server.log`, `requests.jsonl`; and the corresponding files under `hot-mtp3-128k-f16`.

### Round-04 per-run decode values

These are the exact `predicted_per_second` values from the round-04 request logs, in frozen prompt order.

| Context/cell | coding-1 | coding-2 | hermes-tool-1 | hermes-tool-2 | Median | Min | Max | Spread |
|---|---|---|---|---|---:|---:|---:|---:|
| 64K MTP2 | 25.4, 31.7, 29.9 | 33.2, 34.2, 34.9 | 29.1, 33.0, 36.9 | 31.1, 32.7, 34.4 | 32.85 | 25.4 | 36.9 | 11.5 |
| 128K MTP3 | 21.9, 25.3, 30.2 | 34.0, 36.9, 39.3 | 27.0, 37.0, 35.3 | 33.4, 36.6, 36.3 | 34.65 | 21.9 | 39.3 | 17.4 |

The 128K cell had the larger spread and its advantage was concentrated in some later runs; this is consistent with run-to-run/cache-state variance, not proof of a context benefit.

### Required alternating rerun

The verification order was fresh server start, 64K, 128K, 64K, 128K. Every cell used MTP window 2, f16 KV, eight threads, reserve 512 MiB, the same warmup request, the same prompt order, and the same 4 × 3 measured requests. Each process started with an empty runtime cache and then performed the same warmup before measurements. The engine logs show the same profile-driven placement by context on both repetitions:

- 64K: 2,308 initially resident; 2,281 retained after pressure guard; 3.62 GiB expert VRAM; 13.8 GiB pinned cold experts.
- 128K: 2,378 initially resident; 2,359 retained after pressure guard; 3.75 GiB expert VRAM; 13.6 GiB pinned cold experts.

Raw evidence: `cells/alt-01-64k-mtp2/`, `alt-02-128k-mtp2/`, `alt-03-64k-mtp2/`, and `alt-04-128k-mtp2/`, especially each `command.json`, `engine.log`, `server.log`, and `requests.jsonl`.

| Alternating context pool | Runs | Median | Min | Max | Spread | Mean |
|---|---:|---:|---:|---:|---:|---:|
| 64K: alt-01 + alt-03 | 24 | 31.30 | 14.0 | 40.6 | 26.6 | 30.20 |
| 128K: alt-02 + alt-04 | 24 | 29.35 | 11.9 | 40.2 | 28.3 | 28.19 |

The alternating result does not support “128K is faster.” The most likely explanation for round 04’s headline is the unequal MTP window plus ordinary cache/run variance. The 128K load also took much longer in the second alternating cell (239.1 seconds), but that is startup cost and was excluded from decode timing.

## Q2 — Output parity

Round 04 did not perform the requested paired comparison against the round-03 best cell at both contexts; it only recorded an approximate comparison against the frozen llama.cpp 64K OFF responses. Round 05 therefore compared the round-04 best Atomic cells directly:

- 64K: `round-04-atomic/cells/hot-mtp2-64k-f16/requests.jsonl` versus round-03 `prefill-q8-k10-ctx65536-mtp1-b2048-ub2048/requests.jsonl`.
- 128K: `round-04-atomic/cells/hot-mtp3-128k-f16/requests.jsonl` versus round-03 `q8-k8-ctx131072-mtp1/requests.jsonl`.

The weights are the same GGUF. The prompt rendering is not byte-identical across engines: Atomic uses its own server/template path and its rendered prompt token counts differ from llama.cpp. The comparison therefore checks visible assistant content and tool name/arguments, ignoring reasoning text and nondeterministic tool-call IDs, as in round 03.

| Context | Semantic visible/tool exact match | Raw `message.content` field match | First raw mismatch |
|---|---:|---:|---|
| 64K | 12/12 | 6/12 | `hermes-tool-1`, run 1: Atomic uses `content: null`; llama.cpp uses `content: ""`; tool name `get_repo_status` and `{}` arguments are identical |
| 128K | 12/12 | 6/12 | `hermes-tool-1`, run 1: same null-versus-empty representation |

There was no visible answer, code, or tool-call breakage in the semantic comparison. The six raw mismatches per context are a harmless JSON representation difference, not a visible token or quality failure. Atomic used f16 KV in these cells. This is unlike round 03’s best cells, which used q8_0 KV for main and draft KV (`-ctk/-ctv/-ctkd/-ctvd q8_0`). Atomic’s q8_0 attempt remains unsupported for `qwen4exp` and was not rerun.

## Q3 — Prefill

Round 04 already recorded prefill for every measured Atomic cell. Prefill is the mean of the 12 measured requests.

| Context | Atomic cell | Prefill tok/s | Decode tok/s |
|---|---|---:|---:|
| 64K | OFF, no GPU experts | 16.73 | 15.50 |
| 64K | Hot experts, default threads | 67.94 | 27.80 |
| 64K | Hot experts, 8 threads | 50.63 | 25.25 |
| 64K | Hot experts + MTP2 | 70.85 | 32.85 |
| 64K | Hot experts + MTP3 | 56.54 | 29.15 |
| 128K | OFF, no GPU experts | 15.71 | 14.85 |
| 128K | Hot experts, 8 threads | 54.01 | 24.90 |
| 128K | Hot experts + MTP2 | 48.37 | 31.85 |
| 128K | Hot experts + MTP3 | 53.18 | 34.65 |

Reference prefill was about 114 tok/s for the frozen 64K baseline and about 47 tok/s for round 03’s best 64K q8_0 batch-tuned cell. Atomic’s best one-off 64K prefill is below the frozen baseline but above the round-03 best; 128K Atomic prefill is in the same general range as round 03.

The requested small Atomic prompt-batch sweep was run on 64K MTP2, f16, eight threads, reserve 512 MiB:

| Cell | Prompt batch | Prefill tok/s | Decode median | Acceptance | Dedicated MiB | Shared GiB | Process-tree RSS KiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| `prefill-64k-mtp2-b512` | 512 | 70.01 | 30.65 | 94.09% | 6,969 | 14.51 | 17,079,164 |
| `prefill-64k-mtp2-b2048` | 2,048 | 36.45 | 31.95 | 92.34% | 6,961 | 14.15 | 16,476,028 |

The batch setting is not a safe prefill recovery lever here. At 2048 the engine reported no pinned copy of the experts outside VRAM and retained only 1,612 experts / 2.56 GiB after the pressure guard; prefill fell sharply. Batch 512 recovered roughly 70 tok/s, but its decode median was below the original one-off 32.85 result and its shared-memory counter rose. The default/automatic path remains the recommended decode setting.

## Q4 — Memory cost and hot-set tradeoff

The best round-04 cells used intentional host-tier backing for cold experts. This is not silent driver fallback of the whole model: the engine explicitly pins the cold experts and keeps the selected hot experts in VRAM.

| Best cell | Pinned cold experts | Peak dedicated VRAM | Peak shared GPU memory | Process-tree RSS |
|---|---:|---:|---:|---:|
| 64K MTP2 | 13.8 GiB (8,578 experts before pressure guard) | 6,974 MiB | 14.20 GiB | 16,802,460 KiB in round-04 recheck; 16,734,528 KiB in round-05 alt-01 |
| 128K MTP3 | 13.6 GiB (8,422 experts before pressure guard) | 6,965 MiB | 13.62 GiB | 16,468,468 KiB in round-04 recheck; 16,376,188 KiB in round-05 alt-02 |

The shared-memory values exceed the round-02 13.00 GiB diagnostic threshold and are therefore flagged as spilled under the study rule. In Atomic’s design this is the expected pinned host tier for cold experts, not an accidental allocation discovered after the fact.

### Decode versus pinned-host-memory curve

These are fresh 64K MTP2 runs with the same harness and eight threads. The round-05 reserve value is the engine’s VRAM reserve, so a larger reserve leaves a smaller hot set and more cold experts in pinned host memory.

| Reserve | Pinned cold experts | Pinned host memory | Retained hot experts | Expert VRAM | Decode median | Dedicated MiB | Shared GiB | RSS KiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 MiB | 8,635 | 13.9 GiB | 2,359 | 3.75 GiB | 32.60 | 7,208 | 14.30 | 16,774,936 |
| 512 MiB | 8,578 | 13.8 GiB | 2,281 | 3.62 GiB | 32.10 | 6,969 | 14.20 | 16,734,528 |
| 1,024 MiB | 8,893 | 14.3 GiB | 1,966 | 3.12 GiB | 33.00 | 6,440 | 14.70 | 17,128,716 |

There is no monotonic speed curve in these three 12-request samples; the differences are within the observed run variance. Reserve 512 MiB is the safer balanced setting. The 256 MiB cell gives the largest hot set but leaves only about 272 MiB reserve after placement. The 1,024 MiB cell has less GPU residency and more host backing, despite its slightly higher sample median.

## Cell summary and deltas

The verification cells below use the same columns as earlier rounds. Deltas are decode tok/s relative to the matching round-03 best: 30.30 at 64K MTP and 29.09 at 128K MTP. The frozen 128K MTP baseline was OOM, so no numeric baseline delta exists there.

| Cell | Prefill | Decode median | Acceptance | Dedicated MiB | Shared GiB | RSS KiB | Δ round 03 |
|---|---:|---:|---:|---:|---:|---:|---:|
| alt-01 64K MTP2 | 58.00 | 32.10 | 91.96% | 6,969 | 14.20 | 16,734,528 | +1.80 |
| alt-02 128K MTP2 | 46.32 | 29.80 | 90.20% | 6,961 | 13.94 | 16,376,188 | +0.71 |
| alt-03 64K MTP2 | 64.60 | 31.10 | 91.51% | 6,952 | 14.19 | 16,771,920 | +0.80 |
| alt-04 128K MTP2 | 35.62 | 28.45 | 90.92% | 6,952 | 13.94 | 16,378,864 | -0.64 |
| batch 512, 64K MTP2 | 70.01 | 30.65 | 94.09% | 6,969 | 14.51 | 17,079,164 | +0.35 |
| batch 2048, 64K MTP2 | 36.45 | 31.95 | 92.34% | 6,961 | 14.15 | 16,476,028 | +1.65 |
| reserve 256, 64K MTP2 | 67.23 | 32.60 | 93.20% | 7,208 | 14.30 | 16,774,936 | +2.30 |
| reserve 1,024, 64K MTP2 | 65.33 | 33.00 | 90.15% | 6,440 | 14.70 | 17,128,716 | +2.70 |

For the original round-04 one-off headline cells, 32.85 at 64K was +2.55 tok/s / +8.4% over round 03, and 34.65 at 128K was +5.56 tok/s / +19.1%. The alternating rerun is the more appropriate estimate for a writeup.

## Final verdict

Atomic is still the new best measured backend on this card, but the defensible like-for-like gain is small: approximately **+3.3% at 64K** and **+0.9% at 128K** in the alternating verification pools versus round 03’s q8_0-KV llama.cpp winners. The old 128K-faster-than-64K claim does not hold under equal MTP settings and alternating fresh starts. Atomic’s result also uses f16 KV and a deliberate 13.6–13.9 GiB pinned host expert tier, while round 03 used q8_0 KV and no large pinned expert tier, so the comparison should be labeled backend/placement-focused rather than a pure single-lever comparison.

No custom cache or prefetch work was added. The recommendation is to keep Atomic as the credited experimental backend for the writeup, use the 64K MTP2 command above, and describe the gain conservatively. Credit [Atomic Chat / AtomicBot-ai atomic-engine](https://github.com/AtomicBot-ai/atomic-engine), [llama.cpp](https://github.com/ggml-org/llama.cpp), and [Unsloth](https://github.com/unslothai/unsloth).
