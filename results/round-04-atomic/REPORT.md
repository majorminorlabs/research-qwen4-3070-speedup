# Round 04 — Atomic Chat comparison arm

> Prepublication correction: this historical report is superseded by the recomputed headline statistics in `analysis/headline.json` and the root `CORRECTIONS.md`. In particular, tuned llama.cpp medians are 30.41 tok/s at 64K and 29.61 at 128K; Atomic verification pools are 31.30 and 29.35. Historical tables and rankings below have not been silently rewritten.

Date: 2026-12-08. This round used the 8 GiB Ampere CUDA GPU, AMD Ryzen 7 3700X (8C/16T), 32 GB host RAM, and WSL2 with the 28 GB memory cap. Earlier result folders were not modified.

## Result first

Atomic’s hot-expert placement works on the exact Unsloth `UD-IQ4_XS` GGUF. With the same frozen prompts, 8 CPU threads, f16 KV, and embedded MTP, the best measured cells were:

- 64K, MTP window 2: **32.85 tok/s**, 3.38x the frozen 9.722 tok/s baseline and 1.08x the round-03 best 30.30 tok/s.
- 128K, MTP window 3: **34.65 tok/s**, 3.27x the earlier 10.6 tok/s reference and 1.19x the round-03 best 29.09 tok/s.

The headline “3x” is therefore reproduced relative to the old llama.cpp baseline, but not relative to Atomic’s own OFF cell: the hot-expert + MTP cells were 2.12x (64K window 2) and 2.33x (128K window 3) over Atomic OFF. Hot experts without MTP were 1.63x over Atomic OFF at 64K. The q8_0 KV lever is not available for this exact `qwen4exp` model in this release.

## Frozen comparison

- Prompt file: `PROMPTS.jsonl`
- Prompt SHA-256: `f6adc4af85b5c248c0992e087fbbc704d0409e91eede869d01374e6b7541d560`
- Seed 42, temperature 0, top-k 1, 256-token cap, four prompts × three measured runs, warmup excluded
- Contexts: 64K and 128K only
- Model: Unsloth Qwen4-35B-A3B UD-IQ4_XS GGUF, unchanged
- KV: f16 for all measured Atomic cells
- Frozen llama.cpp comparison: b13041, commit `56354d960`
- Frozen decode references: 64K OFF 9.722, 64K MTP n-max 2 12.632, 128K OFF 8.920, 128K MTP OOM
- Round-02 best decode references: 21.816, 27.418, 20.079, 27.008 tok/s for 64K OFF, 64K MTP, 128K OFF, 128K MTP
- Round-03 best decode references: 22.55, 29.73, 21.36, 29.09 tok/s for the corresponding q8_0-KV cells

Atomic’s HTTP harness used the engine’s local Python server at `127.0.0.1:<port>/v1/chat/completions`, which drives the native `strata-poly --serve` process. Every successful cell has its own command, server log, engine log, request/response log, GPU monitor, Windows GPU-memory samples, and summary JSON.

## Engine provenance and setup

Atomic Chat’s application repository is [Atomic-Chat](https://github.com/AtomicBot-ai/Atomic-Chat). The inference backend used here is the separately published [atomic-engine](https://github.com/AtomicBot-ai/atomic-engine), whose Qwen4 backend is `strata-poly` / PolyStrata.

| Item | Recorded value |
|---|---|
| Release | `atomic-v0.1.66-r2` |
| Exact source commit | `d4e2ec90f87d777a64dcc22fd2f2c6f2330edfb8` |
| Engine license | MIT, from the checked-out `LICENSE` |
| Linux package | `atomic-engine-0.1.66-linux-x86_64-cuda13.tar.gz` |
| Package SHA-256 | `6A339C398A09332236AD0F78819C1D4D267306173EBFBC0FDDAC795AAB629ACA` |
| `strata-poly` SHA-256 | `A123D21AFAC8288DA93C607C09BBA648287982B7C4AEF7332BF66A17E82D5ED7` |
| Package build | CUDA 13.0, portable architectures `sm_75;sm_86;sm_89;sm_120` |
| Weights | Exact Unsloth UD-IQ4_XS GGUF; accepted and loaded successfully |
| API | Local OpenAI-compatible server supplied by `terminal/serve/server.py` |


Hot-expert controls recorded from the binary/source are `--no-gpu-experts` for OFF, adaptive GPU expert residency by default, `--vram-reserve-mib` for the VRAM budget, `--qwen4-mtp --window N` for embedded MTP, `--expert-profile` for profile persistence, and `--kv q8_0` for KV quantization where the model family supports it.

## Benchmark table

Prefill is the mean of the 12 measured requests. Decode is the median of the 12 measured requests. Dedicated VRAM is the peak `nvidia-smi` sample. Shared GPU memory is the peak Windows `GPU Adapter Memory(*)\Shared Usage` sample for the physical GPU. RSS in the primary cells is the API-server process sample; the native engine’s pinned host allocation is separately recorded in its engine log. The two `best-*` rechecks used a process-tree RSS sampler and measured about 16.0–16.4 GiB including the native engine.

`ΔB`, `ΔR2`, and `ΔR3` are decode tok/s deltas against the matching frozen baseline, round-02 best, and round-03 best. “Spill” means shared usage above the round-02 k=0 diagnostic level; Atomic hot mode is intentionally backed by pinned host expert memory, so it is flagged as host-tier backing rather than driver fallback.

| Cell | Prefill tok/s | Decode tok/s | MTP acceptance | Dedicated MiB | Shared GiB | RSS KiB | ΔB | ΔR2 | ΔR3 | Spill |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 64K OFF, f16, `--no-gpu-experts`, 8T | 16.73 | 15.50 | — | 2,932 | 0.21 | 192,968* | +5.78 | -6.32 | -7.05 | no |
| 64K hot ON, default threads (11T) | 67.94 | 27.80 | — | 6,969 | 13.78 | 192,720* | +18.08 | +5.98 | +5.25 | yes† |
| 64K hot ON, 8T | 50.63 | 25.25 | — | 6,987 | 13.78 | 192,924* | +15.53 | +3.43 | +2.70 | yes† |
| 64K hot ON + MTP window 2, 8T | 70.85 | **32.85** | 94.55% | 6,974 | 14.20 | 192,492* | +20.22 | +5.43 | +3.12 | yes† |
| 64K hot ON + MTP window 3, 8T | 56.54 | 29.15 | 93.22% | 6,965 | 14.19 | 192,432* | +16.52 | +1.73 | -0.58 | yes† |
| 128K OFF, f16, `--no-gpu-experts`, 8T | 15.71 | 14.85 | — | 2,751 | 0.18 | 192,716* | +5.93 | -5.23 | -6.51 | no |
| 128K hot ON, 8T | 54.01 | 24.90 | — | 6,965 | 12.58 | 192,348* | +15.98 | +4.82 | +3.54 | yes† |
| 128K hot ON + MTP window 2, 8T | 48.37 | 31.85 | 94.31% | 6,957 | 13.94 | 192,192* | baseline OOM | +4.84 | +2.76 | yes† |
| 128K hot ON + MTP window 3, 8T | 53.18 | **34.65** | 91.15% | 6,965 | 13.62 | 193,016* | baseline OOM | +7.64 | +5.56 | yes† |
| 64K hot ON + MTP window 2 + q8_0 KV | — | — | — | 224 | 0.04 | 195,184* | not supported | not supported | not supported | — |

\* Primary-cell RSS is the API-server PID only; the native process-tree rechecks are `best-64k-mtp2-f16` (16,802,460 KiB peak) and `best-128k-mtp3-f16` (16,468,468 KiB peak). The engine logs for hot cells report 13.2–13.8 GiB of pinned host expert memory.

† Atomic’s hot path is not a zero-host-memory path: the engine log reports roughly 8,000–8,600 routed experts outside VRAM in 12.9–13.8 GiB of pinned memory. The Windows shared counter therefore rises to roughly 12.6–14.2 GiB. This is intentional CPU expert backing, not evidence that the CUDA driver silently spilled the whole model.

The q8_0 attempt failed before a request because this binary reports: `--kv q8_0 is supported for qwen35moe, kolibri1, flint, lfm2moe, laguna and Inkling 2 models in v1; this is a 'qwen4exp' model`. No quality claim is made for q8_0 in Atomic’s engine.

The process-tree RSS rechecks were additional cells, not replacements for the primary timing cells. They measured 32.20 tok/s at 64K/MTP2 and 29.40 tok/s at 128K/MTP3, showing that decode timing has ordinary run-to-run variance even with the same flags; the report keeps the original 12-request medians as the comparison values and preserves both rechecks.

## Placement and hot-set curve

The Atomic hot cache is a per-expert cache, not whole-layer placement. At the controlled 64K/8-thread/512 MiB reserve startup it loaded about 2,343 routed experts, approximately 3.7 GiB, and after the pressure guard retained about 2,320 experts / 3.69 GiB. At 128K it retained about 2,359 experts / 3.75 GiB.

| `--vram-reserve-mib` | Experts initially in VRAM | Expert VRAM reported |
|---:|---:|---:|
| 256 | 2,501 / 10,240 | 4.0 GiB |
| 512 | 2,343 / 10,240 | 3.7 GiB |
| 768 | 2,186 / 10,240 | 3.5 GiB |
| 1024 | 2,115 / 10,240 | 3.4 GiB |

The 256 MiB reserve is the largest tested resident hot set, but it leaves little margin (`INFO ... vram_free_mib=254`). The 512 MiB setting is the safer comparison setting and is used by the best cells.

## Lever stacking

- MTP stacked strongly on the hot cache: 64K/8T rose from 25.25 tok/s without MTP to 32.85 with window 2 (+7.60 tok/s); 128K rose from 24.90 to 31.85 with window 2 (+6.95 tok/s), and window 3 reached 34.65 in the primary 128K cell.
- Threads did not have a universal win: Atomic’s true default used 11 CPU threads and reached 27.80 tok/s for 64K hot/no-MTP, versus 25.25 tok/s with the explicitly requested 8 threads. The MTP comparison cells kept 8 threads to match the tuned study arm.
- q8_0 KV did not stack because this release rejects the exact Qwen4 model family before loading.
- The “spill fix” is not a zero-shared-memory lever in Atomic. OFF used about 0.18–0.22 GiB shared memory; hot mode intentionally pinned 12.6–14.2 GiB of cold experts in host RAM. The gain comes from putting the frequently selected experts in VRAM, while retaining a host tier for the rest.

## Accuracy / “no accuracy loss” check

The exact GGUF weights were used, but this is an approximate output check because Atomic’s server renders the prompt through its own extracted tokenizer/template path. Its prompt token counts differ from llama.cpp (for example, 96 versus the baseline’s 83-token rendered first prompt), and Atomic does not add the same llama.cpp-side “Reasoning effort is set to high” system line.

Against the frozen llama.cpp 64K OFF responses, the 12-request comparisons produced 0/12 raw full-JSON matches for every Atomic cell checked. Assistant `message.content` matched 6/12 for the sampled cells; this is not a useful quality metric here because most 256-token capped answers are still in reasoning and have empty visible content. Manual inspection found no malformed Python answer or visibly malformed Hermes tool JSON/tool name in the checked outputs. The correct conclusion is **no visible breakage observed, but “no accuracy loss” is not proven by this approximate cross-engine comparison**.

## Best commands

The best 64K decode cell was Atomic hot experts + embedded MTP window 2:

```text
python3 terminal/serve/server.py --engine strata --config results/round-04-atomic/cells/best-64k-mtp2-f16/config.json --host 127.0.0.1 --port 19091 --offline

strata-poly --serve --model /opt/qwen4/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --max-context 65536 --kv fp16 --lookup 0 --ple-io mmap --conversation-cache-mib 0 --window 2 --threads 8 --vram-reserve-mib 512 --qwen4-mtp
```

The best 128K decode cell was the same placement with MTP window 3 and `--max-context 131072`.

## Recommendation

Adopt the Atomic engine only as a credited experimental backend for this study arm, subject to a stricter same-template quality harness. It already implements the high-value per-expert hot cache and beats the tuned llama.cpp arm on the measured f16-MTP cells. Do not spend effort adding an independent hot cache before checking whether Atomic’s cache policy and profile persistence can be integrated or reproduced in the llama.cpp arm. Keep q8_0 KV as a separate future lever for the llama.cpp engine; Atomic 0.1.66 rejects it for this `qwen4exp` model. No prefetch, MTP graft, mixed precision, or other out-of-scope lever was added in this round.

Credits: [Atomic Chat](https://atomic.chat) / AtomicBot’s `atomic-engine`, [llama.cpp](https://github.com/ggml-org/llama.cpp), and [Unsloth](https://github.com/unslothai/unsloth).
