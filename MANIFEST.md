# Study manifest

Baseline input and runtime record. Later rounds supersede the baseline operating point.

## Frozen inputs

| Item | Value |
|:---|:---|
| Prompt file | `PROMPTS.jsonl` |
| Prompt SHA-256 | `f6adc4af85b5c248c0992e087fbbc704d0409e91eede869d01374e6b7541d560` |
| llama.cpp | b13041, commit `56354d960` |
| llama-server SHA-256 | `0311f3c1ca857916980f8f8894d46421b20c2d24e0ce60216e860b5b2b11d38a` |
| Model shard 1 SHA-256 | `9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832` |
| Model shard 2 SHA-256 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| Model | Unsloth Qwen4-35B-A3B UD-IQ4_XS GGUF |
| CUDA runtime | bundled CUDA 12.8 runtime; `LD_LIBRARY_PATH` was explicitly set for valid runs |
| GPU | 8 GiB NVIDIA CUDA GPU; 8,192 MiB reported |
| Host RAM | 24,610,680 kB WSL-visible |
| Driver | 610.88 |

## Frozen request policy

- Contexts: exactly 65,536 and 131,072.
- MTP off: no speculative flags.
- MTP on: `--spec-type draft-mtp --spec-draft-n-max 2`.
- Shared engine flags: `-ngl 99 -fa on --fit off --n-cpu-moe 0 --parallel 1 -ctk f16 -ctv f16`; server sampling defaults match the earlier run (`--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0`), while each measured API request fixes seed 42, temperature 0, top-k 1, and max_tokens 256.
- Repetitions: 3 per prompt per valid cell; 4 prompts per cell.

## Evidence directories

- `results/baseline/ctx65536-mtp0-cuda/` — valid 64K MTP-off baseline.
- `results/baseline/ctx65536-mtp1-cuda/` — valid 64K MTP-on baseline.
- `results/baseline/ctx131072-mtp0-cuda/` — valid 128K MTP-off baseline.
- `results/baseline/ctx131072-mtp1-cuda/` — preserved 128K MTP-on OOM at MTP KV allocation.
- `results/baseline/ctx65536-mtp0/` — preserved first attempt, invalid CPU fallback because CUDA libraries were not on `LD_LIBRARY_PATH`; `--list-devices` reported none. It is excluded from REPORT.md’s valid table.

Every cell directory retains `command.json`, `server.log`, `monitor.csv`, and `summary.json`; successful cells also retain `requests.jsonl` with response timings and draft counters.

## Phase 1 status

Loader metadata and placement evidence are in the valid `server.log` files. The b13041 binary does not expose per-token expert IDs, so no empirical routing/skew/overlap/hot-set cache estimate is fabricated. An unpublished diagnostic source clone attempt was made; fetching exact commit `56354d960` from the public remote failed because that commit was not available there. No custom cache or prefetch code was created.

