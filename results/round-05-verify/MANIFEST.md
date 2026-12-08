# Round 05 manifest

Date: 2026-12-08

## Scope

This folder contains the verification work for Atomic round 04. No files under `results/baseline/`, `results/round-02/`, `results/round-03/`, or `results/round-04-atomic/` were modified.

Frozen prompt hash: `f6adc4af85b5c248c0992e087fbbc704d0409e91eede869d01374e6b7541d560`

Frozen harness: seed 42, temperature 0, top-k 1, 256-token cap, four prompts × three measured runs, warmup excluded, 64K and 128K only.

Model: Unsloth Qwen4-35B-A3B UD-IQ4_XS GGUF, unchanged from round 04.

Atomic engine: `atomic-v0.1.66-r2`, commit `d4e2ec90f87d777a64dcc22fd2f2c6f2330edfb8`, MIT license.

## Cells

Each cell retains `command.json`, `config.json`, `server.log`, `engine.log`, `monitor.csv`, `windows-gpu-memory.jsonl`, `requests.jsonl`, and `summary.json` unless a file was not produced by the harness.

- `cells/alt-01-64k-mtp2/`: first alternating 64K cell, f16, MTP window 2, 8 threads, reserve 512.
- `cells/alt-02-128k-mtp2/`: first alternating 128K cell, same settings.
- `cells/alt-03-64k-mtp2/`: second alternating 64K cell, same settings.
- `cells/alt-04-128k-mtp2/`: second alternating 128K cell, same settings.
- `cells/prefill-64k-mtp2-b512/`: prompt batch 512 sweep cell.
- `cells/prefill-64k-mtp2-b2048/`: prompt batch 2048 sweep cell.
- `cells/budget-64k-mtp2-r256/`: reserve 256 MiB budget curve cell.
- `cells/budget-64k-mtp2-r1024/`: reserve 1,024 MiB budget curve cell.

All successful cells returned `status: ok` and `server_exit_code: 0`. Failures from earlier rounds, including Atomic’s unsupported q8_0 KV attempt, remain in their original folders and were not deleted or rerun here.

## Reproduction

The runner used for this folder is `run_round05_verify.py`, which wraps the existing Atomic harness and redirects output only to `results/round-05-verify`. The underlying harness is `run_round04_atomic.py`; its added optional controls are `--prompt-batch`, `--stage-mib`, and `--stage-ahead`. No baseline binary or earlier result was replaced.

Representative command:

```text
wsl.exe bash -lc "cd /workspace/qwen4-3070-speedup && python3 run_round05_verify.py --ctx 65536 --label alt-01-64k-mtp2 --mode mtp2 --kv fp16 --threads 8 --reserve 512 --port 19101"
```

Ports used: 19101 through 19108, one fresh server process per cell.

## Evidence retained

- Raw Atomic request/response logs for all 8 cells.
- Raw engine placement, pressure-guard, pinned-memory, and startup logs for all 8 cells.
- Per-cell Linux GPU/RSS monitor samples.
- Per-cell Windows dedicated/shared GPU-memory counter samples.
- Round-04 raw logs used for the original per-prompt decode values, best-cell parity comparison, and best-cell memory rechecks.
- Round-03 raw request logs used for the paired output comparison.

## Upstream credit

