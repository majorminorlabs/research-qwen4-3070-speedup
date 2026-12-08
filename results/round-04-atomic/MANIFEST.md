# Round 04 manifest — Atomic Chat comparison arm

Study root: `/workspace/qwen4-3070-speedup`

This manifest covers only `results\round-04-atomic\`. `results\baseline\`, `results\round-02\`, and `results\round-03\` were not modified.

## Frozen inputs

- `PROMPTS.jsonl`
- SHA-256: `f6adc4af85b5c248c0992e087fbbc704d0409e91eede869d01374e6b7541d560`
- Model: `/opt/qwen4/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` plus its second shard
- Seed 42, temperature 0, top-k 1, 256-token cap, 4 prompts × 3 runs, warmup excluded

## Atomic source and package

The following are provenance records for separately installed dependencies. The engine directory, source checkout, binaries, tokenizer and Python dependencies are excluded from this distribution.

- `engine/atomic-engine-src/`
  - Repository: `https://github.com/AtomicBot-ai/atomic-engine`
  - Tag: `atomic-v0.1.66-r2`
  - Commit: `d4e2ec90f87d777a64dcc22fd2f2c6f2330edfb8`
  - License: MIT (`engine/atomic-engine-src/LICENSE`)
- `engine/atomic-engine-0.1.66-linux-x86_64-cuda13.tar.gz`
  - SHA-256: `6A339C398A09332236AD0F78819C1D4D267306173EBFBC0FDDAC795AAB629ACA`
- `engine/atomic-engine-0.1.66-linux-x86_64-cuda13/strata-poly`
  - SHA-256: `A123D21AFAC8288DA93C607C09BBA648287982B7C4AEF7332BF66A17E82D5ED7`
- `engine/atomic-engine-0.1.66-linux-x86_64-cuda13/BUILD.json`
- `engine/atomic-engine-0.1.66-linux-x86_64-cuda13/engine-component.json`
- `engine/ud-tokenizer/tokenizer/`
  - Extracted from the exact GGUF with Atomic’s `tools/strata_tokenizer.py`
  - Round-trip check: 16 strings, 0 failures
- `engine/pylibs/regex/`
  - Local dependency needed to run the checked-out tokenizer extractor/server on this WSL image
- `engine/config-off.json`
  - Manual server diagnostic configuration; benchmark cells have their own immutable `config.json`

## Harness and diagnostics

- `run_round04_atomic.py`
  - Headless OpenAI-compatible harness; starts `terminal/serve/server.py` and native `strata-poly`
  - Writes per-cell command, server, engine, request, monitor, Windows GPU-memory, and summary artifacts
- `probe_atomic_budget.py`
  - Records resident expert counts at `--vram-reserve-mib` 256, 512, 768, and 1024
- `budget-curve/reserve-*.log`
- `budget-curve/summary.json`

## Completed benchmark cells

Each directory below contains `config.json`, `command.json`, `server.log`, `engine.log`, `monitor.csv`, `windows-gpu-memory.jsonl`, `requests.jsonl`, and `summary.json`, except the rejected q8_0 cell which contains the failure logs and summary.

- `cells/off-64k-f16/`
- `cells/hot-default-64k-f16/`
- `cells/hot-64k-f16/`
- `cells/hot-mtp2-64k-f16/`
- `cells/hot-mtp3-64k-f16/`
- `cells/hot-mtp2-64k-q8/` — rejected by the engine as unsupported for `qwen4exp`
- `cells/off-128k-f16/`
- `cells/hot-128k-f16/`
- `cells/hot-mtp2-128k-f16/`
- `cells/hot-mtp3-128k-f16/`

Process-tree RSS rechecks for the winning configurations:

- `cells/best-64k-mtp2-f16/`
- `cells/best-128k-mtp3-f16/`

The `best-*` rechecks are additional 4-prompt × 3-run cells used to capture native-engine-inclusive RSS; the main table uses the primary cell timing medians.

## Report

- `REPORT.md`

