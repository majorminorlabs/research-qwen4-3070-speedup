# Round 02 manifest

Study root: `/workspace/qwen4-3070-speedup\results\round-02`

Frozen inputs:

- llama.cpp b13041, commit `56354d960`
- Unsloth Qwen4-35B-A3B UD-IQ4_XS GGUF
- Prompt file: `/workspace/qwen4-3070-speedup\PROMPTS.jsonl`
- Prompt SHA-256: `f6adc4af85b5c248c0992e087fbbc704d0409e91eede869d01374e6b7541d560`
- Seed 42; temperature 0; top-k 1; 256-token cap; f16 KV; 4 prompts × 3 runs; warmup excluded
- Contexts: 65536 and 131072 only

Round-02 artifacts:

- `REPORT.md`: this report.
- `sweep.log`: sequential `-ot` sweep log.
- `threads.log`: explicit 8-thread and 16-thread checks.
- `cells/<tag>/`: per-cell command, server log, monitor samples, requests, and summary. The spillover cell additionally contains `windows-gpu-memory.jsonl`.
- Historical `diagnostics/nvidia-smi-q.txt` (excluded inventory/transcript): PCIe and GPU memory query.
- Historical `diagnostics/control-panel-status.txt` (excluded inventory/transcript): NVIDIA Control Panel observability result; no policy change attempted.
- Historical `diagnostics/source-search.txt` (excluded inventory/transcript): exact b13041 source search and failed remote fetch.
- `diagnostics/wslconfig-before.txt`: current `.wslconfig` and unapplied 28 GB proposal.
- `diagnostic-src/`: separate current-source inspection checkout; not used to rebuild or replace the baseline binary.

Helper scripts added at the study root:

- `run_round02.py`: frozen-prompt harness.
- `run_sweep.py`: sequential lever-1 split sweep.
- `run_best_threads.py`: explicit thread-count checks.

Integrity and safety:

- `results/baseline/` was not modified or overwritten.
- No cache, prefetch, MTP graft, mixed precision, or q8_0 KV change was made.
- No commit, push, or publish was performed.
- All observed failures and raw logs were retained.
