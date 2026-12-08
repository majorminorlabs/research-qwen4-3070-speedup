# Round 03 manifest

Study root: `/workspace/qwen4-3070-speedup\results\round-03`

Frozen inputs:

- llama.cpp b13041, commit `56354d960`
- Unsloth Qwen4-35B-A3B UD-IQ4_XS GGUF
- `PROMPTS.jsonl`, SHA-256 `f6adc4af85b5c248c0992e087fbbc704d0409e91eede869d01374e6b7541d560`
- Seed 42, temperature 0, top-k 1, 256-token cap
- 4 prompts × 3 runs, warmup excluded
- Contexts 65536 and 131072 only

Artifacts:

- `REPORT.md`: final round-03 report.
- `reference.log`: post-WSL-change round-02-best reference reruns.
- `fine-sweep.log`: 24-cell k sweep.
- `threads.log`: 8-cell 6/7-thread checks.
- `q8-sweep.log`: 17-cell q8_0 KV sweep.
- `prefill.log`: q8_0 batch/ubatch sweep.
- `cells/<tag>/`: raw command, server, monitor, Windows GPU-memory, request, and summary files.
- `diagnostics/wslconfig.original`: original 24 GB file snapshot.
- `diagnostics/wslconfig-after.txt`: applied 28 GB setting and visible-memory confirmation.
- `diagnostics/routing-trace-status.txt`: public commit and failed Linux build attempt.
- `diagnostic-src-r3/`: separate public trace-only source checkout at `aa16847d7c49c1094d076dc8e1cdd2413b485a98`.

Helper scripts:

- `run_round03.py`
- `run_round03_refs.py`
- `run_round03_fine.py`
- `run_round03_threads.py`
- `run_round03_q8.py`
- `run_round03_prefill.py`

Safety and integrity:

- `.wslconfig` was changed from 24 GB to 28 GB; `dnsProxy=true` was preserved.
- `wsl.exe --shutdown` was executed and the new memory limit was confirmed.
- `results/baseline/` and `results/round-02/` were not modified.
- No custom cache, prefetch, MTP graft, or mixed precision change was made.
- No commit, push, or publish was performed.
- All round-03 failures and raw logs were retained.
