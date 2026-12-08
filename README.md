# Qwen4-35B-A3B on an RTX 3070: placement, MTP and backend experiments

An inference-speed study on one RTX 3070 8 GB, Ryzen 7 3700X and 32 GB host RAM under Windows/WSL2, conducted December 7–8, 2026. Tested weights: Unsloth Qwen4-35B-A3B UD-IQ4_XS GGUF.

[Read the article](https://majorminor.xyz/research/qwen4-3070-speedup) · [Versioned release](https://github.com/majorminorlabs/research-qwen4-3070-speedup/releases/tag/v1.0.0)

## Results

| Configuration | 64K decode tok/s | 128K decode tok/s |
|---|---:|---:|
| Frozen llama.cpp baseline, MTP off | 9.722 | 8.920 |
| Frozen llama.cpp baseline, MTP on | 12.632 | OOM |
| Best tuned llama.cpp cells, q8_0 KV + MTP | 30.41 | 29.61 |
| Atomic, f16 KV + MTP2, alternating verification pools | 31.30 | 29.35 |

Atomic pools contain 24 measured requests each (four prompts × three repetitions × two fresh starts). Earlier cells contain 12 requests each. The Atomic gain over the selected tuned llama.cpp cells is 2.9% at 64K; at 128K Atomic is 0.9% slower. These descriptive estimates do not establish statistical superiority. Backend, placement, KV types and prompt rendering differ.

**64K and 128K are configured context capacities, not prompt lengths.** The prompts are short: for example, 83 rendered tokens for the first llama.cpp prompt and 96 for Atomic. These are not filled-context throughput or long-context quality tests. Every measured request uses seed 42, temperature 0, top-k 1 and a 256-token cap. Most coding responses hit that cap during reasoning; matching empty visible content does not establish coding quality.

Atomic deliberately uses about 13.6–13.9 GiB of pinned host memory for cold experts. The model does not fit entirely in 8 GB VRAM. The original round-04 128K advantage disappeared with equal MTP windows and alternating reruns; use round 05 for the final estimate.

The prepublication audit recomputed the usual median (mean of the two middle values for even samples). Historical round-03/05 reports used the lower middle value for the tuned llama.cpp references, reporting 30.30 and 29.09. Raw records give 30.40795 and 29.61139. See [CORRECTIONS.md](CORRECTIONS.md); historical tables are retained with correction notices.

## Evidence

- [Final verification and limitations](results/round-05-verify/REPORT.md)
- [Baseline](results/baseline/REPORT.md) and [input manifest](MANIFEST.md)
- [Round 02: expert placement and threads](results/round-02/REPORT.md)
- [Round 03: memory cap, placement, q8_0 KV and batches](results/round-03/REPORT.md)
- [Round 04: Atomic backend](results/round-04-atomic/REPORT.md), with superseded headline estimates retained
- `PROMPTS.jsonl`: frozen four-prompt input, SHA-256 `f6adc4af85b5c248c0992e087fbbc704d0409e91eede869d01374e6b7541d560`

Per-cell directories retain request/response timings, commands, server logs, memory samples and summaries, including failures. Reports distinguish excluded CPU fallback and OOM cells. `scripts/summarize.py` recomputes headline medians from requests into `analysis/headline.json`.

## Reproduction

Python runners target Linux/CUDA under WSL2; `powershell.exe` supplies Windows GPU counters. GPU runs have not been repeated on macOS. Install pinned engines and weights separately: binaries, virtual environments, model weights and vendored source trees are excluded.

| Environment variable | Value to supply |
|---|---|
| `QWEN_MODEL` | First GGUF shard; second shard alongside it |
| `LLAMA_SERVER` | llama.cpp b13041 `llama-server` executable |
| `QWEN_CUDA_LIB` | Colon-separated runtime library directories |
| `ATOMIC_SOURCE` | Atomic checkout's `terminal` directory |
| `ATOMIC_ENGINE` | Atomic binary directory |
| `ATOMIC_TOKENIZER` | Tokenizer extracted from tested GGUF |
| `ATOMIC_PYLIBS` | Directory containing optional Python dependencies |
| `ATOMIC_BINARY` | `strata-poly` executable for the budget probe |

The captured llama.cpp binary identifies commit `56354d960`; its SHA-256 is in the manifest. Exact source retrieval failed, so this distribution cannot promise an exact rebuild from that short commit. Atomic identifies tag `atomic-v0.1.66-r2`, commit `d4e2ec90f87d777a64dcc22fd2f2c6f2330edfb8`; package and binary hashes are in the round-04 manifest. Reproduction requires those artifacts and compatible CUDA/driver versions.

Example verification cell, from the repository directory after installing dependencies:

```sh
python3 run_round05_verify.py --ctx 65536 --label reproduction-64k-mtp2 --mode mtp2 --kv fp16 --threads 8 --reserve 512 --port 19101
```

Use new labels to avoid overwriting evidence. The runners launch native processes and can consume most GPU and host memory.

## Graphics

Run `python3 scripts/graphics.py` with Matplotlib and NumPy installed to regenerate the three charts and social card. The renderer uses the CUDA Recipes palette and frame, with bundled Anton and IBM Plex Mono fonts. Their OFL notices are in `scripts/fonts/`. SVG text is outlined so the exported graphics keep the same typography on other machines.

## Distribution

User-specific paths were normalized, machine names and GPU adapter identifiers were anonymized, and internal review instructions and unrelated system inventories were removed. Timings, prompts and model hashes are preserved. See `SANITIZATION.md`. Original captures remain privately archived; sanitized logs are not byte-identical to those captures.

Credit: [llama.cpp](https://github.com/ggml-org/llama.cpp), [Atomic Chat / AtomicBot-ai atomic-engine](https://github.com/AtomicBot-ai/atomic-engine) and [Unsloth](https://github.com/unslothai/unsloth). Upstream software and model artifacts retain their own licenses; no new license grant for those artifacts is implied.
