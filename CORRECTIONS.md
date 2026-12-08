# Statistical correction — December 8, 2026

Recomputing medians from saved request records found that the historical round-03 tuned llama.cpp references used the lower middle observation for an even sample of twelve. The standard median averages the two middle observations.

| Selected cell | Historical value | Recomputed median tok/s |
|---|---:|---:|
| 64K q8_0 MTP, k=10, batch 2048 | 30.30 | 30.4079522155 |
| 128K q8_0 MTP, k=8 | 29.09 | 29.6113914009 |
| Atomic alternating 64K pool, n=24 | 31.30 | 31.30 |
| Atomic alternating 128K pool, n=24 | 29.35 | 29.35 |

Atomic is consequently 2.93% faster than the selected tuned llama.cpp cell at 64K and 0.88% slower at 128K. The old +3.3%/+0.9% claim is superseded. These are descriptive comparisons without matched alternating llama.cpp reruns or significance testing. The selected tuned cells remain the highest standard medians among saved round-03 MTP cells at their respective contexts.

Run `python3 scripts/summarize.py` to regenerate the primary figures. Older reports retain their historical tables with notices; use the recomputed JSON and root overview for publication. Baseline medians recompute to 9.7223, 12.6319 and 8.9204 tok/s (64K off, 64K MTP, 128K off, respectively); the baseline values are unaffected at their reported precision.

The four prompts are short, with rendered or uncached prompt counts between 1 and 293 in the selected cells. The context settings are capacities, not filled histories. Repeated requests may reuse prompt-cache state. Six of twelve requests per cell are capped coding responses, often with empty visible content. Semantic parity on these four prompts cannot establish coding accuracy or broad quality equivalence.
