"""Recompute publication medians from captured requests; no GPU required."""
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CELLS = {
    'baseline_64k_off': ['baseline/ctx65536-mtp0-cuda'],
    'baseline_64k_mtp': ['baseline/ctx65536-mtp1-cuda'],
    'baseline_128k_off': ['baseline/ctx131072-mtp0-cuda'],
    'tuned_64k_mtp': ['round-03/cells/prefill-q8-k10-ctx65536-mtp1-b2048-ub2048'],
    'tuned_128k_mtp': ['round-03/cells/q8-k8-ctx131072-mtp1'],
    'atomic_64k_verified': ['round-05-verify/cells/alt-01-64k-mtp2', 'round-05-verify/cells/alt-03-64k-mtp2'],
    'atomic_128k_verified': ['round-05-verify/cells/alt-02-128k-mtp2', 'round-05-verify/cells/alt-04-128k-mtp2'],
}


def summarize():
    result = {}
    for label, cells in CELLS.items():
        records = [json.loads(line) for cell in cells for line in
                   (ROOT / 'results' / cell / 'requests.jsonl').read_text().splitlines() if line.strip()]
        rows = [record['row'] for record in records]
        speeds = [row['predicted_per_second'] for row in rows]
        result[label] = {
            'requests': len(rows), 'cells': cells,
            'decode_median_tok_s': statistics.median(speeds),
            'decode_min_tok_s': min(speeds), 'decode_max_tok_s': max(speeds),
            'rendered_prompt_tokens': sorted(set(row['prompt_n'] for row in rows)),
            'output_cap_hits': sum(row['finish_reason'] == 'length' for row in rows),
            'decode_tok_s': speeds,
        }
    for context in ('64k', '128k'):
        result[f'atomic_{context}_verified']['delta_vs_tuned_percent'] = 100 * (
            result[f'atomic_{context}_verified']['decode_median_tok_s'] /
            result[f'tuned_{context}_mtp']['decode_median_tok_s'] - 1)
    return result


if __name__ == '__main__':
    output = ROOT / 'analysis' / 'headline.json'
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(summarize(), indent=2) + '\n')
    print(output.relative_to(ROOT))
