"""Render the study figures in the MAJOR//minor CUDA Recipes visual style."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'graphics'
OUT.mkdir(exist_ok=True)
D = json.loads((ROOT / 'analysis/headline.json').read_text())

# Shared with CUDA Recipes 005/006/010/011: paper, ink, blue and rust.
PAPER, INK, MUTED, GRID = '#e7dfcc', '#0a0a08', '#514e44', '#b8ad96'
BLUE, RUST = '#2e65a0', '#a3401c'
for filename, family in [('Anton-Regular.ttf', 'Anton'),
                         ('IBMPlexMono-Regular.ttf', 'IBM Plex Mono')]:
    path = ROOT / 'scripts' / 'fonts' / filename
    assert font_manager.FontProperties(fname=path).get_name() == family
    font_manager.fontManager.addfont(path)
plt.rcParams.update({
    'font.family': 'IBM Plex Mono', 'font.size': 11,
    'text.color': INK, 'axes.labelcolor': INK,
    'xtick.color': MUTED, 'ytick.color': INK,
    'figure.facecolor': PAPER, 'axes.facecolor': PAPER,
    'svg.fonttype': 'path', 'svg.hashsalt': 'qwen4-3070-speedup',
})


def text(fig, x, y, value, size=11, color=INK, display=False, **kwargs):
    return fig.text(x, y, value, fontsize=size, color=color,
                    fontfamily='Anton' if display else 'IBM Plex Mono', **kwargs)


def frame(title, subtitle):
    fig = plt.figure(figsize=(12, 6.3), facecolor=PAPER)
    text(fig, .055, .914, 'MAJOR', 19, display=True)
    text(fig, .122, .914, '//', 19, RUST, display=True)
    text(fig, .153, .914, 'MINOR', 19, display=True)
    text(fig, .945, .918, 'QWEN4 / RTX 3070', 11, MUTED, ha='right')
    for y in (.876, .09):
        fig.add_artist(Line2D([.055, .945], [y, y],
                             transform=fig.transFigure, color=GRID, lw=.8))
    text(fig, .055, .768, title, 34, display=True)
    text(fig, .055, .705, subtitle, 10, MUTED)
    text(fig, .055, .042, 'RTX 3070 8GB / 32GB SYSTEM RAM', 10, MUTED)
    text(fig, .945, .042, 'MAJORMINOR.XYZ', 10, ha='right')
    return fig


def axes(fig, bounds, grid_axis):
    ax = fig.add_axes(bounds, facecolor=PAPER)
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, lw=.6)
    ax.tick_params(length=0, pad=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return ax


def save(fig, name, note, dpi=150):
    text(fig, .055, .135, note, 10, MUTED)
    for extension in ('png', 'svg'):
        metadata = {'Creator': 'MAJOR//MINOR'} if extension == 'svg' else {'Software': 'MAJOR//MINOR'}
        if extension == 'svg':
            metadata['Date'] = None
        fig.savefig(OUT / f'{name}.{extension}', dpi=dpi,
                    facecolor=PAPER, metadata=metadata)
    svg = OUT / f'{name}.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines()) + '\n')
    plt.close(fig)


def decode_comparison():
    fig = frame('From 10 to 30 tokens a second.',
                'Median decode tok/s. Gray: baseline. Blue: tuned llama.cpp. Rust: Atomic.')
    labels = ['Baseline / MTP off', 'Baseline / MTP on',
              'Tuned llama.cpp\nq8_0 KV + MTP', 'Atomic / verified\nf16 KV + MTP2']
    for index, context in enumerate(('64k', '128k')):
        ax = axes(fig, [.315 + index * .365, .265, .265, .35], 'x')
        keys = [f'baseline_{context}_off', f'baseline_{context}_mtp',
                f'tuned_{context}_mtp', f'atomic_{context}_verified']
        for row, (key, color) in enumerate(zip(keys, [GRID, MUTED, BLUE, RUST])):
            if key in D:
                value = D[key]['decode_median_tok_s']
                ax.barh(row, value, color=color, height=.48)
                ax.text(value + .7, row, f'{value:.2f}', va='center', fontsize=11)
            else:
                ax.text(.6, row, 'OOM / no timing', va='center', color=RUST, fontsize=10)
        ax.set(xlim=(0, 38), ylim=(3.65, -.65))
        ax.set_xticks([0, 10, 20, 30])
        ax.set_yticks(range(4), labels if index == 0 else [''] * 4)
        ax.set_title(context.upper() + ' CAPACITY', fontsize=12, pad=16)
    save(fig, 'decode-comparison',
         '12 requests per baseline/tuned cell; 24 per Atomic pool. Short prompts.')


def verification_spread():
    fig = frame('Decode speed varies between requests.',
                'Blue: tuned llama.cpp. Rust: Atomic. Each dot is one request.')
    ax = axes(fig, [.30, .265, .585, .35], 'x')
    ax.set(xlim=(0, 43), ylim=(3.6, -.6))
    keys = ['tuned_64k_mtp', 'atomic_64k_verified',
            'tuned_128k_mtp', 'atomic_128k_verified']
    for row, key in enumerate(keys):
        values = D[key]['decode_tok_s']
        color = BLUE if key.startswith('tuned') else RUST
        ax.scatter(values, row + np.linspace(-.16, .16, len(values)),
                   s=27, alpha=.8, c=color, edgecolors='none')
        median = D[key]['decode_median_tok_s']
        ax.plot([median, median], [row - .26, row + .26], color=INK, lw=2)
        _, figure_y = fig.transFigure.inverted().transform(ax.transData.transform((0, row)))
        text(fig, .945, figure_y, f'{median:.2f}', 12, ha='right', va='center')
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_yticks(range(4), ['64K / llama.cpp', '64K / Atomic',
                           '128K / llama.cpp', '128K / Atomic'])
    text(fig, .945, .65, 'MEDIAN', 10, MUTED, ha='right')
    save(fig, 'verification-spread',
         'Black marks: medians. llama.cpp: 12 requests; Atomic: 24 per capacity.')


def memory_tradeoff():
    fig = frame('More reserve leaves fewer GPU experts.',
                '64K capacity, MTP window 2, eight CPU threads. Requested VRAM reserve below.')
    # Engine-log allocations from the round-05 reserve sweep, in GiB.
    panels = [(.09, [3.75, 3.62, 3.12], BLUE, 'HOT EXPERTS / GiB IN VRAM', 5, [0, 1, 2, 3, 4, 5]),
              (.57, [13.9, 13.8, 14.3], RUST, 'COLD EXPERTS / GiB IN RAM', 17, [0, 4, 8, 12, 16])]
    for x, values, color, title, maximum, ticks in panels:
        ax = axes(fig, [x, .285, .365, .295], 'y')
        ax.bar(range(3), values, color=color, width=.52)
        for index, value in enumerate(values):
            ax.text(index, value + maximum * .035, f'{value:g}', ha='center', fontsize=12)
        ax.set_ylim(0, maximum)
        ax.set_yticks(ticks)
        ax.set_xticks(range(3), ['256 MiB', '512 MiB', '1,024 MiB'])
        ax.set_title(title, fontsize=11, pad=18)
    save(fig, 'memory-tradeoff',
         'Engine allocations at 64K. Cold experts are pinned in system RAM.')


def social_card():
    fig = frame('Qwen4 on an 8 GB RTX 3070.',
                'Qwen4-35B-A3B / UD-IQ4_XS / 64K capacity / short prompts')
    for x, key, color, label in [
        (.055, 'baseline_64k_off', MUTED, 'BASELINE / TOK/S'),
        (.365, 'tuned_64k_mtp', BLUE, 'TUNED LLAMA.CPP / TOK/S'),
        (.675, 'atomic_64k_verified', RUST, 'ATOMIC / TOK/S'),
    ]:
        text(fig, x, .405, f"{D[key]['decode_median_tok_s']:.2f}", 67, color, display=True)
        text(fig, x, .32, label, 10)
    save(fig, 'social-card',
         '12 requests per llama.cpp cell; 24 for Atomic. Short prompts at 64K capacity.', dpi=100)


if __name__ == '__main__':
    decode_comparison()
    verification_spread()
    memory_tradeoff()
    social_card()
    print('Rendered three charts and a social card in the CUDA Recipes style.')
