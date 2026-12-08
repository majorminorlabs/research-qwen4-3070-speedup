"""Render publication charts from saved requests and reported memory samples."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'graphics'
OUT.mkdir(exist_ok=True)
D = json.loads((ROOT / 'analysis/headline.json').read_text())
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.spines.left': False, 'axes.edgecolor': '#c3c8cd',
                     'text.color': '#152b36', 'axes.labelcolor': '#152b36',
                     'xtick.color': '#445762', 'ytick.color': '#445762',
                     'figure.facecolor': '#faf9f5', 'axes.facecolor': '#faf9f5',
                     'svg.fonttype': 'none'})
COLORS = ['#a3adb3', '#758a98', '#287d87', '#dd7544']


def finish(fig, name, note):
    fig.text(.08, .035, note, fontsize=9, color='#53636b', va='bottom')
    fig.text(.08, .965, 'MAJOR//minor LABS  /  QWEN4 · RTX 3070 8 GB', fontsize=9, color='#53636b')
    fig.savefig(OUT / (name + '.png'), dpi=180, facecolor=fig.get_facecolor())
    fig.savefig(OUT / (name + '.svg'), facecolor=fig.get_facecolor())
    plt.close(fig)


fig, axes = plt.subplots(1, 2, figsize=(12, 6.5))
fig.subplots_adjust(left=.23, right=.96, top=.76, bottom=.23, wspace=.32)
fig.suptitle('From baseline to tuned placement', x=.08, y=.91, ha='left', fontsize=23, weight='bold')
labels = ['Frozen · MTP off', 'Frozen · MTP on', 'Tuned llama.cpp\nq8_0 KV + MTP', 'Atomic · verified\nf16 KV + MTP2']
for ax, ctx in zip(axes, ['64k', '128k']):
    keys = [f'baseline_{ctx}_off', f'baseline_{ctx}_mtp', f'tuned_{ctx}_mtp', f'atomic_{ctx}_verified']
    for i, key in enumerate(keys):
        if key in D:
            value = D[key]['decode_median_tok_s']
            ax.barh(i, value, color=COLORS[i], height=.57)
            ax.text(value+.5, i, f'{value:.2f}', va='center', weight='bold', fontsize=11)
        else: ax.text(.6, i, 'OOM · no timing', va='center', color='#8e4d35')
    ax.set(xlim=(0, 37), ylim=(3.7, -.7), xlabel='Decode median · tokens / second', title=ctx.upper()+' capacity')
    ax.set_yticks(range(4), labels if ctx=='64k' else ['']*4)
    ax.tick_params(axis='y', length=0)
    ax.xaxis.grid(True, alpha=.15);ax.set_axisbelow(True)
finish(fig, 'decode-comparison', 'Short prompts, not filled histories. Earlier cells: n=12; Atomic pools: n=24.\nStandard medians recomputed from raw requests. Different backends, KV types and templates; no significance claim.')

fig, ax = plt.subplots(figsize=(12, 6.5))
fig.subplots_adjust(left=.22, right=.95, top=.75, bottom=.23)
fig.suptitle('Verification shows wide request-to-request spread', x=.08, y=.91, ha='left', fontsize=22, weight='bold')
keys=['tuned_64k_mtp','atomic_64k_verified','tuned_128k_mtp','atomic_128k_verified']
for i,key in enumerate(keys):
    vals=D[key]['decode_tok_s']; color=COLORS[2 if key.startswith('tuned') else 3]
    offsets=np.linspace(-.16,.16,len(vals))
    ax.scatter(vals, i+offsets, s=29, alpha=.65, c=color, edgecolors='none')
    median=D[key]['decode_median_tok_s']
    ax.plot([median,median],[i-.26,i+.26],lw=3,color='#152b36')
    ax.text(43,i,f'{median:.2f}',va='center',weight='bold')
ax.set(xlim=(0,47),ylim=(3.6,-.6),xlabel='Decode tokens / second · each dot is one request')
ax.set_yticks(range(4),['64K · tuned llama.cpp','64K · Atomic pool','128K · tuned llama.cpp','128K · Atomic pool'])
ax.tick_params(axis='y',length=0);ax.xaxis.grid(True,alpha=.15);ax.set_axisbelow(True)
finish(fig,'verification-spread','Bars mark standard medians. Dot offsets separate observations; they do not encode time or uncertainty.\nTuned cells: n=12 selected from a sweep. Atomic: n=24 from two alternating fresh starts per capacity.')

fig, axes = plt.subplots(1,2,figsize=(12,6.5))
fig.subplots_adjust(left=.09,right=.96,top=.75,bottom=.24,wspace=.35)
fig.suptitle('Atomic trades GPU residency for host backing',x=.08,y=.91,ha='left',fontsize=22,weight='bold')
reserves=[256,512,1024]
# Reported pinned-host allocations are engine log values, not total RAM usage.
host=[13.9,13.8,14.3]
hot=[3.75,3.62,3.12]
labels=['256 MiB','512 MiB','1,024 MiB']
for ax,values,color,title in [(axes[0],hot,'#287d87','Retained hot experts · GiB in VRAM'),(axes[1],host,'#dd7544','Pinned cold experts · GiB in host RAM')]:
    ax.bar(range(3),values,color=color,width=.55)
    for i,value in enumerate(values):ax.text(i,value+.15,f'{value:g}',ha='center',weight='bold')
    ax.set_xticks(range(3),labels);ax.set_xlabel('Requested VRAM reserve');ax.set_title(title,fontsize=12)
    ax.set_ylim(0,5 if values is hot else 17);ax.yaxis.grid(True,alpha=.15);ax.set_axisbelow(True)
finish(fig,'memory-tradeoff','64K, MTP2, eight threads. Source: round-05 reserve sweep and engine logs; n=12 requests per setting.\nHost allocations are intentional. Larger reserves left fewer experts on GPU; sampled speed was not monotonic.')
print('Rendered 3 PNGs and 3 SVGs')
