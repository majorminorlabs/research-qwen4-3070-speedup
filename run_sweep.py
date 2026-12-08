#!/usr/bin/env python3
"""Run round-02 lever-1 cells sequentially; never writes results/baseline."""
import os
import pathlib, subprocess, sys, time

ROOT = pathlib.Path(__file__).resolve().parent
RUNNER = ROOT / "run_round02.py"
LOG = ROOT / "results" / "round-02" / "sweep.log"

def split_override(k):
    # Keep the last k repeating layers (36..39 for k=4, etc.) on CUDA0.
    cpu = [f"blk\\.{i}\\.ffn_.*_exps=CPU" for i in range(40-k)]
    gpu = [f"blk\\.{i}\\.ffn_.*_exps=CUDA0" for i in range(40-k, 40)]
    cpu.append("blk\\.40\\.ffn_.*_exps=CPU")
    return ",".join(cpu + gpu)

def main():
    out = LOG.open("a", encoding="utf-8")
    port = 8093
    cells = []
    for k in (0, 4, 8, 12, 16):
        ov = split_override(k)
        for ctx in (65536, 131072):
            for mtp in (False, True):
                label = f"ot-k{k}-ctx{ctx}-mtp{int(mtp)}"
                if label == "ot-k0-ctx65536-mtp0" and (ROOT / "results/round-02/cells/ot-allcpu-64k-mtp0/summary.json").exists():
                    out.write(f"SKIP {label}: reuse ot-allcpu-64k-mtp0\n"); out.flush(); continue
                cells.append((label, ctx, mtp, ov))
    for label, ctx, mtp, ov in cells:
        cmd=[sys.executable, str(RUNNER), "--ctx", str(ctx), "--label", label, "--override", ov, "--port", str(port)]
        if mtp:
            cmd += ["--mtp", "--override-draft", ov]
        out.write("START " + " ".join(cmd) + "\n"); out.flush()
        r=subprocess.run(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
        out.write(f"END {label} exit={r.returncode}\n"); out.flush()
        port += 1
    out.close()

if __name__ == "__main__": main()
