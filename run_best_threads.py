#!/usr/bin/env python3
"""Run explicit thread-count checks on the best round-02 split per cell."""
import os
import pathlib, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parent
RUNNER = ROOT / "run_round02.py"
LOG = ROOT / "results" / "round-02" / "threads.log"

def split_override(k):
    cpu = [f"blk\\.{i}\\.ffn_.*_exps=CPU" for i in range(40-k)]
    gpu = [f"blk\\.{i}\\.ffn_.*_exps=CUDA0" for i in range(40-k, 40)]
    cpu.append("blk\\.40\\.ffn_.*_exps=CPU")
    return ",".join(cpu + gpu)

def main():
    # Best default-thread split found by the completed sweep:
    # 64K off/on: k=8; 128K off/on: k=4.
    cells = [(65536, False, 8), (65536, True, 8),
             (131072, False, 4), (131072, True, 4)]
    port = 8120
    with LOG.open("a", encoding="utf-8") as out:
        for ctx, mtp, k in cells:
            ov = split_override(k)
            for threads in (8, 16):
                label = f"best-k{k}-ctx{ctx}-mtp{int(mtp)}-t{threads}"
                cmd = [sys.executable, str(RUNNER), "--ctx", str(ctx),
                       "--label", label, "--threads", str(threads),
                       "--override", ov, "--port", str(port)]
                if mtp:
                    cmd += ["--mtp", "--override-draft", ov]
                out.write("START " + " ".join(cmd) + "\n"); out.flush()
                r = subprocess.run(cmd, cwd=ROOT, stdout=out,
                                    stderr=subprocess.STDOUT)
                out.write(f"END {label} exit={r.returncode}\n"); out.flush()
                port += 1

if __name__ == "__main__":
    main()
