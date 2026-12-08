#!/usr/bin/env python3
"""Record Atomic/PolyStrata hot-expert placement at several VRAM reserves."""
import os
import json, pathlib, re, subprocess, time

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "results/round-04-atomic/budget-curve"
OUT.mkdir(parents=True, exist_ok=True)
BIN = os.environ.get("ATOMIC_BINARY", "/workspace/qwen4-3070-speedup/results/round-04-atomic/engine/atomic-engine-0.1.66-linux-x86_64-cuda13/strata-poly")
MODEL = os.environ.get("QWEN_MODEL", "/opt/qwen4/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")

rows = []
for reserve in (256, 512, 768, 1024):
    out = OUT / f"reserve-{reserve}.log"
    cmd = [BIN, "--serve", "--model", MODEL, "--max-context", "65536", "--kv", "fp16",
           "--lookup", "0", "--ple-io", "mmap", "--conversation-cache-mib", "0",
           "--window", "1", "--no-draft", "--threads", "8", "--vram-reserve-mib", str(reserve)]
    env = dict(__import__("os").environ, LD_LIBRARY_PATH="/workspace/qwen4-3070-speedup/results/round-04-atomic/engine/atomic-engine-0.1.66-linux-x86_64-cuda13")
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True)
    lines = []
    ready = False
    deadline = time.time() + 300
    while time.time() < deadline:
        line = p.stdout.readline()
        if not line:
            break
        lines.append(line)
        if "ready for requests" in line.lower():
            ready = True
            break
    if ready and p.poll() is None:
        p.stdin.write("QUIT\n"); p.stdin.flush()
    try:
        rest, _ = p.communicate(timeout=30)
        lines.extend(rest.splitlines(True))
    except subprocess.TimeoutExpired:
        p.kill(); rest, _ = p.communicate(); lines.extend(rest.splitlines(True))
    out.write_text("".join(lines), encoding="utf-8")
    text = "".join(lines)
    m = re.search(r"loaded in [^;]+; (\d+) of (\d+) routed experts in VRAM \(([^)]+)\)", text)
    rows.append({"reserve_mib": reserve, "ready": ready, "returncode": p.returncode,
                 "experts_in_vram": int(m.group(1)) if m else None,
                 "experts_total": int(m.group(2)) if m else None,
                 "expert_vram": m.group(3) if m else None})
(OUT / "summary.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
print(json.dumps(rows, indent=2))
