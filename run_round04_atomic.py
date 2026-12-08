#!/usr/bin/env python3
"""Atomic Chat engine arm for the frozen Qwen4 comparison harness."""
import argparse
import hashlib
import json
import os
import pathlib
import signal
import statistics
import subprocess
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
OUTROOT = ROOT / "results" / "round-04-atomic"
PROMPTS = ROOT / "PROMPTS.jsonl"
MODEL = os.environ.get("QWEN_MODEL", "/opt/qwen4/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
SRC = os.environ.get("ATOMIC_SOURCE", "/workspace/qwen4-3070-speedup/results/round-04-atomic/engine/atomic-engine-src/terminal")
ENGINE = os.environ.get("ATOMIC_ENGINE", "/workspace/qwen4-3070-speedup/results/round-04-atomic/engine/atomic-engine-0.1.66-linux-x86_64-cuda13")
TOKENIZER = os.environ.get("ATOMIC_TOKENIZER", "/workspace/qwen4-3070-speedup/results/round-04-atomic/engine/ud-tokenizer/tokenizer")
PYLIBS = os.environ.get("ATOMIC_PYLIBS", "/workspace/qwen4-3070-speedup/results/round-04-atomic/engine/pylibs")


def get_json(url, body=None, timeout=900):
    data = json.dumps(body, ensure_ascii=False).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def smi_sample():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=timestamp,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"], text=True, stderr=subprocess.DEVNULL)
        return out.strip().splitlines()[0] if out.strip() else ""
    except Exception:
        return ""


def rss_kib(pid):
    """Sum the API server and its native engine child process tree."""
    try:
        out = subprocess.check_output(["ps", "-eo", "pid=,ppid=,rss="], text=True)
        rows = {}
        for line in out.splitlines():
            p = line.split()
            if len(p) == 3:
                rows[int(p[0])] = (int(p[1]), int(p[2]))
        keep = {pid}
        changed = True
        while changed:
            changed = False
            for child, (parent, _rss) in rows.items():
                if parent in keep and child not in keep:
                    keep.add(child); changed = True
        return sum(rows[p][1] for p in keep if p in rows)
    except Exception:
        return 0


def windows_gpu_memory():
    ps = r'''$paths=@("\GPU Adapter Memory(*)\Dedicated Usage","\GPU Adapter Memory(*)\Shared Usage","\GPU Adapter Memory(*)\Total Committed"); $x=Get-Counter -Counter $paths -ErrorAction SilentlyContinue; $rows=@($x.CounterSamples | ForEach-Object {[pscustomobject]@{path=$_.Path;value=$_.CookedValue}}); [pscustomobject]@{utc=(Get-Date).ToUniversalTime().ToString("o");counters=$rows} | ConvertTo-Json -Compress -Depth 5'''
    try:
        p = subprocess.run(["powershell.exe", "-NoLogo", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=20)
        line = next((x for x in reversed(p.stdout.splitlines()) if x.strip().startswith("{")), "")
        return json.loads(line) if line else {"error": p.stderr.strip() or "no counter output"}
    except Exception as e:
        return {"error": repr(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, required=True, choices=[65536, 131072])
    ap.add_argument("--label", required=True)
    ap.add_argument("--mode", choices=["off", "hot", "mtp2", "mtp3"], default="hot")
    ap.add_argument("--kv", choices=["fp16", "q8_0"], default="fp16")
    ap.add_argument("--threads", type=int, default=0, help="0 leaves Atomic's default")
    ap.add_argument("--reserve", type=int, default=-1, help="negative leaves Atomic's default")
    ap.add_argument("--prompt-batch", type=int, default=0)
    ap.add_argument("--stage-mib", type=int, default=0)
    ap.add_argument("--stage-ahead", type=int, default=0)
    ap.add_argument("--port", type=int, default=19080)
    args = ap.parse_args()
    out = OUTROOT / "cells" / args.label
    out.mkdir(parents=True, exist_ok=True)
    prompt_sha = hashlib.sha256(PROMPTS.read_bytes()).hexdigest()
    prompts = [json.loads(x) for x in PROMPTS.read_text(encoding="utf-8").splitlines() if x.strip()]
    if prompt_sha != "f6adc4af85b5c248c0992e087fbbc704d0409e91eede869d01374e6b7541d560":
        raise SystemExit(f"unexpected prompt hash: {prompt_sha}")
    mode_window = {"off": "1", "hot": "1", "mtp2": "2", "mtp3": "3"}[args.mode]
    engine_args = ["--model", MODEL, "--max-context", str(args.ctx), "--kv", args.kv,
                   "--lookup", "0", "--ple-io", "mmap", "--conversation-cache-mib", "0",
                   "--window", mode_window]
    if args.threads > 0:
        engine_args += ["--threads", str(args.threads)]
    if args.reserve >= 0:
        engine_args += ["--vram-reserve-mib", str(args.reserve)]
    if args.prompt_batch > 0:
        engine_args += ["--prompt-batch", str(args.prompt_batch)]
    if args.stage_mib > 0:
        engine_args += ["--stage-mib", str(args.stage_mib)]
    if args.stage_ahead > 0:
        engine_args += ["--stage-ahead", str(args.stage_ahead)]
    if args.mode in ("off", "hot"):
        engine_args += ["--no-draft"]
    else:
        engine_args += ["--qwen4-mtp"]
    if args.mode == "off":
        engine_args += ["--no-gpu-experts"]
    config = {
        "exe": ENGINE + "/strata-poly", "args": engine_args,
        "cwd": ENGINE, "tokenizer": TOKENIZER,
        "model_name": "qwen4-35b-a3b-atomic", "parallel": 1,
        "log": str(out / "engine.log"), "lib_dirs": [ENGINE], "backend": "cuda",
        "env": {"STRATA_OFFLINE": "1"},
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (out / "command.json").write_text(json.dumps({
        "server": ["python3", "-u", "serve/server.py", "--engine", "strata", "--config", str(out / "config.json"),
                   "--host", "127.0.0.1", "--port", args.port, "--offline"],
        "engine_args": engine_args, "prompt_sha256": prompt_sha, "seed": 42,
        "request_temperature": 0, "request_top_k": 1, "max_tokens": 256,
        "windows_gpu_sampling": True,
    }, indent=2) + "\n", encoding="utf-8")
    logf = (out / "server.log").open("w", encoding="utf-8")
    mon = (out / "monitor.csv").open("w", encoding="utf-8")
    mon.write("epoch_utc,gpu_sample,server_rss_kib\n")
    wmon = (out / "windows-gpu-memory.jsonl").open("w", encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = PYLIBS + ":" + SRC + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.Popen(["python3", "-u", "serve/server.py", "--engine", "strata", "--config", str(out / "config.json"),
                             "--host", "127.0.0.1", "--port", str(args.port), "--offline"],
                            cwd=SRC, stdout=logf, stderr=subprocess.STDOUT,
                            start_new_session=True, env=env, text=True)
    url = f"http://127.0.0.1:{args.port}"
    peak_gpu = peak_rss = 0
    results = []
    status = "error"
    last_wsample = 0.0

    def sample(force=False):
        nonlocal peak_gpu, peak_rss, last_wsample
        gs = smi_sample()
        rk = rss_kib(proc.pid)
        try:
            peak_gpu = max(peak_gpu, int(gs.split(",")[1].strip()))
        except Exception:
            pass
        peak_rss = max(peak_rss, rk)
        mon.write(f"{time.time():.3f},{gs},{rk}\n")
        mon.flush()
        now = time.time()
        if force or now - last_wsample >= 5.0:
            wmon.write(json.dumps(windows_gpu_memory(), ensure_ascii=False) + "\n")
            wmon.flush()
            last_wsample = now

    try:
        deadline = time.time() + 1200
        while time.time() < deadline and proc.poll() is None:
            sample()
            try:
                get_json(url + "/health", timeout=3)
                break
            except Exception:
                time.sleep(1)
        else:
            raise RuntimeError(f"server did not become healthy; exit={proc.poll()}")
        warm = {"messages": [{"role": "user", "content": "Reply with only OK."}], "max_tokens": 16,
                "temperature": 0, "top_k": 1, "seed": 42, "stream": False}
        try:
            get_json(url + "/v1/chat/completions", warm, timeout=1200)
        except Exception:
            pass
        for prompt in prompts:
            body = {k: v for k, v in prompt.items() if k in ("messages", "tools")}
            body.update({"max_tokens": 256, "temperature": 0, "top_k": 1, "seed": 42, "stream": False})
            for run in range(1, 4):
                t0 = time.time()
                try:
                    resp = get_json(url + "/v1/chat/completions", body, timeout=1200)
                    t = resp.get("timings", {})
                    row = {"prompt_id": prompt["id"], "kind": prompt["kind"], "run": run,
                           "ctx": args.ctx, "mode": args.mode, "kv": args.kv, "threads": args.threads,
                           "reserve": args.reserve, "prompt_batch": args.prompt_batch or "auto",
                           "stage_mib": args.stage_mib or "default", "stage_ahead": args.stage_ahead or "default",
                           "prompt_sha256": prompt_sha,
                           "prompt_n": t.get("prompt_n"), "prompt_per_second": t.get("prompt_per_second"),
                           "predicted_n": t.get("predicted_n"), "predicted_per_second": t.get("predicted_per_second"),
                           "draft_n": t.get("draft_n"), "draft_n_accepted": t.get("draft_n_accepted"),
                           "wall_s": round(time.time() - t0, 3),
                           "finish_reason": (resp.get("choices") or [{}])[0].get("finish_reason")}
                    results.append(row)
                    with (out / "requests.jsonl").open("a", encoding="utf-8") as f:
                        f.write(json.dumps({"row": row, "response": resp}, ensure_ascii=False) + "\n")
                except Exception as e:
                    results.append({"prompt_id": prompt["id"], "run": run, "error": repr(e)})
                sample()
        status = "ok"
    except Exception as e:
        status = "error: " + repr(e)
    finally:
        sample(force=True)
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        mon.close(); logf.close(); wmon.close()
    summary = {"tag": args.label, "ctx": args.ctx, "mode": args.mode, "kv": args.kv,
               "threads": args.threads, "reserve": args.reserve, "prompt_batch": args.prompt_batch or "auto",
               "stage_mib": args.stage_mib or "default", "stage_ahead": args.stage_ahead or "default",
               "prompt_sha256": prompt_sha,
               "status": status, "server_exit_code": proc.returncode,
               "peak_gpu_used_mib_sampled": peak_gpu, "peak_server_rss_kib_sampled": peak_rss,
               "results": results}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("tag", "status", "server_exit_code", "peak_gpu_used_mib_sampled", "peak_server_rss_kib_sampled")}, indent=2))
    return 0 if status == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
