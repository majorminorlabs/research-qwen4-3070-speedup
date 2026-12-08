#!/usr/bin/env python3
"""Run one frozen baseline cell and preserve raw evidence."""
import argparse, hashlib, json, os, pathlib, signal, subprocess, sys, time, urllib.error, urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
WSL_MODEL = os.environ.get("QWEN_MODEL", "/opt/qwen4/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
WSL_SERVER = os.environ.get("LLAMA_SERVER", "/opt/qwen4/llama-bin/llama-b13041/llama-server")
CUDA_LIB = os.environ.get("QWEN_CUDA_LIB", "/opt/qwen4/llama-bin/llama-b13041:/opt/qwen4/llama-bin/llama-b13041/cudart-llama-b13041-bin-ubuntu-cuda-12.8-x64")
PORT = 8091

def get_json(url, body=None, timeout=900):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def gpu_sample():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=timestamp,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"], text=True, stderr=subprocess.DEVNULL).strip()
        return out.splitlines()[0] if out else ""
    except Exception:
        return ""

def rss_kib(pid):
    try:
        return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip())
    except Exception:
        return 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, required=True, choices=[65536, 131072])
    ap.add_argument("--mtp", action="store_true")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    tag = f"ctx{args.ctx}-mtp{int(args.mtp)}{('-' + args.label) if args.label else ''}"
    out = ROOT / "results" / "baseline" / tag
    out.mkdir(parents=True, exist_ok=True)
    prompts_path = ROOT / "PROMPTS.jsonl"
    prompt_sha = hashlib.sha256(prompts_path.read_bytes()).hexdigest()
    prompts = [json.loads(line) for line in prompts_path.read_text().splitlines() if line.strip()]
    base = [WSL_SERVER, "-m", WSL_MODEL, "-a", "qwen4-35b-a3b", "-ngl", "99", "-fa", "on",
            "-c", str(args.ctx), "-ctk", "f16", "-ctv", "f16", "--parallel", "1", "--fit", "off",
            "--n-cpu-moe", "0", "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0",
            "--host", "127.0.0.1", "--port", str(args.port), "--verbose"]
    if args.mtp:
        base += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]
    (out / "command.json").write_text(json.dumps({"argv": base, "prompt_sha256": prompt_sha,
        "seed": 42, "request_temperature": 0, "request_top_k": 1, "max_tokens": 256}, indent=2) + "\n")
    logf = (out / "server.log").open("w", encoding="utf-8")
    mon = (out / "monitor.csv").open("w", encoding="utf-8")
    mon.write("utc,gpu_sample,server_rss_kib\n")
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = CUDA_LIB + ((":" + env["LD_LIBRARY_PATH"]) if env.get("LD_LIBRARY_PATH") else "")
    proc = subprocess.Popen(base, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True, env=env)
    url = f"http://127.0.0.1:{args.port}"
    peak_gpu = 0
    peak_rss = 0
    samples = []
    start = time.time()
    health_ok = False
    try:
        while time.time() - start < 900:
            if proc.poll() is not None:
                break
            gs = gpu_sample(); rk = rss_kib(proc.pid)
            if gs:
                try: peak_gpu = max(peak_gpu, int(gs.split(",")[1].strip()))
                except Exception: pass
            peak_rss = max(peak_rss, rk); samples.append((time.time(), gs, rk))
            mon.write(f"{time.time():.3f},{gs},{rk}\n"); mon.flush()
            try:
                get_json(url + "/health", timeout=3); health_ok = True; break
            except Exception: time.sleep(1)
        if not health_ok:
            raise RuntimeError(f"server did not become healthy; exit={proc.poll()}")
        results = []
        warm = {"messages": [{"role": "user", "content": "Reply with only OK."}],
                "max_tokens": 16, "temperature": 0, "top_k": 1, "seed": 42, "stream": False}
        try: get_json(url + "/v1/chat/completions", warm, timeout=900)
        except Exception: pass
        for prompt in prompts:
            body = {k: v for k, v in prompt.items() if k in ("messages", "tools")}
            body.update({"max_tokens": 256, "temperature": 0, "top_k": 1, "seed": 42, "stream": False})
            for run in range(1, args.runs + 1):
                try:
                    response = get_json(url + "/v1/chat/completions", body, timeout=900)
                    timings = response.get("timings", {})
                    row = {"prompt_id": prompt["id"], "kind": prompt["kind"], "run": run,
                           "ctx": args.ctx, "mtp": args.mtp, "prompt_sha256": prompt_sha,
                           "prompt_n": timings.get("prompt_n"), "prompt_per_second": timings.get("prompt_per_second"),
                           "predicted_n": timings.get("predicted_n"), "predicted_per_second": timings.get("predicted_per_second"),
                           "draft_n": timings.get("draft_n"), "draft_n_accepted": timings.get("draft_n_accepted"),
                           "finish_reason": (response.get("choices") or [{}])[0].get("finish_reason")}
                    results.append(row)
                    with (out / "requests.jsonl").open("a", encoding="utf-8") as f:
                        f.write(json.dumps({"row": row, "response": response}, ensure_ascii=False) + "\n")
                except Exception as e:
                    results.append({"prompt_id": prompt["id"], "run": run, "error": repr(e)})
                gs = gpu_sample(); rk = rss_kib(proc.pid)
                if gs:
                    try: peak_gpu = max(peak_gpu, int(gs.split(",")[1].strip()))
                    except Exception: pass
                peak_rss = max(peak_rss, rk); mon.write(f"{time.time():.3f},{gs},{rk}\n"); mon.flush()
        status = "ok"
    except Exception as e:
        status = "error: " + repr(e)
        results = locals().get("results", [])
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try: proc.wait(timeout=20)
            except subprocess.TimeoutExpired: os.killpg(proc.pid, signal.SIGKILL); proc.wait()
        mon.close(); logf.close()
    meta = {"tag": tag, "ctx": args.ctx, "mtp": args.mtp, "runs_per_prompt": args.runs,
            "prompt_sha256": prompt_sha, "status": status, "server_exit_code": proc.returncode,
            "peak_gpu_used_mib_sampled": peak_gpu, "peak_server_rss_kib_sampled": peak_rss,
            "results": results}
    (out / "summary.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: meta[k] for k in ("tag", "status", "server_exit_code", "peak_gpu_used_mib_sampled", "peak_server_rss_kib_sampled")}, indent=2))
    if status != "ok": return 2

if __name__ == "__main__": sys.exit(main())
