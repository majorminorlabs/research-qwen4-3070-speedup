#!/usr/bin/env python3
"""Round-03 frozen harness: placement, KV, batch, and Windows memory samples."""
import argparse, hashlib, json, os, pathlib, signal, subprocess, sys, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
OUTROOT = ROOT / "results" / "round-03"
MODEL = os.environ.get("QWEN_MODEL", "/opt/qwen4/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
SERVER = os.environ.get("LLAMA_SERVER", "/opt/qwen4/llama-bin/llama-b13041/llama-server")
CUDA_LIB = os.environ.get("QWEN_CUDA_LIB", "/opt/qwen4/llama-bin/llama-b13041:/opt/qwen4/llama-bin/llama-b13041/cudart-llama-b13041-bin-ubuntu-cuda-12.8-x64")
PROMPTS = ROOT / "PROMPTS.jsonl"

def get_json(url, body=None, timeout=900):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def smi_sample():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=timestamp,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"], text=True, stderr=subprocess.DEVNULL).strip()
        return out.splitlines()[0] if out else ""
    except Exception:
        return ""

def rss_kib(pid):
    try: return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip())
    except Exception: return 0

def windows_gpu_memory():
    ps = r'''$paths=@("\GPU Adapter Memory(*)\Dedicated Usage","\GPU Adapter Memory(*)\Shared Usage","\GPU Adapter Memory(*)\Total Committed"); $x=Get-Counter -Counter $paths -ErrorAction SilentlyContinue; $rows=@($x.CounterSamples | ForEach-Object {[pscustomobject]@{path=$_.Path;value=$_.CookedValue}}); [pscustomobject]@{utc=(Get-Date).ToUniversalTime().ToString("o");counters=$rows} | ConvertTo-Json -Compress -Depth 5'''
    try:
        p = subprocess.run(["powershell.exe", "-NoLogo", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=20)
        line = next((x for x in reversed(p.stdout.splitlines()) if x.strip().startswith("{")), "")
        return json.loads(line) if line else {"error": p.stderr.strip() or "no counter output"}
    except Exception as e: return {"error": repr(e)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, required=True, choices=[65536, 131072])
    ap.add_argument("--mtp", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--label", required=True)
    ap.add_argument("--override", default="")
    ap.add_argument("--override-draft", default="")
    ap.add_argument("--port", type=int, default=8200)
    ap.add_argument("--windows-sample", action="store_true")
    ap.add_argument("--ctk", default="f16")
    ap.add_argument("--ctv", default="f16")
    ap.add_argument("--ctkd", default="")
    ap.add_argument("--ctvd", default="")
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--ubatch", type=int, default=0)
    args = ap.parse_args()
    out = OUTROOT / "cells" / args.label
    out.mkdir(parents=True, exist_ok=True)
    prompt_sha = hashlib.sha256(PROMPTS.read_bytes()).hexdigest()
    prompts = [json.loads(x) for x in PROMPTS.read_text().splitlines() if x.strip()]
    cmd = [SERVER, "-m", MODEL, "-a", "qwen4-35b-a3b", "-ngl", "99", "-fa", "on", "-c", str(args.ctx),
           "-ctk", args.ctk, "-ctv", args.ctv, "--parallel", "1", "--fit", "off", "--n-cpu-moe", "0",
           "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0", "--host", "127.0.0.1",
           "--port", str(args.port), "--verbose"]
    if args.threads: cmd += ["-t", str(args.threads), "-tb", str(args.threads)]
    if args.batch: cmd += ["-b", str(args.batch)]
    if args.ubatch: cmd += ["-ub", str(args.ubatch)]
    if args.override: cmd += ["-ot", args.override]
    if args.mtp:
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]
        if args.override_draft: cmd += ["-otd", args.override_draft]
        if args.ctkd: cmd += ["-ctkd", args.ctkd]
        if args.ctvd: cmd += ["-ctvd", args.ctvd]
    (out / "command.json").write_text(json.dumps({"argv":cmd,"prompt_sha256":prompt_sha,"seed":42,"request_temperature":0,"request_top_k":1,"max_tokens":256,"windows_gpu_sampling":args.windows_sample}, indent=2)+"\n")
    logf=(out/"server.log").open("w",encoding="utf-8"); mon=(out/"monitor.csv").open("w",encoding="utf-8"); mon.write("epoch_utc,gpu_sample,server_rss_kib\n")
    wmon=(out/"windows-gpu-memory.jsonl").open("w",encoding="utf-8") if args.windows_sample else None
    env=os.environ.copy(); env["LD_LIBRARY_PATH"]=CUDA_LIB+((':'+env["LD_LIBRARY_PATH"]) if env.get("LD_LIBRARY_PATH") else '')
    proc=subprocess.Popen(cmd,stdout=logf,stderr=subprocess.STDOUT,start_new_session=True,env=env)
    url=f"http://127.0.0.1:{args.port}"; peak_gpu=0; peak_rss=0; results=[]; status="error"; health=False; last_wsample=0.0
    def sample():
        nonlocal peak_gpu, peak_rss, last_wsample
        gs=smi_sample(); rk=rss_kib(proc.pid)
        try: peak_gpu=max(peak_gpu,int(gs.split(',')[1].strip()))
        except Exception: pass
        peak_rss=max(peak_rss,rk); mon.write(f"{time.time():.3f},{gs},{rk}\n"); mon.flush()
        if wmon and (last_wsample == 0.0 or time.time() - last_wsample >= 5.0):
            wmon.write(json.dumps(windows_gpu_memory(),ensure_ascii=False)+"\n"); wmon.flush(); last_wsample=time.time()
    try:
        start=time.time()
        while time.time()-start<900:
            if proc.poll() is not None: break
            sample()
            try: get_json(url+"/health",timeout=3); health=True; break
            except Exception: time.sleep(1)
        if not health: raise RuntimeError(f"server did not become healthy; exit={proc.poll()}")
        warm={"messages":[{"role":"user","content":"Reply with only OK."}],"max_tokens":16,"temperature":0,"top_k":1,"seed":42,"stream":False}
        try: get_json(url+"/v1/chat/completions",warm,timeout=900)
        except Exception: pass
        for prompt in prompts:
            body={k:v for k,v in prompt.items() if k in ("messages","tools")}; body.update({"max_tokens":256,"temperature":0,"top_k":1,"seed":42,"stream":False})
            for run in range(1,4):
                try:
                    resp=get_json(url+"/v1/chat/completions",body,timeout=900); t=resp.get("timings",{})
                    row={"prompt_id":prompt["id"],"kind":prompt["kind"],"run":run,"ctx":args.ctx,"mtp":args.mtp,"threads":args.threads or "default","label":args.label,"prompt_sha256":prompt_sha,"prompt_n":t.get("prompt_n"),"prompt_per_second":t.get("prompt_per_second"),"predicted_n":t.get("predicted_n"),"predicted_per_second":t.get("predicted_per_second"),"draft_n":t.get("draft_n"),"draft_n_accepted":t.get("draft_n_accepted"),"finish_reason":(resp.get("choices") or [{}])[0].get("finish_reason")}
                    results.append(row)
                    with (out/"requests.jsonl").open("a",encoding="utf-8") as f: f.write(json.dumps({"row":row,"response":resp},ensure_ascii=False)+"\n")
                except Exception as e: results.append({"prompt_id":prompt["id"],"run":run,"error":repr(e)})
                sample()
        status="ok"
    except Exception as e: status="error: "+repr(e)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid,signal.SIGTERM)
            try: proc.wait(timeout=20)
            except subprocess.TimeoutExpired: os.killpg(proc.pid,signal.SIGKILL); proc.wait()
        mon.close(); logf.close()
        if wmon: wmon.close()
    summary={"tag":args.label,"ctx":args.ctx,"mtp":args.mtp,"threads":args.threads or "default","override":args.override,"override_draft":args.override_draft,"ctk":args.ctk,"ctv":args.ctv,"ctkd":args.ctkd,"ctvd":args.ctvd,"batch":args.batch or "default","ubatch":args.ubatch or "default","prompt_sha256":prompt_sha,"status":status,"server_exit_code":proc.returncode,"peak_gpu_used_mib_sampled":peak_gpu,"peak_server_rss_kib_sampled":peak_rss,"results":results}
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n"); print(json.dumps({k:summary[k] for k in ("tag","status","server_exit_code","peak_gpu_used_mib_sampled","peak_server_rss_kib_sampled")},indent=2)); return 0 if status=="ok" else 2
if __name__ == "__main__": sys.exit(main())
