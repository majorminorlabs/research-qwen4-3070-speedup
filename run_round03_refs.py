#!/usr/bin/env python3
import os
import pathlib, subprocess, sys
ROOT=pathlib.Path(__file__).resolve().parent
RUNNER=ROOT/'run_round03.py'
def split_override(k):
    cpu=[f'blk\\.{i}\\.ffn_.*_exps=CPU' for i in range(40-k)]
    gpu=[f'blk\\.{i}\\.ffn_.*_exps=CUDA0' for i in range(40-k,40)]
    cpu.append('blk\\.40\\.ffn_.*_exps=CPU')
    return ','.join(cpu+gpu)
def main():
    cells=[(65536,True,8,'ref-64k-mtp1-k8',8300),(131072,True,4,'ref-128k-mtp1-k4',8301)]
    with (ROOT/'results/round-03/reference.log').open('a',encoding='utf-8') as log:
        for ctx,mtp,k,label,port in cells:
            ov=split_override(k); cmd=[sys.executable,str(RUNNER),'--ctx',str(ctx),'--label',label,'--threads','8','--override',ov,'--windows-sample','--port',str(port),'--mtp','--override-draft',ov]
            log.write('START '+' '.join(cmd)+'\n');log.flush();r=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT);log.write(f'END {label} exit={r.returncode}\n');log.flush()
if __name__=='__main__': main()
