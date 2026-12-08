#!/usr/bin/env python3
import os
import pathlib, subprocess, sys
ROOT=pathlib.Path(__file__).resolve().parent; RUNNER=ROOT/'run_round03.py'; LOG=ROOT/'results/round-03/fine-sweep.log'
def ov(k):
    cpu=[f'blk\\.{i}\\.ffn_.*_exps=CPU' for i in range(40-k)]
    gpu=[f'blk\\.{i}\\.ffn_.*_exps=CUDA0' for i in range(40-k,40)]
    cpu.append('blk\\.40\\.ffn_.*_exps=CPU'); return ','.join(cpu+gpu)
def main():
    port=8310; cases=[]
    for ctx,ks in ((65536,range(5,11)),(131072,range(2,8))):
        for k in ks:
            for mtp in (False,True): cases.append((ctx,k,mtp))
    with LOG.open('a',encoding='utf-8') as log:
        for ctx,k,mtp in cases:
            label=f'fine-k{k}-ctx{ctx}-mtp{int(mtp)}'; o=ov(k)
            cmd=[sys.executable,str(RUNNER),'--ctx',str(ctx),'--label',label,'--threads','8','--override',o,'--windows-sample','--port',str(port)]
            if mtp: cmd += ['--mtp','--override-draft',o]
            log.write('START '+' '.join(cmd)+'\n');log.flush();r=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT);log.write(f'END {label} exit={r.returncode}\n');log.flush();port+=1
if __name__=='__main__': main()
