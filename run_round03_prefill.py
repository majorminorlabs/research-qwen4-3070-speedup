#!/usr/bin/env python3
import os
import pathlib,subprocess,sys
ROOT=pathlib.Path(__file__).resolve().parent;RUNNER=ROOT/'run_round03.py';LOG=ROOT/'results/round-03/prefill.log'
def ov(k):
    cpu=[f'blk\\.{i}\\.ffn_.*_exps=CPU' for i in range(40-k)];gpu=[f'blk\\.{i}\\.ffn_.*_exps=CUDA0' for i in range(40-k,40)];cpu.append('blk\\.40\\.ffn_.*_exps=CPU');return ','.join(cpu+gpu)
def main():
    o=ov(10);port=8500
    with LOG.open('a',encoding='utf-8') as log:
        for ub in (512,1024,2048):
            label=f'prefill-q8-k10-ctx65536-mtp1-b{ub}-ub{ub}';cmd=[sys.executable,str(RUNNER),'--ctx','65536','--label',label,'--threads','8','--override',o,'--override-draft',o,'--windows-sample','--port',str(port),'--mtp','--ctk','q8_0','--ctv','q8_0','--ctkd','q8_0','--ctvd','q8_0','--batch',str(ub),'--ubatch',str(ub)]
            log.write('START '+' '.join(cmd)+'\n');log.flush();r=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT);log.write(f'END {label} exit={r.returncode}\n');log.flush();port+=1
if __name__=='__main__':main()
