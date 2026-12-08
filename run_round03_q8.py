#!/usr/bin/env python3
import os
import pathlib,subprocess,sys
ROOT=pathlib.Path(__file__).resolve().parent;RUNNER=ROOT/'run_round03.py';LOG=ROOT/'results/round-03/q8-sweep.log'
def ov(k):
    cpu=[f'blk\\.{i}\\.ffn_.*_exps=CPU' for i in range(40-k)];gpu=[f'blk\\.{i}\\.ffn_.*_exps=CUDA0' for i in range(40-k,40)];cpu.append('blk\\.40\\.ffn_.*_exps=CPU');return ','.join(cpu+gpu)
def main():
    cases=[(65536,False,[9,10,11]),(65536,True,[7,8,9,10,11]),(131072,False,[6,7,8,9]),(131072,True,[4,5,6,7,8])]
    port=8400
    with LOG.open('a',encoding='utf-8') as log:
        for ctx,mtp,ks in cases:
            for k in ks:
                label=f'q8-k{k}-ctx{ctx}-mtp{int(mtp)}';o=ov(k);cmd=[sys.executable,str(RUNNER),'--ctx',str(ctx),'--label',label,'--threads','8','--override',o,'--windows-sample','--port',str(port),'--ctk','q8_0','--ctv','q8_0']
                if mtp:cmd += ['--mtp','--override-draft',o,'--ctkd','q8_0','--ctvd','q8_0']
                log.write('START '+' '.join(cmd)+'\n');log.flush();r=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT);log.write(f'END {label} exit={r.returncode}\n');log.flush();port+=1
if __name__=='__main__':main()
