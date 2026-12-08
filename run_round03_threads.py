#!/usr/bin/env python3
import os
import pathlib,subprocess,sys
ROOT=pathlib.Path(__file__).resolve().parent; RUNNER=ROOT/'run_round03.py'; LOG=ROOT/'results/round-03/threads.log'
def ov(k):
    cpu=[f'blk\\.{i}\\.ffn_.*_exps=CPU' for i in range(40-k)];gpu=[f'blk\\.{i}\\.ffn_.*_exps=CUDA0' for i in range(40-k,40)];cpu.append('blk\\.40\\.ffn_.*_exps=CPU');return ','.join(cpu+gpu)
def main():
    cells=[(65536,False,9),(65536,True,7),(131072,False,6),(131072,True,4)];port=8350
    with LOG.open('a',encoding='utf-8') as log:
        for ctx,mtp,k in cells:
            o=ov(k)
            for t in (6,7):
                label=f'best-k{k}-ctx{ctx}-mtp{int(mtp)}-t{t}';cmd=[sys.executable,str(RUNNER),'--ctx',str(ctx),'--label',label,'--threads',str(t),'--override',o,'--windows-sample','--port',str(port)]
                if mtp:cmd += ['--mtp','--override-draft',o]
                log.write('START '+' '.join(cmd)+'\n');log.flush();r=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT);log.write(f'END {label} exit={r.returncode}\n');log.flush();port+=1
if __name__=='__main__':main()
