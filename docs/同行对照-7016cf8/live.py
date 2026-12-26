"""Real 4-GPU request replay. Serve until RGBA reaches host. No sockets."""
import ctypes as c
import gzip
import csv
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter_ns as ns, sleep
import subprocess
from layouts import (G,B,CAP,T,SCENARIOS,METHODS,ROOT,capacity,targets,traces,layout,
                     write_csv,Path,sys,np)
from capacity_probe import load_backend

ADD = r"""
extern "C" void background(int gpu,int slot,int block){
    selectGpu(gpu);
    cudaStream_t s;
    CU(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    CU(cudaMemcpyAsync(devices[gpu].slots.at(slot),heights[block].get(),bytes,
                       cudaMemcpyHostToDevice,s));
    CU(cudaStreamSynchronize(s));
    CU(cudaStreamDestroy(s));
}
"""


def backend(out):
    api = load_backend(out)
    src = out/'blocks.cu'
    src.write_text(src.read_text().replace('constexpr int blocks=56;', 'constexpr int blocks=28;') + ADD)
    path=out/'live.so'
    subprocess.run(['nvcc','-O3','-std=c++17','-arch=sm_89','--fmad=false','-Xcompiler','-fPIC',
                    '-shared','-I',ROOT/'src/renderer',src,'-o',path],check=True)
    lib=api.api(path)
    lib.background.restype,lib.background.argtypes=None,[c.c_int]*3
    return lib


def trial(lib, renders, copies, cal, tr, initial, method):
    n, slots, _=tr.shape
    assert n==T
    cards=[{b:i for i,b in enumerate(lst)} for lst in initial]
    pending=[{} for _ in range(G)]
    readers=[{} for _ in range(G)]
    def preload(g):
        for b,slot in cards[g].items():
            lib.upload(g,slot,b)
        for state in range(16):
            lib.render(g,0,state,0,c.byref(c.c_float()))
    start=ns()
    fs=[renders[g].submit(preload,g) for g in range(G)]
    for f in fs:
        f.result()
    preload_ms=(ns()-start)*1e-6
    stats=[]
    uploads=[]
    recent=deque(maxlen=32*n)
    busy=[0]*G
    queued=[deque() for _ in range(G)]
    outstanding=[]
    def load(g,slot,b,row):
        row['start']=ns()
        lib.background(g,slot,b)
        row['end']=ns()
    def draw(g,slot,state,row):
        row['start']=ns()
        val=c.c_float()
        lib.render(g,slot,state,0,c.byref(val))
        row['end']=ns()
        row['gpu_ms']=round(val.value,6)
    def refresh():
        for g in range(G):
            for b,f in list(pending[g].items()):
                if f.done():
                    f.result()
                    del pending[g][b]
            while queued[g] and queued[g][0][0].done():
                f,b,mu,row=queued[g].popleft()
                f.result()
                readers[g][b]-=1
                busy[g]=row['end']+sum(p[2] for p in queued[g])
    def plan(b,limit,s):
        for _ in range(limit):
            cand=[g for g in range(G) if b not in cards[g]]
            if not cand:
                return
            g=min(cand,key=busy.__getitem__)
            card=cards[g]
            slot=len(card)
            old=-1
            if len(card)==CAP:
                old=next((k for k in card if g!=k%G and k not in pending[g]
                          and not readers[g].get(k,0)),None)
                if old is None:
                    return
                slot=card.pop(old)
            assert slot<CAP and slot not in card.values()
            card[b]=slot
            row=dict(frame=s,gpu=g,block=b,slot=slot,evicted=old,due=ns())
            uploads.append(row)
            pending[g][b]=copies[g].submit(load,g,slot,b,row)
            outstanding.append(pending[g][b])
    origin=ns()+10000000
    for s in range(slots):
        for t in range(n):
            due=origin+round((s+t/n)*1e9/60)
            left=due-ns()
            if left>0:
                sleep(left*1e-9)
            refresh()
            if t==0:
                for b,k in targets(method,recent,n):
                    plan(b,k,s)
            b,state=map(int,tr[t,s])
            recent.append(b)
            hosts=[g for g in range(G) if b in cards[g] and b not in pending[g]]
            g=min(hosts,key=busy.__getitem__)
            slot=cards[g][b]=cards[g].pop(b)
            readers[g][b]=readers[g].get(b,0)+1
            row=dict(tenant=t,frame=s,gpu=g,block=b,state=state,slot=slot,due=due,submit=ns())
            f=renders[g].submit(draw,g,slot,state,row)
            mu=round(cal.draw_ms[state]*1e6)
            busy[g]=max(row['submit'],busy[g])+mu
            queued[g].append((f,b,mu,row))
            stats.append(row)
    for queue in queued:
        for f,*_ in queue:
            f.result()
    for f in outstanding:
        f.result()
    for r in stats+uploads:
        for key in ['due','submit','start','end']:
            if key in r:
                r[key]-=origin
        assert r['end']>=r['start']>=r['due']
    return stats,uploads,preload_ms


def run(out):
    out.mkdir(exist_ok=False,parents=True)
    cal=capacity.calibrate(capacity.load_rows(ROOT/'data/m00'))
    lib=backend(out)
    lib.build()
    for g in range(G):
        print(g,lib.setup(g,CAP),flush=True)
    renders=[ThreadPoolExecutor(1) for _ in range(G)]
    copies=[ThreadPoolExecutor(1) for _ in range(G)]
    summary=[]
    moves=[]
    with gzip.open(out/'live.csv.gz','wt') as f:
        writer=None
        for rep in range(4):
            seed=41+rep
            for i in np.random.default_rng(seed).permutation(len(SCENARIOS)):
                name=SCENARIOS[i]
                tr, pilot=traces(name,seed)
                for pos in (0,1,3,2):
                    method=METHODS[(rep+pos)%4]
                    initial=layout(method,pilot,seed)
                    stats,uploads,pre=trial(lib,renders,copies,cal,tr,initial,method)
                    tag=dict(scenario=name,seed=seed,method=method)
                    moves.extend([{**tag,**r} for r in uploads])
                    if writer is None:
                        writer=csv.DictWriter(f,fieldnames=[*tag,*stats[0]],lineterminator='\n')
                        writer.writeheader()
                    writer.writerows({**tag,**r} for r in stats)
                    lat=np.array([(r['end']-r['due'])*1e-6 for r in stats]).reshape(-1,T)
                    p95=np.percentile(lat,95,axis=0)
                    passed=(p95<=1000/30)&((lat>1000/30).mean(axis=0)<=.05)
                    summary.append(dict(**tag,p95_ms=round(max(p95),5),passed=passed.sum(),
                                        preloaded=sum(map(len,initial)),preload_warm_ms=round(pre,3),
                                        copies=len(uploads)))
                    print(summary[-1],flush=True)
                    write_csv(out,'live_rounds.csv',summary)
                    if moves:
                        write_csv(out,'copies.csv',moves)
    for p in renders+copies:
        p.shutdown()
    for g in range(G):
        lib.release(g)


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve())
